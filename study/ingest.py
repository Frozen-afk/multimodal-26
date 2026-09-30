import hashlib
import logging
import re
import shutil
import subprocess

import pymupdf as fitz
from sqlalchemy import delete

from study.db import Database, Record, public, uid
from study.models import Models
from study.schemas import Caption, ConceptMergeDecision, PageLocator, Tags, Unit, VideoLocator

log = logging.getLogger(__name__)


# ── Smart vision gating ─────────────────────────────────────────────
# Avoids calling the VLM on text-heavy pages where PyMuPDF extraction
# already captures all meaningful content.  For a 400-page textbook this
# reduces model calls on text-heavy pages; measure the actual savings on the course corpus.

_EQUATION_HINTS = re.compile(
    r"\\(?:frac|sqrt|sum|int|partial|nabla|infty|alpha|beta|gamma|delta|theta|lambda|sigma|mu)"
    r"|∑|∫|∂|∇|√|≥|≤|≠|≈|∝|∞|→|⇒|∈|∀|∃|⊂|⊆|∪|∩",
)

_MIN_TEXT_DENSITY = 20  # characters per 100×100 point area
_MIN_IMAGE_AREA_RATIO = 0.05  # fraction of page area occupied by images/drawings


def _visual_content_score(page, text_blocks):
    """Estimate how visually rich a page is beyond its extracted text."""
    page_area = page.rect.width * page.rect.height
    if page_area <= 0:
        return 1.0  # degenerate page, send to VLM

    # Sum the area covered by embedded images.
    image_area = 0
    for img in page.get_images(full=True):
        try:
            bbox = page.get_image_bbox(img)
            if bbox and not bbox.is_empty:
                image_area += bbox.width * bbox.height
        except Exception:
            pass

    # Sum the area covered by vector drawings (diagrams, charts).
    drawing_area = 0
    for path in page.get_drawings():
        rect = path.get("rect")
        if rect:
            r = fitz.Rect(rect)
            if not r.is_empty:
                drawing_area += r.width * r.height

    image_ratio = (image_area + drawing_area) / page_area

    # Text density: how much text was extracted relative to page size.
    total_text = sum(len(b[4].strip()) for b in text_blocks if b[4].strip())
    normalized_area = page_area / 10000  # per 100×100 block
    text_density = total_text / max(1, normalized_area)

    # Check for equations in extracted text.
    combined_text = " ".join(b[4] for b in text_blocks)
    has_equations = bool(_EQUATION_HINTS.search(combined_text))

    return image_ratio, text_density, has_equations


def needs_vision(page, text_blocks):
    """Decide whether a page needs VLM inference.

    Returns True when the page has meaningful visual content that
    PyMuPDF text extraction alone would miss.
    """
    result = _visual_content_score(page, text_blocks)
    if isinstance(result, float):
        return True  # degenerate
    image_ratio, text_density, has_equations = result

    # Pages with substantial images or drawings always need VLM.
    if image_ratio >= _MIN_IMAGE_AREA_RATIO:
        return True

    # Pages with very little extracted text are likely scanned.
    if text_density < _MIN_TEXT_DENSITY:
        return True

    # Pages with equations may have notation VLM can parse better.
    if has_equations:
        return True

    return False


def page_units(path, source_id, directory, models, slide_notes=None):
    with fitz.open(path) as doc:
        if doc.is_encrypted:
            raise ValueError("Password-protected documents are not supported.")
        if len(doc) > 500:
            raise ValueError("Split documents over 500 pages before upload.")
        for index, page in enumerate(doc):
            loc = PageLocator(
                source_id=source_id,
                page=index + 1,
                bbox=tuple(page.rect),
                width=page.rect.width,
                height=page.rect.height,
            )
            image = directory / f"page-{index + 1}.png"
            page.get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(image)
            text_blocks = page.get_text("blocks")
            for block in text_blocks:
                text = block[4].strip()
                rect = fitz.Rect(block[:4]) & page.rect
                if not text or rect.is_empty:
                    continue
                for offset in range(0, len(text), 2200):
                    yield Unit(
                        id=uid(),
                        source_id=source_id,
                        text=text[offset : offset + 2200],
                        locator=loc.model_copy(update={"bbox": tuple(rect)}),
                        modality="slide" if slide_notes is not None else "text",
                    )
            if slide_notes and slide_notes.get(index):
                yield Unit(
                    id=uid(), source_id=source_id, text=slide_notes[index], locator=loc, modality="slide"
                )
            # Only invoke VLM when the page has meaningful visual content.
            if needs_vision(page, text_blocks):
                caption = models.structured(
                    "vision",
                    Caption,
                    "Transcribe important visible text and explain diagrams, figures, equations and tables. "
                    "Describe only visible evidence; explicitly mark illegible details. Do not invent labels.",
                    {"page": index + 1},
                    images=[image],
                )
                yield Unit(
                    id=uid(),
                    source_id=source_id,
                    text=caption.text,
                    locator=loc,
                    modality="figure",
                    image=image.name,
                )
            else:
                log.debug("Skipping VLM for page %d (text-only)", index + 1)


def extract(path, source_id, directory, models, settings):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        yield from page_units(path, source_id, directory, models)
    elif suffix == ".pptx":
        from pptx import Presentation

        office = shutil.which("libreoffice") or shutil.which("soffice")
        if not office:
            raise ValueError("LibreOffice is required to render slides; install it in the worker.")
        notes = {}
        for i, slide in enumerate(Presentation(path).slides):
            if slide.has_notes_slide:
                notes[i] = slide.notes_slide.notes_text_frame.text
        profile = directory / "office-profile"
        subprocess.run(
            [
                office,
                f"-env:UserInstallation={profile.resolve().as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(directory),
                str(path),
            ],
            check=True,
            timeout=180,
            capture_output=True,
        )
        yield from page_units(directory / f"{path.stem}.pdf", source_id, directory, models, notes)
    else:
        yield from video_units(path, source_id, directory, models, settings)


# ── Improved video keyframe extraction ───────────────────────────────
# Detects scene/slide changes via ffmpeg and samples multiple keyframes
# per segment instead of a single frame at the start timestamp.


def detect_scenes(path, threshold=0.3):
    """Use ffmpeg scene detection to find slide/scene transition timestamps."""
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "info",
                "-i",
                str(path),
                "-filter:v",
                f"select=gt(scene\\,{threshold}),showinfo",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        # Parse timestamps from showinfo filter output.
        timestamps = []
        for line in result.stderr.splitlines():
            match = re.search(r"pts_time:(\d+\.?\d*)", line)
            if match:
                timestamps.append(float(match.group(1)))
        if result.returncode:
            log.warning("Scene detection exited with code %s for %s", result.returncode, path)
            return []
        return sorted(set(timestamps))
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
        log.warning("Scene detection failed for %s; falling back to uniform sampling", path)
        return []


def extract_frame(path, timestamp, output_path):
    """Extract a single frame at the given timestamp."""
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(timestamp),
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            "scale=1280:-2",
            "-y",
            str(output_path),
        ],
        check=True,
        timeout=60,
        capture_output=True,
    )


def sample_keyframes(start, end, scene_times, max_frames=3):
    """Select keyframe timestamps for a segment, preferring scene boundaries.

    Returns up to max_frames timestamps drawn from scene transitions within
    the segment, padded with uniform samples (start, midpoint, end).
    """
    duration = end - start
    # Scene changes within this segment.
    scene_hits = [t for t in scene_times if start <= t <= end]

    if scene_hits:
        # Use scene boundaries, capped at max_frames.
        if len(scene_hits) <= max_frames:
            return scene_hits
        # Spread evenly across available scene changes.
        step = len(scene_hits) / max_frames
        return [scene_hits[int(i * step)] for i in range(max_frames)]

    # No scene changes detected: sample start, mid, end.
    if duration < 5:
        return [start]
    if duration < 15:
        return [start, (start + end) / 2]
    return [start, (start + end) / 2, max(start, end - 1.0)]


def video_units(path, source_id, directory, models, settings):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ValueError("Video transcription requires the video extra: uv sync --extra video.") from None
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg is required for video ingestion.")

    # Detect scene/slide transitions upfront.
    scene_times = detect_scenes(path)
    log.info("Detected %d scene transitions in %s", len(scene_times), path.name)

    transcriber = WhisperModel(
        settings.whisper_model, device=settings.whisper_device, compute_type=settings.whisper_compute_type
    )
    segments, _ = transcriber.transcribe(str(path), word_timestamps=True, vad_filter=True)

    current = []
    for segment in segments:
        if current and segment.end - current[0].start > 60:
            # Check if a scene boundary falls within this chunk; if so, split there.
            chunk_start = current[0].start
            chunk_end = segment.start
            scene_split = next((t for t in scene_times if chunk_start < t <= chunk_end), None)
            if scene_split:
                # Split current segments at the scene boundary.
                before = [s for s in current if s.start < scene_split]
                after = [s for s in current if s.start >= scene_split]
                if before:
                    yield make_video_unit(before, path, source_id, directory, models, scene_times)
                if after:
                    current = after
                    current.append(segment)
                    continue
                if before:
                    current = [segment]
                    continue
            yield make_video_unit(current, path, source_id, directory, models, scene_times)
            current = []
        current.append(segment)
    if current:
        yield make_video_unit(current, path, source_id, directory, models, scene_times)


def make_video_unit(segments, path, source_id, directory, models, scene_times=None):
    ident = uid()
    start, end = segments[0].start, segments[-1].end
    scene_times = scene_times or []

    # Sample multiple keyframes instead of just the first frame.
    keyframe_times = sample_keyframes(start, end, scene_times)
    frame_captions = []
    first_image = None

    for i, ts in enumerate(keyframe_times):
        image = directory / f"frame-{ident}-{i}.jpg"
        try:
            extract_frame(path, ts, image)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            log.warning("Failed to extract frame at %.1fs", ts)
            continue
        if first_image is None:
            first_image = image
        caption = models.structured(
            "vision",
            Caption,
            "Describe visible lecture content and transcribe slide labels. Do not infer unseen details.",
            {"timestamp": ts},
            images=[image],
        )
        frame_captions.append(f"Frame at {ts:.1f}s: {caption.text}")

    text = " ".join(s.text.strip() for s in segments)
    combined = f"Transcript: {text}"
    if frame_captions:
        combined += "\n" + "\n".join(frame_captions)

    return Unit(
        id=ident,
        source_id=source_id,
        text=combined,
        locator=VideoLocator(source_id=source_id, t0=start, t1=end),
        modality="transcript",
        image=first_image.name if first_image else None,
    )


# ── Concept entity resolution ───────────────────────────────────────
# Merges near-duplicate concept names using embedding similarity and
# an LLM confirmation step, preventing graph fragmentation.


def normalize_concept_key(name):
    """Aggressive normalization for initial dedup: strip, casefold, collapse whitespace, drop possessives."""
    key = name.strip().casefold()
    key = re.sub(r"[''`]s\b", "", key)  # Bayes's → Bayes
    key = re.sub(r"[^\w\s]", " ", key)  # drop punctuation
    key = re.sub(r"\s+", " ", key).strip()
    return key


def resolve_concept(tag, existing, existing_embeddings, models, threshold=0.88):
    """Find the canonical concept for a tag, merging near-duplicates.

    Returns the key into `existing` if a match is found, else None.
    """
    key = normalize_concept_key(tag.name)

    # 1. Exact normalized match.
    if key in existing:
        return key

    # 2. Check existing keys for unnormalized matches (legacy compat).
    legacy_key = tag.name.strip().casefold()
    if legacy_key in existing:
        return legacy_key

    # 3. Embedding similarity against existing concept names.
    if not existing_embeddings:
        return None

    from study.retrieval import cosine

    tag_vector = models.embed([tag.name])[0]
    best_key, best_score = None, 0
    for ex_key, ex_vector in existing_embeddings.items():
        score = cosine(tag_vector, ex_vector)
        if score > best_score:
            best_score = score
            best_key = ex_key

    if best_score < threshold or best_key is None:
        return None

    # 4. LLM confirmation when similarity is high but not exact.
    decision = models.structured(
        "verifier",
        ConceptMergeDecision,
        "Do these two concept names refer to the same concept in a course context? "
        "Consider abbreviations, alternate phrasings, and synonyms. Be conservative: "
        "only merge if they genuinely refer to the same idea.",
        {"candidate": tag.name, "existing": existing[best_key].payload["name"]},
    )
    if decision.same_concept:
        log.info("Merged concept '%s' → '%s' (cosine=%.3f)", tag.name, best_key, best_score)
        return best_key

    return None


def run_ingestion(source_id, settings=None, models=None):
    from study.config import Settings

    settings = settings or Settings()
    db = Database(settings.database_url)
    owned = models is None
    models = models or Models(settings)
    try:
        with db.transaction() as session:
            source = db.get(session, "source", source_id, lock=True)
            if source.payload["status"] == "ready":
                return
            source.payload = {**source.payload, "status": "extracting", "error": None}
            course_id, filename = source.scope, source.payload["filename"]
        directory = settings.data_dir / "sources" / source_id
        checkpoint = directory / "extracted.json"
        signature = hashlib.sha256(
            ("extract-v2:" + models.roles.get("vision", "") + settings.whisper_model).encode()
        ).hexdigest()
        import json

        saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        if saved.get("signature") == signature:
            units = [Unit.model_validate(x) for x in saved["units"]]
        else:
            units = list(extract(directory / filename, source_id, directory, models, settings))
            if not units:
                raise ValueError("No readable content was extracted.")
            checkpoint.write_text(
                json.dumps({"signature": signature, "units": [u.model_dump() for u in units]})
            )
        with db.transaction() as session:
            source = db.get(session, "source", source_id)
            source.payload = {**source.payload, "status": "structuring", "unit_count": len(units)}
        prepared = []
        # Work outside a DB transaction while model calls run.
        for unit in units:
            tags = models.structured(
                "generator",
                Tags,
                "Identify at most three explicitly supported concepts, their topic and definition. "
                "Prerequisites must be named in the evidence; use none when uncertain.",
                {"text": unit.text},
            )
            prepared.append((unit, tags))
        with db.transaction() as session:
            source = db.get(session, "source", source_id)
            source.payload = {**source.payload, "status": "embedding"}
        vectors = []
        for offset in range(0, len(units), 16):
            vectors.extend(models.embed([u.text for u in units[offset : offset + 16]]))
        with db.transaction() as session:
            # Lock the course to serialize concurrent concept merges.
            db.get(session, "course", course_id, lock=True)
            existing = {r.key: r for r in db.find(session, "concept", course_id)}

            # Build embedding cache for existing concepts for entity resolution.
            existing_embeddings = {}
            if existing:
                concept_names = [r.payload["name"] for r in existing.values()]
                concept_vectors = []
                for off in range(0, len(concept_names), 16):
                    concept_vectors.extend(models.embed(concept_names[off : off + 16]))
                for (k, _), v in zip(existing.items(), concept_vectors, strict=True):
                    existing_embeddings[k] = v

            session.execute(delete(Record).where(Record.kind == "unit", Record.scope == source_id))
            for (unit, tags), vector in zip(prepared, vectors, strict=True):
                ids = []
                for tag in tags.concepts:
                    # Use entity resolution instead of simple casefold matching.
                    resolved = resolve_concept(tag, existing, existing_embeddings, models)
                    key = resolved or normalize_concept_key(tag.name)
                    if key not in existing:
                        existing[key] = db.add(
                            session,
                            "concept",
                            course_id,
                            {
                                **tag.model_dump(),
                                "prerequisites": [],
                                "candidate_prerequisites": tag.prerequisites,
                            },
                            key=key,
                        )
                        # Cache the new concept's embedding for future resolution.
                        new_vec = models.embed([tag.name])[0]
                        existing_embeddings[key] = new_vec
                    ids.append(existing[key].id)
                unit.concepts = ids
                db.add(
                    session,
                    "unit",
                    source_id,
                    {
                        **unit.model_dump(),
                        "embedding": vector,
                        "embedding_model": models.roles.get("embedding", ""),
                    },
                    ident=unit.id,
                )
            source = db.get(session, "source", source_id)
            source.payload = {
                **source.payload,
                "status": "indexing",
                "error": None,
                "unit_count": len(units),
                "untagged": sum(not u.concepts for u in units),
            }
        if settings.vector_backend == "qdrant":
            from study.vector_store import VectorIndex

            with db.transaction() as session:
                stored = [public(u) for u in db.find(session, "unit", source_id)]
            index = VectorIndex(settings)
            try:
                index.upsert(course_id, stored)
            finally:
                index.close()
        with db.transaction() as session:
            source = db.get(session, "source", source_id)
            source.payload = {**source.payload, "status": "ready"}
        from study.graph import connect_concepts

        connect_concepts(db, models, course_id)
    except Exception as exc:
        log.exception("Ingestion failed for %s", source_id)
        with db.transaction() as session:
            source = db.get(session, "source", source_id)
            source.payload = {**source.payload, "status": "failed", "error": str(exc)[:500]}
    finally:
        if owned:
            models.close()
        db.engine.dispose()


def source_units(db, course_id):
    with db.transaction() as session:
        db.get(session, "course", course_id)
        sources = db.find(session, "source", course_id)
        return [
            public(u)
            for s in sources
            if s.payload["status"] == "ready"
            for u in db.find(session, "unit", s.id)
        ]
