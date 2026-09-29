import hashlib
import logging
import shutil
import subprocess

import pymupdf as fitz
from sqlalchemy import delete

from study.db import Database, Record, public, uid
from study.models import Models
from study.schemas import Caption, PageLocator, Tags, Unit, VideoLocator

log = logging.getLogger(__name__)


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
            for block in page.get_text("blocks"):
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
            # Rendering the whole page also captures vector diagrams and scanned text.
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


def video_units(path, source_id, directory, models, settings):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ValueError("Video transcription requires the video extra: uv sync --extra video.") from None
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg is required for video ingestion.")
    transcriber = WhisperModel(
        settings.whisper_model, device=settings.whisper_device, compute_type=settings.whisper_compute_type
    )
    segments, _ = transcriber.transcribe(str(path), word_timestamps=True, vad_filter=True)
    current = []
    for segment in segments:
        if current and segment.end - current[0].start > 60:
            yield make_video_unit(current, path, source_id, directory, models)
            current = []
        current.append(segment)
    if current:
        yield make_video_unit(current, path, source_id, directory, models)


def make_video_unit(segments, path, source_id, directory, models):
    ident = uid()
    image = directory / f"frame-{ident}.jpg"
    start, end = segments[0].start, segments[-1].end
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(start),
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            "scale=1280:-2",
            "-y",
            str(image),
        ],
        check=True,
        timeout=60,
        capture_output=True,
    )
    caption = models.structured(
        "vision",
        Caption,
        "Describe visible lecture content and transcribe slide labels. Do not infer unseen details.",
        {"timestamp": start},
        images=[image],
    )
    text = " ".join(s.text.strip() for s in segments)
    return Unit(
        id=ident,
        source_id=source_id,
        text=f"Transcript: {text}\nFrame at {start:.1f}s: {caption.text}",
        locator=VideoLocator(source_id=source_id, t0=start, t1=end),
        modality="transcript",
        image=image.name,
    )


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
            ("extract-v1:" + models.roles.get("vision", "") + settings.whisper_model).encode()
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
            session.execute(delete(Record).where(Record.kind == "unit", Record.scope == source_id))
            for (unit, tags), vector in zip(prepared, vectors, strict=True):
                ids = []
                for tag in tags.concepts:
                    key = tag.name.strip().casefold()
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
