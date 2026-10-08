"""Durable ingest handler. SPEC §5.0, §5.1, §5.2.

ingest_source is safe to run again from the start or from its checkpoint, for PDFs, PPTX decks (converted to PDF,
slide = page) and videos (video.py):
  * the whole document is parsed and planned on every attempt (deterministic), so the set of ingest_keys is
    always complete;
  * pages are processed in groups of at least 32 units: figures are cropped and described by the VLM, everything is
    embedded, and each group is committed with the checkpoint in one fenced transaction (units.publish);
  * the last commit retires leftovers from earlier attempts, marks the source ready and finishes the job atomically.
When the last source of an `ingesting` course is ready, that same transaction either queues `crosslink` (a video and
page/slide material exist) or moves the course to `building_taxonomy` and queues the taxonomy build.
A source that fails on its last attempt is abandoned: its units are retired, its derived files removed.
"""

import hashlib
import logging
import os
from pathlib import Path

from app import jobs
from app.config import Settings
from app.ingest import figures, units, video
from app.ingest.media import ConversionError
from app.ingest.pdf import Chunk, chunk_blocks, parse_document
from app.llm import EMBED_BATCH, Models, sha256_json
from app.worker import Handler, JobContext

log = logging.getLogger("ingest")


class IngestError(RuntimeError):
    pass


def data_root(settings: Settings) -> Path:
    return Path(settings.data_dir).resolve()


def source_file(settings: Settings, source: dict) -> Path:
    """The file to read: the PDF (the converted PDF for a deck), or the video. Stored paths are relative to DATA_DIR
    and must stay inside it."""
    root = data_root(settings)
    p = (root / (source["pdf_path"] or source["path"])).resolve()
    if not p.is_relative_to(root):
        raise IngestError(f"source path escapes DATA_DIR: {source['path']}")
    return p


def _groups(items: list, start_page: int, total_pages: int) -> list[tuple[int, list]]:
    """Pages from start_page on, grouped so each group has >= EMBED_BATCH items (except the last).
    Returns [(last_page_of_group, items)]. A group always ends on a page boundary."""
    by_page: dict[int, list] = {}
    for c in items:
        by_page.setdefault(c.page, []).append(c)
    groups, cur = [], []
    for page in range(start_page, total_pages + 1):
        cur.extend(by_page.get(page, []))
        if len(cur) >= EMBED_BATCH:
            groups.append((page, cur))
            cur = []
    if cur or not groups or groups[-1][0] < total_pages:
        groups.append((total_pages, cur))
    return groups


def make_ingest_source(settings: Settings, models: Models) -> Handler:
    def ingest_source(ctx: JobContext) -> None:
        source_id = ctx.job["source_id"]
        try:
            _run(ctx, settings, models, source_id)
        except jobs.LeaseLost:
            raise
        except Exception as e:
            if ctx.job["attempts"] >= ctx.job["max_attempts"]:  # last attempt: the job is about to be buried
                try:
                    with ctx.transaction() as conn:
                        source = conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()
                    if source:
                        units.abandon(ctx, data_root(settings), source, f"{type(e).__name__}: {e}")
                except jobs.LeaseLost:
                    pass
            raise
    return ingest_source


def _run(ctx: JobContext, settings: Settings, models: Models, source_id: int) -> None:
    with ctx.transaction() as conn:
        source = conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()
        if source is None or source["state"] == "retired":
            ctx.finish(conn)
            return
        conn.execute("UPDATE sources SET state = 'processing', error = NULL WHERE id = %s", (source_id,))
    if source["kind"] == "video":
        video.run_video(ctx, settings, models, source)
    else:
        _run_pdf(ctx, settings, models, source)


def _convert(ctx: JobContext, settings: Settings, models: Models, source: dict) -> tuple[str, Path]:
    """PPTX -> converted PDF under data/ (kept if an earlier attempt already made a readable one).
    Returns (relative path, absolute path). A failed conversion leaves no file."""
    root = data_root(settings)
    rel = f"{source['course_id']}/{source['id']}/converted.pdf"
    out, part = root / rel, root / f"{rel}.part"
    if _readable_pdf(out):
        return rel, out
    src = (root / source["path"]).resolve()
    if not src.is_relative_to(root) or not src.is_file():
        raise IngestError("stored upload is missing")
    ctx.check_lease()
    part.unlink(missing_ok=True)
    try:
        models.media.converter.to_pdf(src, part)
        if not _readable_pdf(part):
            raise ConversionError("the converter produced no readable PDF")
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return rel, out


def _readable_pdf(path: Path) -> bool:
    import pymupdf
    try:
        with pymupdf.open(path) as doc:
            return not doc.needs_pass and doc.page_count >= 1
    except Exception:  # noqa: BLE001 - any failure to open means "not a usable PDF"
        return False


def _plan(parsed, chunks: list[Chunk], plans: list[figures.FigurePlan]) -> list[units.Item]:
    """Text chunks and planned figures as one ordered list: a figure follows the last chunk that starts above it."""
    items: list[units.Item] = []
    for page in range(1, parsed.pages + 1):
        page_chunks = [c for c in chunks if c.page == page]
        page_figs = sorted((f for f in plans if f.page == page), key=lambda f: (f.bbox[1], f.bbox[0]))
        seq: list[tuple[str, object]] = []
        fi = 0
        for c in page_chunks:
            while fi < len(page_figs) and page_figs[fi].kind == "figure" and page_figs[fi].bbox[1] < c.bbox[1]:
                seq.append(("fig", page_figs[fi]))
                fi += 1
            seq.append(("chunk", c))
        seq.extend(("fig", f) for f in page_figs[fi:])
        for kind, obj in seq:
            if kind == "chunk":
                items.append(units.Item(obj.key, "source", obj.modality, 0, obj.text, obj.page, obj.bbox))
            else:
                items.append(units.Item(obj.key, "derived", "figure", 0, "", obj.page, obj.bbox))
    for i, it in enumerate(items):
        it.order = i
    return items


def _run_pdf(ctx: JobContext, settings: Settings, models: Models, source: dict) -> None:
    source_id = source["id"]
    root = data_root(settings)
    pdf_rel = None
    if source["kind"] == "pptx":
        pdf_rel, pdf = _convert(ctx, settings, models, source)
    else:
        pdf = source_file(settings, source)
    parser = settings.parser.name
    parsed = parse_document(pdf, parser, settings.parser.device)
    chunks = chunk_blocks(parsed.blocks)
    plans = (figures.plan_figures(parsed.blocks, parsed.pictures, figures.page_sizes(pdf), source["kind"] == "pptx")
             if settings.extract_figures else [])
    items = _plan(parsed, chunks, plans)
    if not items:
        raise IngestError("no extractable text found (scanned PDF? OCR is not supported)")
    by_key = {p.key: p for p in plans}
    keys = [it.key for it in items]
    parse_sha = sha256_json({"source": source["sha256"], "parser": parser})
    parse_run = ("parse", {"parser": parser, "pages": parsed.pages},
                 parse_sha, {"blocks": len(parsed.blocks), "chunks": len(chunks), "pictures": len(parsed.pictures)})
    embed_model = models.model_id("embed")
    start = int((ctx.job["checkpoint"] or {}).get("next_page", 1))
    n_pages = parsed.pages
    converted = None
    if pdf_rel:
        data = pdf.read_bytes()
        converted = figures.Artifact("converted_pdf", pdf_rel, hashlib.sha256(data).hexdigest(), len(data))

    for last_page, group in _groups(items, start, n_pages):
        ctx.check_lease()
        todo = [it for it in group if it.origin == "derived"]
        if todo:
            with figures.Renderer(pdf) as renderer:
                for it in todo:
                    plan = by_key[it.key]
                    png = renderer.png(plan)
                    ctx.fence()
                    it.artifact = figures.write_artifact(root, source, plan.kind, it.key, png)
                    done = figures.describe(models, ctx.id, png, plan.context)
                    it.text, it.run_id = done.output.description.strip(), done.run_id
        vectors, recs = models.embed_batches([it.text for it in group]) if group else ([], [])
        for it, v in zip(group, vectors, strict=True):
            it.vector = v
        units.publish(ctx, settings, models, source, group, recs=recs, progress=last_page / n_pages,
                      checkpoint={"next_page": last_page + 1}, keys=keys, embed_model=embed_model,
                      final=last_page >= n_pages, parse_run=parse_run, converted=converted, data_dir=root)
    log.info("source %s ingested: %s units on %s pages", source_id, len(items), n_pages)
