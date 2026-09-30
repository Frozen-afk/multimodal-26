"""Durable ingest handler. SPEC §5.0, §5.1.

ingest_source is safe to run again from the start or from its checkpoint:
  * the whole PDF is parsed and chunked on every attempt (deterministic), so the set of
    ingest_keys is always complete;
  * pages are embedded and committed in groups of at least 32 chunks; each commit upserts
    units by (source_id, ingest_key) and saves the checkpoint in the same fenced transaction;
  * the last commit retires leftovers from earlier attempts, marks the source ready and
    finishes the job atomically.
When the last source of an `ingesting` course is ready, that same transaction moves the course to
`building_taxonomy` and queues the taxonomy build (crosslink is the stage before it in slice 4).
"""

import hashlib
import logging
from pathlib import Path

from app import jobs
from app.config import Settings
from app.ingest.pdf import Chunk, chunk_blocks, parse_pdf
from app.llm import EMBED_BATCH, Models, RunRecord, sha256_json, vec_literal
from app.taxonomy import after_source_ready
from app.worker import Handler, JobContext

log = logging.getLogger("ingest")


class IngestError(RuntimeError):
    pass


def source_file(settings: Settings, source: dict) -> Path:
    """The PDF to parse. Stored paths are relative to DATA_DIR and must stay inside it."""
    root = Path(settings.data_dir).resolve()
    p = (root / (source["pdf_path"] or source["path"])).resolve()
    if not p.is_relative_to(root):
        raise IngestError(f"source path escapes DATA_DIR: {source['path']}")
    return p


def _groups(chunks: list[Chunk], start_page: int, total_pages: int) -> list[tuple[int, list[Chunk]]]:
    """Pages from start_page on, grouped so each group has >= EMBED_BATCH chunks (except the last).
    Returns [(last_page_of_group, chunks)]. A group always ends on a page boundary."""
    by_page: dict[int, list[Chunk]] = {}
    for c in chunks:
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
                        conn.execute("UPDATE sources SET state = 'failed', error = %s WHERE id = %s",
                                     (f"{type(e).__name__}: {e}"[:500], source_id))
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

    parser = settings.parser.name
    blocks, n_pages = parse_pdf(source_file(settings, source), parser)
    chunks = chunk_blocks(blocks)
    if not chunks:
        raise IngestError("no extractable text found (scanned PDF? OCR is not supported)")
    keys = [c.key for c in chunks]
    order = {k: i for i, k in enumerate(keys)}
    parse_sha = sha256_json({"source": source["sha256"], "parser": parser})
    embed_model = models.model_id("embed")
    checkpoint = ctx.job["checkpoint"] or {}
    start = int(checkpoint.get("next_page", 1))

    for last_page, group in _groups(chunks, start, n_pages):
        ctx.check_lease()
        vectors, recs = models.embed_batches([c.text for c in group]) if group else ([], [])
        with ctx.transaction() as conn:
            run = models.find_run(conn, "parse", parse_sha)
            run_id = run["id"] if run else models.record(conn, RunRecord(
                "parse", {"parser": parser, "pages": n_pages}, parse_sha,
                output={"blocks": len(blocks), "chunks": len(chunks)}), ctx.id)
            for rec in recs:
                models.record(conn, rec, ctx.id)
            for c, v in zip(group, vectors, strict=True):
                conn.execute(
                    """INSERT INTO content_units (course_id, origin, modality, source_id, text, content_sha256,
                                                  page, bbox, order_idx, ingest_key, extraction_run_id,
                                                  embedding, embedding_model_id)
                       VALUES (%s, 'source', %s, %s, %s, %s, %s, %s::real[], %s, %s, %s, %s::vector, %s)
                       ON CONFLICT (source_id, ingest_key) DO UPDATE SET
                           modality = EXCLUDED.modality, text = EXCLUDED.text,
                           content_sha256 = EXCLUDED.content_sha256, page = EXCLUDED.page, bbox = EXCLUDED.bbox,
                           order_idx = EXCLUDED.order_idx, extraction_run_id = EXCLUDED.extraction_run_id,
                           embedding = EXCLUDED.embedding, embedding_model_id = EXCLUDED.embedding_model_id,
                           retired_at = NULL""",
                    (source["course_id"], c.modality, source_id, c.text, hashlib.sha256(c.text.encode()).hexdigest(),
                     c.page, list(c.bbox), order[c.key], c.key, run_id, vec_literal(v), embed_model))
            progress = last_page / n_pages
            conn.execute("UPDATE jobs SET progress = %s, checkpoint = %s::jsonb WHERE id = %s",
                         (min(progress, 0.99), f'{{"next_page": {last_page + 1}}}', ctx.id))
            if last_page >= n_pages:
                conn.execute(
                    "UPDATE content_units SET retired_at = now() WHERE source_id = %s AND retired_at IS NULL"
                    " AND ingest_key <> ALL(%s)", (source_id, keys))
                conn.execute("UPDATE sources SET state = 'ready', error = NULL WHERE id = %s", (source_id,))
                after_source_ready(conn, settings, models, source["course_id"], ctx.id)
                ctx.finish(conn)
    log.info("source %s ingested: %s chunks on %s pages", source_id, len(chunks), n_pages)
