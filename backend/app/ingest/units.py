"""Shared unit publishing for every ingest kind (PDF, slides, video). SPEC §3.3, §5.0.

An `Item` is one content unit ready to store. `publish()` writes a group of items, their artifact rows, the job
progress and checkpoint in ONE fenced transaction; with `final=True` the same transaction also retires leftovers
from earlier attempts, marks the source ready, hands the course on and finishes the job. So a unit group is either
fully there or not at all, a retry upserts by (source_id, ingest_key), and a worker that lost its lease writes nothing.
`abandon()` is the terminal-failure cleanup: nothing of a source that never became ready stays retrievable, linked or
on disk, and the job restarts from scratch if someone retries it.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.ingest.figures import Artifact, remove_files, remove_source_files
from app.llm import Models, RunRecord, vec_literal
from app.taxonomy import after_source_ready
from app.worker import JobContext


@dataclass
class Item:
    key: str
    origin: str                          # 'source' | 'derived'
    modality: str
    order: int
    text: str = ""
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    t_start: float | None = None
    t_end: float | None = None
    run_id: int | None = None            # extraction run (source) or VLM run (derived)
    parent_key: str | None = None
    artifact: Artifact | None = None
    vector: list[float] = field(default_factory=list, repr=False)


_UPSERT = """
INSERT INTO content_units (course_id, origin, modality, source_id, text, content_sha256, page, bbox, t_start, t_end,
                           order_idx, ingest_key, parent_unit_id, extraction_run_id, model_run_id, embedding,
                           embedding_model_id)
VALUES (%(course)s, %(origin)s, %(modality)s, %(source)s, %(text)s, %(sha)s, %(page)s, %(bbox)s::real[], %(t0)s, %(t1)s,
        %(order)s, %(key)s,
        (SELECT id FROM content_units WHERE source_id = %(source)s AND ingest_key = %(parent)s),
        %(extraction)s, %(model_run)s, %(vec)s::vector, %(embed_model)s)
ON CONFLICT (source_id, ingest_key) DO UPDATE SET
    origin = EXCLUDED.origin, modality = EXCLUDED.modality, text = EXCLUDED.text,
    content_sha256 = EXCLUDED.content_sha256, page = EXCLUDED.page, bbox = EXCLUDED.bbox,
    t_start = EXCLUDED.t_start, t_end = EXCLUDED.t_end, order_idx = EXCLUDED.order_idx,
    parent_unit_id = EXCLUDED.parent_unit_id, extraction_run_id = EXCLUDED.extraction_run_id,
    model_run_id = EXCLUDED.model_run_id, embedding = EXCLUDED.embedding,
    embedding_model_id = EXCLUDED.embedding_model_id, retired_at = NULL
RETURNING id"""


def publish(ctx: JobContext, settings: Settings, models: Models, source: dict, items: list[Item], *,
            recs: list[RunRecord], progress: float, checkpoint: dict, keys: list[str], embed_model: int,
            final: bool, parse_run: tuple[str, dict, str, dict] | None = None,
            converted: Artifact | None = None, data_dir: Path | None = None) -> None:
    """Write one group (see module docstring). `keys` = every key of the source, used by the final retire.
    `parse_run` = (role, params, input_sha256, output): the parse/asr run, recorded once (reused by hash)."""
    stale: list[str] = []
    with ctx.transaction() as conn:
        run_id = None
        if parse_run:
            role, params, sha, output = parse_run
            run = models.find_run(conn, role, sha)
            run_id = run["id"] if run else models.record(conn, RunRecord(role, params, sha, output=output), ctx.id)
        for rec in recs:
            models.record(conn, rec, ctx.id)
        for it in items:
            unit_id = conn.execute(_UPSERT, {
                "course": source["course_id"], "origin": it.origin, "modality": it.modality, "source": source["id"],
                "text": it.text, "sha": hashlib.sha256(it.text.encode()).hexdigest(), "page": it.page,
                "bbox": list(it.bbox) if it.bbox else None, "t0": it.t_start, "t1": it.t_end, "order": it.order,
                "key": it.key, "parent": it.parent_key,
                "extraction": (it.run_id or run_id) if it.origin == "source" else None,
                "model_run": it.run_id if it.origin == "derived" else None,
                "vec": vec_literal(it.vector), "embed_model": embed_model}).fetchone()["id"]
            if it.artifact:
                a = it.artifact
                conn.execute(
                    """INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes, unit_id)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (source_id, kind, ingest_key) DO UPDATE SET
                           path = EXCLUDED.path, sha256 = EXCLUDED.sha256, bytes = EXCLUDED.bytes,
                           unit_id = EXCLUDED.unit_id""", (source["id"], a.kind, it.key, a.rel, a.sha256, a.bytes, unit_id))
        if converted is not None:   # a deck's converted PDF is what the viewer serves: one page per slide
            conn.execute(
                """INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes)
                   VALUES (%s, 'converted_pdf', 'converted', %s, %s, %s)
                   ON CONFLICT (source_id, kind, ingest_key) DO UPDATE SET
                       path = EXCLUDED.path, sha256 = EXCLUDED.sha256, bytes = EXCLUDED.bytes""",
                (source["id"], converted.rel, converted.sha256, converted.bytes))
            conn.execute("UPDATE sources SET pdf_path = %s WHERE id = %s", (converted.rel, source["id"]))
        conn.execute("UPDATE jobs SET progress = %s, checkpoint = %s::jsonb WHERE id = %s",
                     (min(progress, 0.99), json.dumps(checkpoint), ctx.id))
        if final:
            conn.execute("UPDATE content_units SET retired_at = now() WHERE source_id = %s AND retired_at IS NULL"
                         " AND ingest_key <> ALL(%s)", (source["id"], keys))
            stale = [r["path"] for r in conn.execute(
                "DELETE FROM source_artifacts WHERE source_id = %s AND kind <> 'converted_pdf'"
                " AND ingest_key <> ALL(%s) RETURNING path", (source["id"], keys))]
            conn.execute("UPDATE sources SET state = 'ready', error = NULL WHERE id = %s", (source["id"],))
            after_source_ready(conn, settings, models, source["course_id"], ctx.id, source["id"])
            ctx.finish(conn)
    if stale and data_dir:
        remove_files(data_dir, stale)


def abandon(ctx: JobContext, data_dir: Path, source: dict, error: str) -> None:
    """Terminal failure: the source fails, its units are retired (never deleted), its links and artifacts go, the job
    forgets its checkpoint so a manual retry starts clean. Cannot leave anything retrievable behind: the source is not
    `ready`. A lost lease writes nothing and raises LeaseLost to the caller."""
    with ctx.transaction() as conn:
        conn.execute("UPDATE sources SET state = 'failed', error = %s, pdf_path = NULL WHERE id = %s",
                     (error[:500], source["id"]))
        conn.execute("UPDATE content_units SET retired_at = now() WHERE source_id = %s AND retired_at IS NULL",
                     (source["id"],))
        conn.execute(
            "DELETE FROM unit_links WHERE unit_a IN (SELECT id FROM content_units WHERE source_id = %s)"
            " OR unit_b IN (SELECT id FROM content_units WHERE source_id = %s)", (source["id"], source["id"]))
        conn.execute("DELETE FROM source_artifacts WHERE source_id = %s", (source["id"],))
        conn.execute("UPDATE jobs SET checkpoint = NULL, progress = 0 WHERE id = %s", (ctx.id,))
    remove_source_files(data_dir, source)
