"""Link video keyframe units to matching slide/page units (unit_links). SPEC §5.4.

For every keyframe unit of a ready video, the closest page or slide unit of the SAME course (text and figure
units of ready PDF/PPTX sources, same embedder) is linked when its cosine reaches `crosslink_cosine`, the
calibrated value for the embedder or else the provisional one (only with ALLOW_PROVISIONAL_THRESHOLDS; otherwise the
job fails loudly). One link per keyframe: a rerun replaces the keyframe's link, so the result is the same however
often the job runs. Every link records the embedder and the threshold row that decided it. The whole pass is one
fenced transaction that also moves an `ingesting` course on to the taxonomy build.
"""

import logging

import psycopg

from app.config import Settings
from app.llm import Models
from app.retrieval import get_threshold
from app.taxonomy import advance_after_ingest
from app.worker import Handler, JobContext

log = logging.getLogger("crosslink")


def link_course(conn: psycopg.Connection, settings: Settings, models: Models, course_id: int) -> int:
    """Recompute the links of every keyframe in the course. Returns how many links exist afterwards for them."""
    embed = models.model_id("embed")
    keyframes = [r["id"] for r in conn.execute(
        """SELECT k.id FROM content_units k JOIN sources s ON s.id = k.source_id
           WHERE k.course_id = %s AND k.origin = 'derived' AND k.t_start IS NOT NULL AND k.retired_at IS NULL
                 AND s.state = 'ready' AND s.retired_at IS NULL AND k.embedding_model_id = %s
           ORDER BY k.id""", (course_id, embed))]
    if not keyframes:
        return 0
    threshold = get_threshold(conn, settings, "crosslink_cosine", embed)
    conn.execute("SELECT set_config('enable_indexscan', 'off', true), set_config('enable_bitmapscan', 'off', true)")
    made = 0     # exact scan on purpose: an HNSW probe filtered by course can miss the nearest page
    for k in keyframes:
        conn.execute("DELETE FROM unit_links WHERE unit_a = %s", (k,))
        best = conn.execute(
            """SELECT p.id, 1 - (p.embedding <=> k.embedding) AS cosine
               FROM content_units k, content_units p JOIN sources s ON s.id = p.source_id
               WHERE k.id = %(k)s AND p.course_id = k.course_id AND p.page IS NOT NULL
                     AND p.origin IN ('source', 'derived') AND p.modality IN ('text', 'figure')
                     AND p.retired_at IS NULL AND s.state = 'ready' AND s.retired_at IS NULL
                     AND s.kind IN ('pdf', 'pptx') AND p.embedding_model_id = %(m)s
               ORDER BY p.embedding <=> k.embedding, p.id LIMIT 1""", {"k": k, "m": embed}).fetchone()
        if best and best["cosine"] >= threshold["value"]:
            conn.execute(
                "INSERT INTO unit_links (unit_a, unit_b, score, embedding_model_id, threshold_id) VALUES (%s, %s, %s, %s, %s)",
                (k, best["id"], best["cosine"], embed, threshold["id"]))
            made += 1
    conn.execute("SELECT set_config('enable_indexscan', 'on', true), set_config('enable_bitmapscan', 'on', true)")
    return made


def make_crosslink(settings: Settings, models: Models) -> Handler:
    def crosslink(ctx: JobContext) -> None:
        with ctx.transaction() as conn:
            n = link_course(conn, settings, models, ctx.job["course_id"])
            advance_after_ingest(conn, settings, models, ctx.job["course_id"], ctx.id)
            ctx.finish(conn)
        log.info("course %s: %s keyframes linked", ctx.job["course_id"], n)
    return crosslink
