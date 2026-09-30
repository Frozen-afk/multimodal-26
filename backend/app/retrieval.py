"""Hybrid search over one course. SPEC §7. Slice 1: no graph expansion.

search(): filter to the course (and optional source scope) -> FTS top 50 + vector top 50 ->
RRF (k=60), top 30 direct pool -> cross-encoder rerank -> top 8 -> sufficiency
(top rerank >= calibrated threshold AND the verifier says the passages answer the question).
Every candidate is persisted in `retrieval_results` with its ranks and scores.
Modes: vector | hybrid | rerank. `full` adds graph expansion and arrives with taxonomy (slice 2).
Only origin source/derived units of ready, non-retired sources in the course are eligible.
"""

from dataclasses import dataclass, field

import psycopg
from psycopg.types.json import Jsonb

from app.config import Settings
from app.llm import Models, vec_literal
from app.models import ScoredUnit, SufficiencyCheck

POOL_FTS = 50
POOL_VEC = 50
RRF_K = 60
DIRECT_POOL = 30
FINAL_K = 8
MODES = ("vector", "hybrid", "rerank")


class RetrievalError(ValueError):
    """Bad request to search (unknown mode or scope)."""


class ThresholdMissing(RuntimeError):
    """No calibrated threshold for this model and provisional values are not allowed."""


@dataclass
class Retrieval:
    id: int
    course_id: int
    query: str
    mode: str
    sufficient: bool
    top_rerank_score: float | None
    units: list[ScoredUnit] = field(default_factory=list)          # final top-k, best first
    texts: dict[int, str] = field(default_factory=dict)            # unit_id -> text, final set only
    nearest: list[int] = field(default_factory=list)               # unit ids shown on refusal, best first
    sufficiency_run_id: int | None = None

    @property
    def unit_ids(self) -> set[int]:
        return {u.unit_id for u in self.units}


def get_threshold(conn: psycopg.Connection, settings: Settings, name: str, model_id: int) -> dict:
    """Active calibrated row for (name, model), else a provisional row if allowed (SPEC §2.3)."""
    row = conn.execute("SELECT * FROM thresholds WHERE name = %s AND model_id = %s AND active",
                       (name, model_id)).fetchone()
    if row:
        return row
    if not settings.allow_provisional_thresholds or name not in settings.provisional_thresholds:
        raise ThresholdMissing(f"no calibrated {name!r} threshold for model {model_id}; run eval/calibrate.py "
                               "or set ALLOW_PROVISIONAL_THRESHOLDS=true for development")
    conn.execute(
        "INSERT INTO thresholds (name, model_id, value, method) VALUES (%s, %s, %s, 'provisional')"
        " ON CONFLICT (name, model_id) WHERE active DO NOTHING", (name, model_id, settings.provisional_thresholds[name]))
    return conn.execute("SELECT * FROM thresholds WHERE name = %s AND model_id = %s AND active",
                        (name, model_id)).fetchone()


_ELIGIBLE = """c.course_id = %(course)s AND c.origin IN ('source', 'derived') AND c.retired_at IS NULL
               AND s.state = 'ready' AND s.retired_at IS NULL
               AND (%(sources)s::int[] IS NULL OR c.source_id = ANY(%(sources)s))"""


def _candidates(conn: psycopg.Connection, course_id: int, query: str, qvec: list[float],
                sources: list[int] | None) -> tuple[dict[int, int], dict[int, int]]:
    """(fts_rank, vec_rank) by unit id, 1-based."""
    p = {"course": course_id, "sources": sources, "q": query, "v": vec_literal(qvec),
         "nf": POOL_FTS, "nv": POOL_VEC}
    fts = conn.execute(
        f"""SELECT c.id FROM content_units c JOIN sources s ON s.id = c.source_id
            WHERE {_ELIGIBLE} AND c.tsv @@ websearch_to_tsquery('simple', %(q)s)
            ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('simple', %(q)s)) DESC, c.id LIMIT %(nf)s""", p).fetchall()
    # HNSW applies the filter after the index scan; iterative scan (pgvector >= 0.8) keeps going until
    # enough rows pass. Older pgvector ignores the setting, hence the larger ef_search as a floor.
    with conn.transaction():
        conn.execute("SELECT set_config('hnsw.ef_search', '200', true)")
        try:
            with conn.transaction():  # own savepoint: an unknown setting must not abort the query below
                conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
        except psycopg.Error:
            pass
        vec = conn.execute(
            f"""SELECT c.id FROM content_units c JOIN sources s ON s.id = c.source_id
                WHERE {_ELIGIBLE} AND c.embedding IS NOT NULL
                ORDER BY c.embedding <=> %(v)s::vector, c.id LIMIT %(nv)s""", p).fetchall()
    return ({r["id"]: i for i, r in enumerate(fts, 1)}, {r["id"]: i for i, r in enumerate(vec, 1)})


def search(conn: psycopg.Connection, models: Models, settings: Settings, query: str, course_id: int,
           scope: dict | None = None, mode: str = "rerank") -> Retrieval:
    """Run one retrieval and persist it. `conn` is the caller's transaction."""
    if mode == "full":
        raise RetrievalError("mode 'full' needs graph expansion, which arrives with the taxonomy (slice 2)")
    if mode not in MODES:
        raise RetrievalError(f"unknown mode {mode!r}")
    scope = scope or {}
    if set(scope) - {"source_ids"}:
        raise RetrievalError(f"unsupported scope keys {sorted(set(scope) - {'source_ids'})}")
    sources = scope.get("source_ids")
    if sources is not None:
        if not isinstance(sources, list) or not all(isinstance(i, int) for i in sources):
            raise RetrievalError("scope.source_ids must be a list of integers")
        found = {r["id"] for r in conn.execute(
            "SELECT id FROM sources WHERE course_id = %s AND id = ANY(%s)", (course_id, sources)).fetchall()}
        if set(sources) - found:
            raise RetrievalError("scope.source_ids contains a source that is not in this course")

    qvec = models.embed([query])[0]  # model runs commit on their own: a failed request still leaves its record
    fts_rank, vec_rank = _candidates(conn, course_id, query, qvec, sources)

    rrf: dict[int, float] = {}
    if mode == "vector":
        rrf = {u: 1.0 / (RRF_K + r) for u, r in vec_rank.items()}
    else:
        for ranks in (fts_rank, vec_rank):
            for u, r in ranks.items():
                rrf[u] = rrf.get(u, 0.0) + 1.0 / (RRF_K + r)
    pool = sorted(rrf, key=lambda u: (-rrf[u], u))[:DIRECT_POOL]

    units: dict[int, dict] = {}
    if pool:
        units = {r["id"]: r for r in conn.execute(
            "SELECT id, origin, text FROM content_units WHERE id = ANY(%s)", (pool,)).fetchall()}

    rerank: dict[int, float] = {}
    rerank_model = None
    rerank_threshold = None
    if mode == "rerank":
        rerank_model = models.model_id("rerank")
        scores, _ = models.rerank(query, [units[u]["text"] for u in pool])
        rerank = dict(zip(pool, scores, strict=True))
        order = sorted(pool, key=lambda u: (-rerank[u], u))
    else:
        order = pool
    final = order[:FINAL_K]
    top = rerank[final[0]] if rerank and final else None

    sufficient, run_id = False, None
    if final:
        if mode == "rerank":
            rerank_threshold = get_threshold(conn, settings, "sufficiency", rerank_model)
        passes = rerank_threshold is None or (top is not None and top >= rerank_threshold["value"])
        if passes:  # the verifier is only asked when the score already clears the bar
            passages = "\n\n".join(f"[U{u}] {units[u]['text']}" for u in final)
            done = models.complete("verify", "sufficiency", {"question": query, "passages": passages},
                                   SufficiencyCheck, fresh=True)
            sufficient, run_id = done.output.sufficient, done.run_id

    rid = conn.execute(
        """INSERT INTO retrievals (course_id, query, scope, mode, embedding_model_id, reranker_model_id,
                                   sufficiency_threshold_id, top_rerank_score, sufficiency_run_id, sufficient)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (course_id, query, Jsonb(scope), mode, models.model_id("embed"), rerank_model,
         rerank_threshold["id"] if rerank_threshold else None, top, run_id, sufficient)).fetchone()["id"]
    rank_of = {u: i for i, u in enumerate(final, 1)}
    for u in pool:
        conn.execute(
            """INSERT INTO retrieval_results (retrieval_id, unit_id, via, fts_rank, vec_rank, rrf, rerank_score, final_rank)
               VALUES (%s, %s, 'direct', %s, %s, %s, %s, %s)""",
            (rid, u, fts_rank.get(u), vec_rank.get(u), rrf[u], rerank.get(u), rank_of.get(u)))
    return Retrieval(
        id=rid, course_id=course_id, query=query, mode=mode, sufficient=sufficient, top_rerank_score=top,
        units=[ScoredUnit(unit_id=u, origin=units[u]["origin"], via="direct", rrf=rrf[u], rerank_score=rerank.get(u))
               for u in final],
        texts={u: units[u]["text"] for u in final}, nearest=final[:2], sufficiency_run_id=run_id)
