"""Hybrid search over one course. SPEC §7.

search(): filter to the course (and optional source / concept / topic scope) -> FTS top 50 + vector
top 50 -> RRF (k=60), top 30 direct pool -> [full only] graph expansion -> cross-encoder rerank of the
whole pool -> top 8 -> sufficiency (top rerank >= calibrated threshold AND the verifier says the
passages answer the question). Every candidate is persisted in `retrieval_results` with its ranks,
scores, `via` and graph path.
Modes: vector | hybrid | rerank | full. `rerank` and `full` differ only in the graph expansion, which
adds up to 10 definition/figure units of the concepts around the top 5 direct units (their concepts,
accepted prerequisites and topic siblings) BEFORE reranking, so a graph unit reaches the context only
if the reranker scores it high enough against the query.
Only origin source/derived units of ready, non-retired sources in the course are eligible, and graph
units obey the same filters and scope.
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
SEED_UNITS = 5          # top direct units whose concepts seed the graph expansion
GRAPH_UNITS = 10        # most graph units added to the pool
MODES = ("vector", "hybrid", "rerank", "full")
SCOPE_KEYS = {"source_ids", "concept_ids", "topic_ids"}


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
               AND (%(sources)s::int[] IS NULL OR c.source_id = ANY(%(sources)s))
               AND (%(concepts)s::int[] IS NULL OR EXISTS (
                    SELECT 1 FROM unit_concepts uc WHERE uc.unit_id = c.id AND uc.status = 'accepted'
                           AND uc.concept_id = ANY(%(concepts)s)))"""


def _candidates(conn: psycopg.Connection, course_id: int, query: str, qvec: list[float],
                sources: list[int] | None, concepts: list[int] | None) -> tuple[dict[int, int], dict[int, int]]:
    """(fts_rank, vec_rank) by unit id, 1-based."""
    p = {"course": course_id, "sources": sources, "concepts": concepts, "q": query, "v": vec_literal(qvec),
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


def _concept_scope(conn: psycopg.Connection, version_id: int | None, scope: dict) -> list[int] | None:
    """Concept ids of the active version that a concept/topic scope selects (topics expand to their concepts)."""
    ids, topics = scope.get("concept_ids"), scope.get("topic_ids")
    if ids is None and topics is None:
        return None
    if version_id is None:
        raise RetrievalError("concept and topic scopes need an active taxonomy")
    out: set[int] = set()
    if ids is not None:
        rows = conn.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND kind = 'concept'"
                            " AND id = ANY(%s)", (version_id, ids)).fetchall()
        if {r["id"] for r in rows} != set(ids):
            raise RetrievalError("scope.concept_ids contains a concept that is not in the active taxonomy")
        out |= set(ids)
    if topics is not None:
        rows = conn.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND kind = 'topic'"
                            " AND id = ANY(%s)", (version_id, topics)).fetchall()
        if {r["id"] for r in rows} != set(topics):
            raise RetrievalError("scope.topic_ids contains a topic that is not in the active taxonomy")
        out |= {r["id"] for r in conn.execute("SELECT id FROM concepts WHERE parent_id = ANY(%s)", (topics,))}
    return sorted(out) or [-1]      # an empty selection matches nothing


def _expand(conn: psycopg.Connection, course_id: int, version_id: int, pool: list[int], qvec: list[float],
            sources: list[int] | None, concepts: list[int] | None) -> dict[int, list[int]]:
    """Graph expansion (SPEC §7 step 4): units to add to the pool, each with the concept path that led to it.

    Seeds are the accepted concepts of the top SEED_UNITS direct units. Related concepts are their accepted
    direct prerequisites and the other concepts of the same topic. Of the related concepts'
    definition/figure units that are not in the pool yet, the GRAPH_UNITS closest to the query are added.
    """
    path: dict[int, list[int]] = {}                    # concept id -> path; first found wins: seed, prereq, sibling
    for r in conn.execute(
            """SELECT DISTINCT concept_id FROM unit_concepts WHERE unit_id = ANY(%s) AND status = 'accepted'
                      AND taxonomy_version_id = %s ORDER BY concept_id""", (pool[:SEED_UNITS], version_id)):
        path[r["concept_id"]] = [r["concept_id"]]
    seeds = list(path)
    if not seeds:
        return {}
    for r in conn.execute("SELECT src, dst FROM prerequisites WHERE taxonomy_version_id = %s AND dst = ANY(%s)"
                          " ORDER BY dst, src", (version_id, seeds)):
        path.setdefault(r["src"], [r["dst"], r["src"]])
    for r in conn.execute(
            """SELECT s.id AS seed, s.parent_id AS topic, o.id AS sibling FROM concepts s
               JOIN concepts o ON o.parent_id = s.parent_id AND o.id <> s.id AND o.kind = 'concept'
               WHERE s.id = ANY(%s) AND s.parent_id IS NOT NULL ORDER BY s.id, o.id""", (seeds,)):
        path.setdefault(r["sibling"], [r["seed"], r["topic"], r["sibling"]])
    rank = {c: i for i, c in enumerate(path)}
    rows = conn.execute(
        f"""SELECT c.id, uc.concept_id, c.embedding <=> %(v)s::vector AS dist
            FROM unit_concepts uc JOIN content_units c ON c.id = uc.unit_id JOIN sources s ON s.id = c.source_id
            WHERE {_ELIGIBLE} AND uc.status = 'accepted' AND uc.taxonomy_version_id = %(version)s
                  AND uc.role IN ('definition', 'figure') AND uc.concept_id = ANY(%(related)s)
                  AND c.id <> ALL(%(pool)s) AND c.embedding IS NOT NULL""",
        {"course": course_id, "sources": sources, "concepts": concepts, "v": vec_literal(qvec),
         "version": version_id, "related": list(path), "pool": pool}).fetchall()
    best: dict[int, tuple[float, int]] = {}            # unit -> (distance, concept rank); a unit may carry several concepts
    for r in rows:
        key = (r["dist"], rank[r["concept_id"]])
        if r["id"] not in best or rank[r["concept_id"]] < best[r["id"]][1]:
            best[r["id"]] = key
    chosen = sorted(best, key=lambda u: (best[u][0], u))[:GRAPH_UNITS]
    by_rank = {v: k for k, v in rank.items()}
    return {u: path[by_rank[best[u][1]]] for u in chosen}


def search(conn: psycopg.Connection, models: Models, settings: Settings, query: str, course_id: int,
           scope: dict | None = None, mode: str = "full") -> Retrieval:
    """Run one retrieval and persist it. `conn` is the caller's transaction."""
    if mode not in MODES:
        raise RetrievalError(f"unknown mode {mode!r}")
    scope = scope or {}
    if set(scope) - SCOPE_KEYS:
        raise RetrievalError(f"unsupported scope keys {sorted(set(scope) - SCOPE_KEYS)}")
    for key in SCOPE_KEYS & set(scope):
        if not isinstance(scope[key], list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in scope[key]):
            raise RetrievalError(f"scope.{key} must be a list of integers")
    sources = scope.get("source_ids")
    if sources is not None:
        found = {r["id"] for r in conn.execute(
            "SELECT id FROM sources WHERE course_id = %s AND id = ANY(%s)", (course_id, sources)).fetchall()}
        if set(sources) - found:
            raise RetrievalError("scope.source_ids contains a source that is not in this course")
    version_id = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s",
                              (course_id,)).fetchone()["v"]
    concepts = _concept_scope(conn, version_id, scope)

    qvec = models.embed([query])[0]  # model runs commit on their own: a failed request still leaves its record
    fts_rank, vec_rank = _candidates(conn, course_id, query, qvec, sources, concepts)

    rrf: dict[int, float] = {}
    if mode == "vector":
        rrf = {u: 1.0 / (RRF_K + r) for u, r in vec_rank.items()}
    else:
        for ranks in (fts_rank, vec_rank):
            for u, r in ranks.items():
                rrf[u] = rrf.get(u, 0.0) + 1.0 / (RRF_K + r)
    pool = sorted(rrf, key=lambda u: (-rrf[u], u))[:DIRECT_POOL]

    graph: dict[int, list[int]] = {}                   # unit id -> concept path, graph units only
    if mode == "full" and version_id is not None and pool:
        graph = _expand(conn, course_id, version_id, pool, qvec, sources, concepts)
    candidates = pool + list(graph)

    units: dict[int, dict] = {}
    if candidates:
        units = {r["id"]: r for r in conn.execute(
            "SELECT id, origin, text FROM content_units WHERE id = ANY(%s)", (candidates,)).fetchall()}

    rerank: dict[int, float] = {}
    rerank_model = None
    rerank_threshold = None
    if mode in ("rerank", "full"):
        rerank_model = models.model_id("rerank")
        scores, _ = models.rerank(query, [units[u]["text"] for u in candidates])
        rerank = dict(zip(candidates, scores, strict=True))
        order = sorted(candidates, key=lambda u: (-rerank[u], u))
    else:
        order = pool
    final = order[:FINAL_K]
    top = rerank[final[0]] if rerank and final else None

    sufficient, run_id = False, None
    if final:
        if rerank_model is not None:
            rerank_threshold = get_threshold(conn, settings, "sufficiency", rerank_model)
        passes = rerank_threshold is None or (top is not None and top >= rerank_threshold["value"])
        if passes:  # the verifier is only asked when the score already clears the bar
            passages = "\n\n".join(f"[U{u}] {units[u]['text']}" for u in final)
            done = models.complete("verify", "sufficiency", {"question": query, "passages": passages},
                                   SufficiencyCheck, fresh=True)
            sufficient, run_id = done.output.sufficient, done.run_id

    rid = conn.execute(
        """INSERT INTO retrievals (course_id, taxonomy_version_id, query, scope, mode, embedding_model_id,
                                   reranker_model_id, sufficiency_threshold_id, top_rerank_score,
                                   sufficiency_run_id, sufficient)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (course_id, version_id, query, Jsonb(scope), mode, models.model_id("embed"), rerank_model,
         rerank_threshold["id"] if rerank_threshold else None, top, run_id, sufficient)).fetchone()["id"]
    rank_of = {u: i for i, u in enumerate(final, 1)}
    for u in candidates:
        conn.execute(
            """INSERT INTO retrieval_results (retrieval_id, unit_id, via, graph_path, fts_rank, vec_rank, rrf,
                                              rerank_score, final_rank)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (rid, u, "graph" if u in graph else "direct", graph.get(u), fts_rank.get(u), vec_rank.get(u), rrf.get(u),
             rerank.get(u), rank_of.get(u)))
    return Retrieval(
        id=rid, course_id=course_id, query=query, mode=mode, sufficient=sufficient, top_rerank_score=top,
        units=[ScoredUnit(unit_id=u, origin=units[u]["origin"], via="graph" if u in graph else "direct",
                          graph_path=graph.get(u), rrf=rrf.get(u), rerank_score=rerank.get(u)) for u in final],
        texts={u: units[u]["text"] for u in final}, nearest=final[:2], sufficiency_run_id=run_id)
