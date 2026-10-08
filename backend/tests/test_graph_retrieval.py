"""SPEC §7: graph expansion happens before reranking, graph units compete on the reranker score and carry
via='graph' plus their concept path; eligibility and scope rules hold for graph units too."""

import pytest
from conftest import pad, run_pipeline
from test_taxonomy import TERMS, TEXTS, TRUTH

from app import retrieval

N_FILLER = 35
QUERY = "learning rate step size update"


@pytest.fixture
def gx(stack, seed, conn):
    """Filler units first, so that every relevant unit without word overlap falls outside the 30-unit direct pool."""
    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    fillers = [pad(f"Zebra crossing note {i} explains road safety for pedestrians.") for i in range(N_FILLER)]
    cid, _, units = seed(fillers + TEXTS)
    run_pipeline(stack)
    # the cross-encoder knows gradient descent and the learning rate are about the query; the lexical pool does not
    stack.reranker.score = lambda q, texts: [0.9 if ("learning rate" in t or "Gradient descent" in t) else 0.1 for t in texts]
    stack.cid, stack.u = cid, units[N_FILLER:]
    stack.version = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (cid,)).fetchone()["v"]
    return stack


def search(stack, q=QUERY, **kw):
    with stack.pool.connection() as c:
        return retrieval.search(c, stack.models, stack.settings, q, stack.cid, **kw)


def results(conn, r):
    return {x["unit_id"]: x for x in conn.execute("SELECT * FROM retrieval_results WHERE retrieval_id = %s", (r.id,))}


def cid_of(conn, stack, name):
    return conn.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND name = %s", (stack.version, name)).fetchone()["id"]


def test_graph_units_join_the_pool_before_reranking(gx, conn):
    u = gx.u
    plain = search(gx, mode="rerank")
    assert plain.sufficient and u[2] not in plain.unit_ids                       # not in the lexical pool, no expansion
    assert all(x["via"] == "direct" for x in results(conn, plain).values())

    full = search(gx)                                                             # default mode is full
    rows = results(conn, full)
    lr, gd = cid_of(conn, gx, "learning rate"), cid_of(conn, gx, "gradient descent")
    assert rows[u[2]]["via"] == "graph" and rows[u[2]]["graph_path"][-1] == gd          # a seed concept or a prerequisite of one
    assert rows[u[2]]["rerank_score"] == pytest.approx(0.9)                        # scored by the same reranker as direct units
    assert rows[u[2]]["final_rank"] is not None and u[2] in full.unit_ids
    gu = next(x for x in full.units if x.unit_id == u[2])
    assert gu.via == "graph" and gu.graph_path[-1] == gd and gu.rerank_score == pytest.approx(0.9)
    # a sibling in the same topic comes with the topic in its path
    overfit = cid_of(conn, gx, "overfitting")
    sib = rows[u[4]]
    assert sib["via"] == "graph" and sib["graph_path"][0] == lr and sib["graph_path"][-1] == overfit and len(sib["graph_path"]) == 3
    assert sib["rerank_score"] == pytest.approx(0.1) and sib["final_rank"] is None
    # graph units are a bounded addition and only definition/figure units of related concepts
    graph_rows = [x for x in rows.values() if x["via"] == "graph"]
    assert 0 < len(graph_rows) <= retrieval.GRAPH_UNITS
    roles = {r["role"] for r in conn.execute("SELECT role FROM unit_concepts WHERE unit_id = ANY(%s) AND taxonomy_version_id = %s AND status = 'accepted'"
                                             " AND concept_id IN (%s, %s, %s)", ([x["unit_id"] for x in graph_rows], gx.version, lr, gd, overfit))}
    assert roles <= {"definition", "figure", "mention", "example"}
    assert all(x["unit_id"] in {*u} for x in graph_rows)
    rec = conn.execute("SELECT * FROM retrievals WHERE id = %s", (full.id,)).fetchone()
    assert rec["mode"] == "full" and rec["taxonomy_version_id"] == gx.version and rec["reranker_model_id"]
    # the graph unit competes: with a reranker that does not like it, it is in the pool but not in the context
    gx.reranker.score = lambda q, texts: [0.9 if "learning rate" in t else 0.1 for t in texts]
    cold = search(gx)
    assert results(conn, cold)[u[2]]["via"] == "graph" and results(conn, cold)[u[2]]["final_rank"] is None
    assert u[2] not in cold.unit_ids


def test_graph_units_obey_eligibility_and_scope(gx, conn):
    u = gx.u
    conn.execute("UPDATE content_units SET retired_at = now() WHERE id = %s", (u[2],))
    conn.commit()
    r = search(gx)
    assert u[2] not in results(conn, r)                                          # retired: not even a candidate
    conn.execute("UPDATE content_units SET retired_at = NULL WHERE id = %s", (u[2],))
    # a tag that still waits for review does not seed or feed the graph
    conn.execute("UPDATE unit_concepts SET status = 'needs_review' WHERE unit_id = %s", (u[2],))
    conn.commit()
    r = search(gx)
    assert u[2] not in results(conn, r)
    conn.execute("UPDATE unit_concepts SET status = 'accepted' WHERE unit_id = %s", (u[2],))
    conn.commit()
    assert u[2] in results(conn, search(gx))

    # concept scope: only units with an accepted tag on a concept in scope, graph units included
    lr = cid_of(conn, gx, "learning rate")
    r = search(gx, scope={"concept_ids": [lr]})
    assert r.unit_ids == {u[3]} and all(x["via"] == "direct" for x in results(conn, r).values())
    topic = conn.execute("SELECT parent_id FROM concepts WHERE id = %s", (lr,)).fetchone()["parent_id"]
    r = search(gx, scope={"topic_ids": [topic]})
    assert r.unit_ids <= {u[3], u[4]} and u[3] in r.unit_ids                      # the topic's concepts' units only
    with pytest.raises(retrieval.RetrievalError, match="not in the active taxonomy"):
        search(gx, scope={"topic_ids": [lr]})                                     # a concept is not a topic
    with pytest.raises(retrieval.RetrievalError, match="list of integers"):
        search(gx, scope={"concept_ids": "x"})
    # a source that is not ready contributes nothing, graph units included
    conn.execute("UPDATE sources SET state = 'processing'")
    conn.commit()
    r = search(gx)
    assert not r.units and not results(conn, r)


def test_expansion_needs_an_active_taxonomy(stack, ingest, conn):
    from conftest import CORPUS
    cid, _ = ingest(CORPUS)                     # serving with an empty taxonomy: nothing to expand, nothing breaks
    with stack.pool.connection() as c:
        r = retrieval.search(c, stack.models, stack.settings, "What is gradient descent?", cid, mode="full")
    assert r.sufficient and all(u.via == "direct" for u in r.units)
