"""Slice 2: versioned taxonomy build, tagging, prerequisites, activation, migration, graph API.
Model calls use the deterministic fakes (tests/fakes.py); what is checked is the pipeline's rules, not model quality."""

import pytest
from conftest import pad, run_pipeline

from app import courses, retrieval, taxonomy

TERMS = [
    {"name": "loss function", "definition": "A loss function measures how wrong a model's predictions are.",
     "forms": ["loss function"]},
    {"name": "mean squared error", "definition": "Mean squared error is the average squared difference between predictions and targets.",
     "forms": ["mean squared error", "MSE"]},
    {"name": "gradient descent", "definition": "Gradient descent minimises a loss by stepping against the gradient.",
     "forms": ["gradient descent", "GD"]},
    {"name": "learning rate", "definition": "The learning rate sets how large each update step is.", "forms": ["learning rate"]},
    {"name": "regularization", "definition": "Regularization adds a penalty on large weights to the loss.",
     "forms": ["regularization"]},
    {"name": "overfitting", "definition": "Overfitting is fitting noise in the training data so new data is predicted badly.",
     "forms": ["overfitting"]},
]
TRUTH = [("loss function", "gradient descent"), ("gradient descent", "learning rate"),
         ("loss function", "mean squared error")]
TEXTS = [
    pad("Loss function is the score of how wrong predictions are; training tries to make it small."),
    pad("Mean squared error (MSE) is a loss function that averages the squared errors of a model."),
    pad("Gradient descent minimises a loss function by stepping against the gradient of the loss."),
    pad("The learning rate sets the step size on every update, and it must be tuned."),
    pad("Overfitting means fitting noise in the training data, so new data is predicted badly."),
    "Thanks for coming to class today.",
    pad("Please remember to bring a pencil and a calculator to the next meeting of the course."),
    pad("For MSE the example errors 1 and 3 give a value of five, what is asked next?"),
    pad("For GD the example step is 0.1 times the gradient, so what is the new weight?"),
]


@pytest.fixture
def tx(stack, seed, conn):
    """A built and activated taxonomy over TEXTS."""
    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    cid, sid, units = seed(TEXTS)
    run_pipeline(stack)
    stack.cid, stack.sid, stack.units = cid, sid, units
    return stack


def rows(conn, sql, *a):
    return conn.execute(sql, a).fetchall()


def test_build_and_activate_first_version(tx, conn):
    c = tx.cid
    course = conn.execute("SELECT * FROM courses WHERE id = %s", (c,)).fetchone()
    assert course["state"] == "ready" and course["active_taxonomy_version_id"]
    v = conn.execute("SELECT * FROM taxonomy_versions WHERE id = %s", (course["active_taxonomy_version_id"],)).fetchone()
    assert v["version"] == 1 and v["status"] == "activated" and v["parent_version_id"] is None
    assert set(v["config"]["models"]) == {"gen", "verify", "embed"} and v["config"]["source_ids"] == [tx.sid]
    assert set(v["config"]["thresholds"]) == {"cluster_distance", "tag_min_cosine", "edge_confidence"}
    assert any("concept count 5 is outside the advisory range 30-80" in w for w in v["warnings"])
    names = {r["name"]: r for r in rows(conn, "SELECT * FROM concepts WHERE taxonomy_version_id = %s AND kind = 'concept'", v["id"])}
    assert set(names) == {"loss function", "mean squared error", "gradient descent", "learning rate", "overfitting"}
    assert names["mean squared error"]["aliases"] == ["MSE"] and names["gradient descent"]["aliases"] == ["GD"]
    assert all(r["embedding"] is not None and r["parent_id"] for r in names.values())
    order = [r["name"] for r in sorted(names.values(), key=lambda r: r["syllabus_order"])]
    assert order == ["loss function", "mean squared error", "gradient descent", "learning rate", "overfitting"]
    topics = rows(conn, "SELECT * FROM concepts WHERE taxonomy_version_id = %s AND kind = 'topic' ORDER BY syllabus_order", v["id"])
    assert [t["name"] for t in topics] == ["Topic 1", "Topic 2"] and all(t["parent_id"] is None for t in topics)
    # course-state history: ingesting -> building_taxonomy -> filling_bank -> ready (bank fill is slice 3)
    events = [(e["from_state"], e["to_state"]) for e in rows(conn, "SELECT * FROM course_events WHERE course_id = %s ORDER BY id", c)]
    assert events[-3:] == [("ingesting", "building_taxonomy"), ("building_taxonomy", "filling_bank"), ("filling_bank", "ready")]
    assert rows(conn, "SELECT count(*) AS n FROM concept_migrations")[0]["n"] == 0    # first version: nothing to migrate


def test_tagging_untagged_and_roles(tx, conn):
    v = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (tx.cid,)).fetchone()["v"]
    status = {r["unit_id"]: r for r in rows(conn, "SELECT * FROM unit_tagging WHERE taxonomy_version_id = %s", v)}
    assert len(status) == len(TEXTS)                       # every eligible unit has an outcome
    u = tx.units
    assert status[u[5]]["status"] == "untagged" and status[u[5]]["reason"] == "too_short"
    assert status[u[6]]["status"] == "untagged" and status[u[6]]["reason"] == "no_concepts"
    assert all(status[x]["status"] == "tagged" for x in (u[0], u[1], u[2], u[3], u[4], u[7], u[8]))
    tags = {(r["unit_id"], r["name"]): r for r in rows(
        conn, "SELECT uc.*, c.name FROM unit_concepts uc JOIN concepts c ON c.id = uc.concept_id WHERE uc.taxonomy_version_id = %s", v)}
    assert tags[(u[2], "gradient descent")]["role"] == "definition" and tags[(u[2], "loss function")]["role"] == "mention"
    w = [t["weight"] for (uid, _), t in tags.items() if uid == u[2]]
    assert w == pytest.approx([0.5, 0.5]) and all(t["status"] == "accepted" and t["match_cosine"] > 0.6 for t in tags.values())
    # the abbreviation resolves to its canonical concept
    assert (u[7], "mean squared error") in tags and (u[8], "gradient descent") in tags and tags[(u[8], "gradient descent")]["role"] == "example"
    # extraction runs are recorded for tagged and model-checked units; the reason-only ones have none
    assert status[u[0]]["extraction_run_id"] and status[u[5]]["extraction_run_id"] is None


def test_prerequisite_graph_is_evidence_based_and_acyclic(tx, conn):
    v = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (tx.cid,)).fetchone()["v"]
    e = rows(conn, """SELECT e.*, s.name AS sname, d.name AS dname FROM concept_edges e
                      JOIN concepts s ON s.id = e.src JOIN concepts d ON d.id = e.dst WHERE e.taxonomy_version_id = %s""", v)
    accepted = {(r["sname"], r["dname"]): r for r in e if r["status"] == "accepted"}
    assert set(accepted) == set(TRUTH)
    for r in accepted.values():
        assert r["confidence"] >= 0.7 and r["threshold_id"] and r["verification_id"]
        ev = rows(conn, "SELECT unit_id FROM concept_edge_evidence WHERE src = %s AND dst = %s", r["src"], r["dst"])
        assert ev and all(x["unit_id"] in tx.units for x in ev)
    assert {"structural"} <= set(accepted[("loss function", "gradient descent")]["candidate_sources"])
    assert "llm" in accepted[("gradient descent", "learning rate")]["candidate_sources"]
    # everything else that was proposed was rejected, with a reason, and is not part of the graph
    rejected = [r for r in e if r["status"] != "accepted"]
    assert rejected and all(r["status"] == "rejected" and r["reason"] for r in rejected)
    assert {r["status"] for r in e} <= {"accepted", "rejected"}
    # verification: generator = gen (LLM-proposed batch) or none (structural/semantic only); verifier = another family
    vs = rows(conn, "SELECT * FROM verifications WHERE target_kind = 'prereq_edges'")
    assert vs and {x["verifier_family"] for x in vs} == {"gemma"}
    assert {x["level"] for x in vs} <= {3, None} and 3 in {x["level"] for x in vs}
    assert all(x["details"]["threshold_id"] for x in vs)
    # the view is acyclic: no concept is its own prerequisite
    cyc = conn.execute("""WITH RECURSIVE r(s, d) AS (SELECT src, dst FROM prerequisites UNION
                                                      SELECT r.s, p.dst FROM r JOIN prerequisites p ON p.src = r.d)
                          SELECT count(*) AS n FROM r WHERE s = d""").fetchone()["n"]
    assert cyc == 0


# --- clustering -----------------------------------------------------------------------------------------

def test_cluster_is_average_linkage_and_deterministic():
    import numpy as np

    from app.taxonomy import cluster
    v = np.array([[1, 0, 0], [0.99, 0.1, 0], [0, 1, 0], [0.05, 0.99, 0], [0, 0, 1.0]])
    assert cluster(v, 0.1) == [0, 0, 1, 1, 2]
    assert cluster(v, 1e-6) == [0, 1, 2, 3, 4]              # nothing is close enough: no merge
    assert cluster(v, 1.5) == [0] * 5                        # everything merges below the max distance
    assert cluster(v[:1], 0.3) == [0]
    # average linkage: a chain does not collapse (single linkage would merge all three at 0.3)
    chain = np.array([[1, 0], [np.cos(0.5), np.sin(0.5)], [np.cos(1.0), np.sin(1.0)]])
    assert cluster(chain, 0.2) == [0, 0, 1] or cluster(chain, 0.2) == [0, 1, 1]


# --- rules of the build -------------------------------------------------------------------------------

def build(stack, seed, texts=None, **hooks):
    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    for k, v in hooks.items():
        setattr(stack.chat, k, v)
    cid, sid, units = seed(texts or TEXTS)
    run_pipeline(stack)
    stack.cid, stack.sid, stack.units = cid, sid, units
    return cid


def edges(conn, cid, status=None):
    return {(r["sname"], r["dname"]): r for r in rows(
        conn, """SELECT e.*, s.name AS sname, d.name AS dname FROM concept_edges e JOIN concepts s ON s.id = e.src
                 JOIN concepts d ON d.id = e.dst JOIN courses c ON c.active_taxonomy_version_id = e.taxonomy_version_id
                 WHERE c.id = %s""", cid) if status is None or r["status"] == status}


def test_cycle_is_rejected_and_recorded(stack, seed, conn):
    truth = [("loss function", "gradient descent"), ("gradient descent", "learning rate"),
             ("learning rate", "loss function")]
    conf = {"gradient descent": 0.95, "learning rate": 0.9, "loss function": 0.8}

    def hook(cands, verdicts):
        for c, v in zip(cands, verdicts, strict=True):
            if v["relation"] != "none":
                v["confidence"] = conf[c["b"] if v["relation"] == "a_prereq_of_b" else c["a"]]
        return verdicts
    stack.chat.edge_hook = hook
    stack.chat.terms, stack.chat.prereq_truth = TERMS, truth
    cid, _, _ = seed(TEXTS)
    run_pipeline(stack)
    e = edges(conn, cid)
    assert e[("loss function", "gradient descent")]["status"] == "accepted"
    assert e[("gradient descent", "learning rate")]["status"] == "accepted"
    cyc = e[("learning rate", "loss function")]
    assert cyc["status"] == "rejected_cycle" and cyc["confidence"] == pytest.approx(0.8)
    assert "loss function -> gradient descent -> learning rate -> loss function" in cyc["reason"]
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
    assert set(edges(conn, cid, "accepted")) == {("loss function", "gradient descent"), ("gradient descent", "learning rate")}


def test_verifier_output_is_checked_fail_closed(stack, seed, conn):
    def hook(cands, verdicts):
        out = [v for v in verdicts if v["idx"] != 0]                    # idx 0 has no verdict
        if len(verdicts) > 1:
            out.append(dict(verdicts[1]))                              # idx 1 has two
        for v in out:
            v["evidence_unit_ids"] = v["evidence_unit_ids"] + [999999]  # an id outside the pack is ignored
        return out
    cid = build(stack, seed, edge_hook=hook)
    e = edges(conn, cid)
    assert not edges(conn, cid, "accepted") or all(  # anything accepted cited a unit from its own pack
        rows(conn, "SELECT unit_id FROM concept_edge_evidence WHERE src = %s AND dst = %s", r["src"], r["dst"])
        for r in edges(conn, cid, "accepted").values())
    reasons = {r["reason"] for r in e.values() if r["status"] == "rejected"}
    assert "verdict missing" in reasons and "duplicate verdicts" in reasons
    assert rows(conn, "SELECT 1 FROM verifications WHERE NOT passed")          # the malformed batch is recorded as not passed
    assert not rows(conn, "SELECT 1 FROM concept_edge_evidence WHERE unit_id = 999999")


def test_invalid_verifier_json_rejects_the_batch_but_not_the_build(stack, seed, conn):
    stack.chat.raw_hook = lambda name: "not json" if name == "EdgeVerdicts" else None
    cid = build(stack, seed)
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
    e = edges(conn, cid)
    assert e and not edges(conn, cid, "accepted")
    assert any(r["reason"].startswith("verifier_invalid") for r in e.values() if r["verification_id"] is None)
    assert rows(conn, "SELECT 1 FROM model_runs WHERE status = 'invalid_output' AND role = 'verify'")


def test_low_confidence_and_relation_none_are_not_accepted(stack, seed, conn):
    def hook(cands, verdicts):
        for v in verdicts:
            if v["relation"] != "none":
                v["confidence"] = 0.4
        return verdicts
    cid = build(stack, seed, edge_hook=hook)
    assert not edges(conn, cid, "accepted")
    assert any("below threshold" in r["reason"] and r["confidence"] == pytest.approx(0.4) for r in edges(conn, cid).values())


def test_candidates_without_evidence_are_rejected_without_a_model_call(stack, seed, conn):
    def only_mentions(text, modality, concepts):
        return [{**c, "role": "mention"} for c in concepts]         # no definition units anywhere
    cid = build(stack, seed, extract_hook=only_mentions)
    e = edges(conn, cid)
    assert e and {r["reason"] for r in e.values()} == {"no_evidence_units"}
    assert all(r["status"] == "rejected" and r["verification_id"] is None and r["confidence"] is None for r in e.values())
    assert not [c for c in stack.chat.calls if c["schema"] == "EdgeVerdicts"]


def test_proposals_with_unknown_names_are_dropped_and_warned(stack, seed, conn):
    def hook(topic, earlier, items):
        return [*items, {"prerequisite": "quantum gravity", "dependent": "learning rate", "reason": "x"},
                {"prerequisite": "learning rate", "dependent": "learning rate", "reason": "self"}]
    cid = build(stack, seed, propose_hook=hook)
    v = conn.execute("""SELECT t.* FROM taxonomy_versions t JOIN courses c ON c.active_taxonomy_version_id = t.id
                        WHERE c.id = %s""", (cid,)).fetchone()
    assert any("named no known concept and were dropped" in w for w in v["warnings"])
    assert v["config"]["stats"]["dropped_proposals"] >= 2


def test_canonical_name_outside_the_cluster_falls_back_with_a_warning(stack, seed, conn):
    cid = build(stack, seed, canon_hook=lambda members, out: {"name": "invented name", "definition": "d"})
    v = conn.execute("""SELECT t.* FROM taxonomy_versions t JOIN courses c ON c.active_taxonomy_version_id = t.id
                        WHERE c.id = %s""", (cid,)).fetchone()
    assert any("canonical name fallback" in w for w in v["warnings"])
    names = {r["name"] for r in rows(conn, "SELECT name FROM concepts WHERE taxonomy_version_id = %s", v["id"])}
    assert "invented name" not in names and {"mean squared error", "mse"} & {n.lower() for n in names}


def test_topic_grouping_is_validated(stack, seed, conn):
    def topics(rows_, default):
        # one real concept only, one unknown name, a topic named like a concept, and a duplicate assignment
        return [{"name": "loss function", "definition": "d", "concepts": ["loss function", "no such concept"]},
                {"name": "Again", "definition": "d", "concepts": ["loss function", "overfitting"]}]
    cid = build(stack, seed, topics_hook=topics)
    v = conn.execute("""SELECT t.* FROM taxonomy_versions t JOIN courses c ON c.active_taxonomy_version_id = t.id
                        WHERE c.id = %s""", (cid,)).fetchone()
    ts = {r["name"]: r for r in rows(conn, "SELECT * FROM concepts WHERE taxonomy_version_id = %s AND kind = 'topic'", v["id"])}
    assert set(ts) == {"loss function (topic)", "Again", "Uncategorized"}         # no name clash, leftovers grouped
    parent = {r["name"]: r["topic"] for r in rows(
        conn, "SELECT c.name, p.name AS topic FROM concepts c JOIN concepts p ON p.id = c.parent_id"
              " WHERE c.taxonomy_version_id = %s", v["id"])}
    assert parent["loss function"] == "loss function (topic)" and parent["overfitting"] == "Again"    # first assignment wins
    assert parent["gradient descent"] == "Uncategorized"
    assert any("unknown concept" in w for w in v["warnings"]) and any("not assigned to a topic" in w for w in v["warnings"])


def test_low_match_cosine_goes_to_review_not_to_the_nearest_concept(stack, seed, conn):
    with stack.pool.connection() as c:                       # seed the provisional row, then raise the bar
        th = retrieval.get_threshold(c, stack.settings, "tag_min_cosine", stack.models.model_id("embed"))
        c.execute("UPDATE thresholds SET value = 0.97 WHERE id = %s", (th["id"],))
    cid = build(stack, seed)
    v = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (cid,)).fetchone()["v"]
    tags = rows(conn, "SELECT uc.*, c.name FROM unit_concepts uc JOIN concepts c ON c.id = uc.concept_id"
                      " WHERE uc.taxonomy_version_id = %s", v)
    review = [t for t in tags if t["status"] == "needs_review"]
    assert review and all(t["match_cosine"] < 0.97 for t in review)
    assert all(t["match_cosine"] >= 0.97 for t in tags if t["status"] == "accepted")
    st = {r["status"]: r["n"] for r in rows(conn, "SELECT status, count(*) AS n FROM unit_tagging WHERE taxonomy_version_id = %s GROUP BY status", v)}
    assert st.get("needs_review", 0) >= 1 and st["untagged"] == 2
    # a unit whose only tags wait for review has status needs_review and feeds nothing
    only_review = conn.execute(
        """SELECT u.unit_id FROM unit_tagging u WHERE u.taxonomy_version_id = %s AND u.status = 'needs_review'
           AND NOT EXISTS (SELECT 1 FROM unit_concepts c WHERE c.unit_id = u.unit_id AND c.status = 'accepted')""", (v,)).fetchone()
    if only_review:
        with conn.transaction():
            assert not conn.execute("SELECT 1 FROM unit_concepts WHERE unit_id = %s AND status = 'accepted'",
                                    (only_review["unit_id"],)).fetchone()
    # the API counts them
    from app import taxonomy_api
    out = taxonomy_api.taxonomy_out(conn, cid)
    assert out.stats.needs_review == st.get("needs_review", 0) and out.stats.untagged == 2
    assert len(out.review_tags) == len(review)


def test_size_warnings_are_advisory_and_do_not_change_the_clustering(stack, seed, conn):
    cid = build(stack, seed)
    v = conn.execute("""SELECT t.* FROM taxonomy_versions t JOIN courses c ON c.active_taxonomy_version_id = t.id
                        WHERE c.id = %s""", (cid,)).fetchone()
    assert [w for w in v["warnings"] if "advisory range" in w] == [
        "concept count 5 is outside the advisory range 30-80", "topic count 2 is outside the advisory range 5-12"]
    assert v["config"]["stats"]["concepts"] == 5                       # not forced toward the target


def rebuild(stack, cid):
    """What POST /rebuild-taxonomy does, then let the workers finish."""
    with stack.pool.connection() as c:
        courses.transition(c, cid, "updating", "t", from_state="ready")
        taxonomy.start_build(c, stack.settings, stack.models, cid, "t")
    run_pipeline(stack)


def count(stack, schema):
    return sum(1 for c in stack.chat.calls if c["schema"] == schema)


def test_model_runs_are_reused_but_the_verifier_is_always_fresh(stack, seed, conn):
    cid = build(stack, seed)
    first = {s: count(stack, s) for s in ("UnitConcepts", "EdgeVerdicts", "TopicGroups")}
    assert first["UnitConcepts"] == 8 and first["EdgeVerdicts"] >= 1      # 9 units, one too short for extraction
    rebuild(stack, cid)
    assert count(stack, "UnitConcepts") == 8 and count(stack, "TopicGroups") == first["TopicGroups"]   # reused
    assert count(stack, "EdgeVerdicts") == 2 * first["EdgeVerdicts"]                                   # never reused


def test_looping_verifier_batch_fails_closed_and_the_build_completes(stack, seed, conn):
    """Regression (diagnostics 2026-10-05): one verify_prereqs batch made Ollama abort with `token repeat limit
    reached` on every attempt, so the build died after 5 attempts. That batch is now rejected and the build finishes."""
    from app.llm import DegenerateOutput
    stack.settings.edge_verify_batch_size = 1

    def hook(cands, verdicts):
        if (cands[0]["a"], cands[0]["b"]) == ("loss function", "gradient descent"):
            raise DegenerateOutput("Ollama /api/chat returned 500: prediction aborted, token repeat limit reached")
        return verdicts
    cid = build(stack, seed, edge_hook=hook)
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
    job = conn.execute("SELECT * FROM jobs WHERE course_id = %s AND kind = 'build_taxonomy'", (cid,)).fetchone()
    assert job["status"] == "succeeded" and job["attempts"] == 1
    e = edges(conn, cid)
    looped = e[("loss function", "gradient descent")]
    assert looped["status"] == "rejected" and "token repeat limit" in looped["reason"]
    assert ("gradient descent", "learning rate") in edges(conn, cid, "accepted")       # the other batches still count
    v = conn.execute("SELECT warnings FROM taxonomy_versions WHERE course_id = %s", (cid,)).fetchone()
    assert any("verify prerequisites, batch" in w and "token repeat limit" in w for w in v["warnings"])


def test_dead_build_retry_keeps_finished_work_and_names_the_failing_stage(stack, seed, client, conn):
    """A verifier failure that is not an invalid output still fails the attempt. Retries (automatic and manual)
    reuse every finished model run of the job, write no partial version, and the error says where it failed."""
    stack.settings.edge_verify_batch_size = 1
    broken = {"on": True}

    def hook(cands, verdicts):
        if broken["on"] and (cands[0]["a"], cands[0]["b"]) == ("gradient descent", "learning rate"):
            raise RuntimeError("connection reset")
        return verdicts
    cid = build(stack, seed, edge_hook=hook)
    job = conn.execute("SELECT * FROM jobs WHERE course_id = %s AND kind = 'build_taxonomy'", (cid,)).fetchone()
    assert job["status"] == "dead"
    assert ("TaxonomyError: taxonomy stage 'verify prerequisites, batch" in job["last_error"]
            and "verify (model gemma, prompt verify_prereqs v1) call failed: RuntimeError: connection reset"
            in job["last_error"])
    version = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s", (cid,)).fetchone()
    assert version["status"] == "building" and not rows(conn, "SELECT 1 FROM concepts WHERE taxonomy_version_id = %s",
                                                        version["id"])
    build_gen = ("UnitConcepts", "CanonicalConcept", "TopicGroups", "PrereqProposals")
    verify_calls, gen_calls = count(stack, "EdgeVerdicts"), sum(count(stack, s) for s in build_gen)
    ok_before = rows(conn, "SELECT id FROM model_runs WHERE job_id = %s AND role = 'verify' AND status = 'ok'", job["id"])

    broken["on"] = False                                         # the endpoint is back; no re-upload
    assert client.post(f"/jobs/{job['id']}/retry").status_code == 200
    run_pipeline(stack)
    assert client.get(f"/courses/{cid}").json()["state"] == "ready" and active(conn, cid)["id"] == version["id"]
    assert sum(count(stack, s) for s in build_gen) == gen_calls                      # no gen call repeated
    batches = rows(conn, "SELECT count(*) AS n FROM verifications WHERE target_kind = 'prereq_edges'").pop()["n"]
    ok_after = rows(conn, "SELECT id FROM model_runs WHERE job_id = %s AND role = 'verify' AND status = 'ok'", job["id"])
    assert len(ok_after) == batches                                # each verified batch ran ok exactly once
    assert count(stack, "EdgeVerdicts") - verify_calls == batches - len(ok_before)   # only the unfinished ones
    names = [r["name"] for r in rows(conn, "SELECT name FROM concepts WHERE taxonomy_version_id = %s", version["id"])]
    assert len(names) == len(set(names))                           # one write, no duplicate concepts
    assert ("gradient descent", "learning rate") in edges(conn, cid, "accepted")


# --- migration mapping (pure) -------------------------------------------------------------------------

def info(i, name, *units):
    from app.taxonomy_migration import ConceptInfo
    return ConceptInfo(i, name, frozenset(units))


def test_mapping_kinds_and_weights():
    from app.taxonomy_migration import compute_mappings
    old = [info(1, "A", 1, 2, 3), info(2, "B", 4, 5), info(3, "C", 6, 7), info(4, "D", 10, 11, 12, 13), info(5, "E", 20)]
    new = [info(11, "A", 1, 2, 3),                 # same
           info(12, "B2", 4, 5),                  # renamed
           info(13, "CD", 6, 7, 10, 11, 12),      # C and D's overlap: merged input
           info(14, "D-rest", 12, 13),            # D splits (D -> CD and D-rest)
           info(15, "F", 30, 31)]                 # new
    m = {(x.from_id, x.to_id): x for x in compute_mappings(old, new, {}, 0.25)}
    assert m[(1, 11)].kind == "same" and m[(2, 12)].kind == "renamed"
    assert m[(3, 13)].kind == "merged"                               # C feeds CD, and D feeds CD too
    d = [x for x in m.values() if x.from_id == 4]
    assert {x.to_id for x in d} == {13, 14} and {x.kind for x in d} == {"split"}
    assert sum(x.weight for x in d) == pytest.approx(1.0)
    assert {x.to_id: x.weight for x in d} == {13: pytest.approx(3 / 5), 14: pytest.approx(2 / 5)}   # shared units 3 and 2
    assert m[(5, None)].kind == "dropped" and m[(None, 15)].kind == "new"
    assert m[(3, 13)].evidence["via"] == "tags" and 0.3 <= m[(3, 13)].evidence["tag_jaccard"] <= 1
    # weights per old concept sum to 1 for every mapped old concept
    for oid in (1, 2, 3, 4):
        assert sum(x.weight for x in m.values() if x.from_id == oid) == pytest.approx(1.0)


def test_mapping_falls_back_to_embedding_cosine():
    from app.taxonomy_migration import compute_mappings
    old, new = [info(1, "GD", 1)], [info(2, "Gradient descent", 50), info(3, "Other", 51)]
    close = {m.to_id: m for m in compute_mappings(old, new, {(1, 2): 0.9, (1, 3): 0.2}, 0.25)}
    assert close[2].kind == "renamed" and close[2].evidence["via"] == "embedding" and close[3].kind == "new"
    far = {(m.from_id, m.to_id): m.kind for m in compute_mappings(old, new, {(1, 2): 0.6, (1, 3): 0.2}, 0.25)}
    assert far == {(1, None): "dropped", (None, 2): "new", (None, 3): "new"}    # 0.6 < 1 - 0.25: not close enough
    assert compute_mappings([], new, {}, 0.25) and all(m.kind == "new" for m in compute_mappings([], new, {}, 0.25))


# --- learner state carryover --------------------------------------------------------------------------

def test_merge_and_split_state_math():
    from datetime import UTC, datetime

    from app import learner
    params = {"var0": 1.0, "lambda": 1.0}
    t1, t2 = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 5, tzinfo=UTC)
    a = learner.State(0.4, 0.2, 4, 4.0, t1, 1, 3)
    b = learner.State(0.2, 0.5, 2, 2.0, t2, 2, None)
    m = learner.merge_states([a, b], params)
    assert m.theta == pytest.approx((0.4 / 0.2 + 0.2 / 0.5) / (1 / 0.2 + 1 / 0.5))       # precision-weighted mean
    assert m.var == pytest.approx(1 / 7 + 0.01)                                           # 1/sum(1/var) + variance of thetas
    assert (m.n, m.h, m.last, m.exposure, m.self_rating) == (6, 2.0, t2, 3, 3)
    far = learner.merge_states([learner.State(2.0, 0.2, 1, 2, None), learner.State(-2.0, 0.2, 1, 2, None)], params)
    assert far.var == 1.0                                                                 # disagreement is capped at var0
    assert learner.merge_states([a], params) is a
    s = learner.split_state(learner.State(0.5, 0.3, 10, 8.0, t1), 0.7, params)
    assert (s.theta, s.n, s.h, s.last) == (0.5, 7, 8.0, t1) and s.var == pytest.approx(0.3 / 0.7)
    assert learner.split_state(learner.State(0.5, 0.3, 10, 8.0, t1), 0.25, params).var == 1.0    # capped at var0
    # display formulas: forgetting lowers mastery, confidence follows var
    st = learner.State(1.0, 0.25, 3, 2.0, t1)
    assert learner.mastery(st, params, t1) == pytest.approx(learner.sigmoid(1.0))
    assert learner.mastery(st, params, datetime(2026, 1, 3, tzinfo=UTC)) == pytest.approx(learner.sigmoid(1.0 - 0.5))
    assert learner.confidence(st, params) == pytest.approx(0.75)


def make_version(conn, cid, n, status="activated"):
    return conn.execute(
        "INSERT INTO taxonomy_versions (course_id, version, status, config, activated_at)"
        " VALUES (%s, %s, %s, '{}', CASE WHEN %s = 'activated' THEN now() END) RETURNING id", (cid, n, status, status)).fetchone()["id"]


def make_concept(conn, vid, name, order):
    return conn.execute("INSERT INTO concepts (taxonomy_version_id, kind, name, syllabus_order) VALUES (%s, 'concept', %s, %s)"
                        " RETURNING id", (vid, name, order)).fetchone()["id"]


def test_carryover_of_students_questions_and_misconceptions(stack, conn):
    from datetime import UTC, datetime

    from app import taxonomy_migration as tm
    cid = conn.execute("INSERT INTO courses (name) VALUES ('c') RETURNING id").fetchone()["id"]
    v1, v2 = make_version(conn, cid, 1), make_version(conn, cid, 2, "candidate")
    A, B, D, G = (make_concept(conn, v1, n, i) for i, n in enumerate("ABDG"))
    C, E, F = (make_concept(conn, v2, n, i) for i, n in enumerate(["C", "E", "F"]))
    t1, t2 = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 5, tzinfo=UTC)
    s1 = conn.execute("INSERT INTO students (name) VALUES ('s1') RETURNING id").fetchone()["id"]
    s2 = conn.execute("INSERT INTO students (name) VALUES ('s2') RETURNING id").fetchone()["id"]
    for sid, c, th, var, n, h, last in [(s1, A, 0.4, 0.2, 4, 4.0, t1), (s1, B, 0.2, 0.5, 2, 2.0, t2),
                                        (s1, D, 0.5, 0.3, 10, 8.0, t1), (s1, G, 1.0, 0.2, 5, 3.0, t1),
                                        (s2, A, -0.3, 0.4, 1, 2.0, t2)]:
        conn.execute("INSERT INTO student_concepts (student_id, concept_id, theta, theta_var, n_obs, half_life_days,"
                     " last_practiced) VALUES (%s, %s, %s, %s, %s, %s, %s)", (sid, c, th, var, n, h, last))
    run = conn.execute("""INSERT INTO model_runs (model_id, role, prompt_id, input_sha256, status)
                          SELECT m.id, 'gen', p.id, 'x', 'ok' FROM model_configs m, prompts p
                          WHERE m.name = 'qwen' AND p.name = 'answer' LIMIT 1 RETURNING id""").fetchone()["id"]
    qs = {}
    for name, items in {"merged": [(A, 0.5), (B, 0.5)], "split": [(D, 1.0)], "dropped": [(A, 0.5), (G, 0.5)], "single": [(A, 1.0)]}.items():
        q = conn.execute(
            """INSERT INTO questions (course_id, taxonomy_version_id, type, stem, explanation, difficulty_label, b, b_var,
                                      signature, generator_run_id) VALUES (%s, %s, 'short', 's', 'e', 'easy', -1, 1, %s, %s)
               RETURNING id""", (cid, v1, name, run)).fetchone()["id"]
        qs[name] = q
        for c, w in items:
            conn.execute("INSERT INTO question_concepts VALUES (%s, %s, %s)", (q, c, w))
    mA = conn.execute("INSERT INTO misconceptions (concept_id, description) VALUES (%s, 'mA') RETURNING id", (A,)).fetchone()["id"]
    conn.execute("INSERT INTO misconceptions (concept_id, description) VALUES (%s, 'mG')", (G,))

    maps = [tm.Mapping(A, C, "merged", 1.0, {}), tm.Mapping(B, C, "merged", 1.0, {}), tm.Mapping(D, E, "split", 0.7, {}),
            tm.Mapping(D, F, "split", 0.3, {}), tm.Mapping(G, None, "dropped", 1.0, {})]
    with_ids = []
    for m in maps:
        mid = conn.execute(
            "INSERT INTO concept_migrations (from_version_id, to_version_id, from_concept_id, to_concept_id, kind, weight, evidence)"
            " VALUES (%s, %s, %s, %s, %s, %s, '{}') RETURNING id", (v1, v2, m.from_id, m.to_id, m.kind, m.weight)).fetchone()["id"]
        with_ids.append((mid, m))
    tm._carry_students(conn, stack.settings, with_ids)
    tm._carry_questions(conn, v1, with_ids)
    tm._carry_misconceptions(conn, with_ids)
    conn.commit()

    st = {(r["student_id"], r["concept_id"]): r for r in rows(conn, "SELECT * FROM student_concepts WHERE concept_id = ANY(%s)", [C, E, F])}
    c1 = st[(s1, C)]
    assert c1["theta"] == pytest.approx(0.342857, rel=1e-4) and c1["theta_var"] == pytest.approx(1 / 7 + 0.01, rel=1e-4)
    assert (c1["n_obs"], c1["half_life_days"], c1["last_practiced"]) == (6, 2.0, t2)        # n summed, h min, last max
    assert (st[(s1, E)]["theta"], st[(s1, E)]["n_obs"]) == (pytest.approx(0.5), 7) and st[(s1, E)]["theta_var"] == pytest.approx(0.3 / 0.7, rel=1e-4)
    assert st[(s1, F)]["theta_var"] == pytest.approx(1.0) and st[(s1, F)]["n_obs"] == 3
    assert (s2, C) in st and st[(s2, C)]["theta"] == pytest.approx(-0.3) and (s2, E) not in st      # only what the student has
    assert len(st) == 4
    # one migration event per new row, tied to a migration row; state points at its event; dropped carries nothing
    ev = rows(conn, "SELECT * FROM learner_events WHERE kind = 'migration'")
    assert len(ev) == 4 and all(e["before"] is None and e["concept_migration_id"] for e in ev)
    e1 = next(e for e in ev if e["student_id"] == s1 and e["concept_id"] == C)
    assert c1["last_event_id"] == e1["id"] and e1["after"]["theta"] == pytest.approx(c1["theta"])
    assert [x["concept_id"] for x in e1["after"]["carried_from"]] == [A, B]
    assert not rows(conn, "SELECT 1 FROM student_concepts WHERE concept_id = ANY(%s) AND student_id = %s AND theta = 1.0", [C, E, F], s1)
    assert rows(conn, "SELECT count(*) AS n FROM student_concepts WHERE concept_id = ANY(%s)", [A, B, D, G])[0]["n"] == 5   # history stays
    # questions: same/merged carry (weights added, capped at 1); split and dropped do not
    qc = {(r["question_id"], r["concept_id"]): r["weight"] for r in rows(conn, "SELECT * FROM question_concepts WHERE concept_id = ANY(%s)", [C, E, F])}
    assert qc == {(qs["merged"], C): pytest.approx(1.0), (qs["single"], C): pytest.approx(1.0)}
    # misconceptions: copied to the merged concept with their origin; the dropped concept's is not
    mis = rows(conn, "SELECT * FROM misconceptions WHERE concept_id = ANY(%s)", [C, E, F])
    assert [(m["description"], m["migrated_from_id"]) for m in mis] == [("mA", mA)]


# --- activation, rebuild, failure --------------------------------------------------------------------------

@pytest.fixture
def client(stack):
    from fastapi.testclient import TestClient

    from app.main import create_app
    with TestClient(create_app(stack.settings, stack.factory)) as c:
        c.stack = stack
        yield c


def active(conn, cid):
    return conn.execute("""SELECT t.* FROM taxonomy_versions t JOIN courses c ON c.active_taxonomy_version_id = t.id
                           WHERE c.id = %s""", (cid,)).fetchone()


def test_rebuild_after_a_new_source_creates_version_2_and_carries_the_student(tx, seed, client, conn):
    cid = tx.cid
    v1 = active(conn, cid)
    gd = conn.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND name = 'gradient descent'", (v1["id"],)).fetchone()["id"]
    student = conn.execute("INSERT INTO students (name) VALUES ('s') RETURNING id").fetchone()["id"]
    conn.execute("INSERT INTO student_concepts (student_id, concept_id, theta, theta_var, n_obs, half_life_days)"
                 " VALUES (%s, %s, 0.8, 0.3, 5, 6)", (student, gd))
    conn.commit()
    # a new source arrives while the course is ready: ingested, but not tagged by version 1
    new = [pad("Regularization adds a penalty on large weights so that overfitting is reduced."),
           pad("Gradient descent repeats small steps downhill until the loss stops falling.")]
    _, sid2, _ = seed(new, course_id=cid)
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "updating"
    assert client.get(f"/courses/{cid}/taxonomy").json()["version"] == 1

    r = client.post(f"/courses/{cid}/rebuild-taxonomy")
    assert r.status_code == 409  # source arrival automatically scheduled the build
    assert client.get(f"/courses/{cid}").json()["state"] == "updating"
    assert client.post(f"/courses/{cid}/rebuild-taxonomy").status_code == 409        # not ready
    # while it builds, version 1 keeps serving chat and the graph
    assert client.post("/chat", json={"course_id": cid, "message": "What is gradient descent?"}).status_code == 200
    assert client.get(f"/courses/{cid}/taxonomy").json()["version"] == 1
    run_pipeline(tx)

    course = conn.execute("SELECT * FROM courses WHERE id = %s", (cid,)).fetchone()
    v2 = active(conn, cid)
    assert course["state"] == "ready" and v2["version"] == 2 and v2["parent_version_id"] == v1["id"]
    assert v2["config"]["source_ids"] == sorted([tx.sid, sid2])
    assert conn.execute("SELECT status FROM taxonomy_versions WHERE id = %s", (v1["id"],)).fetchone()["status"] == "activated"
    kinds = {}
    for m in rows(conn, "SELECT m.*, c.name FROM concept_migrations m JOIN concepts c ON c.id = coalesce(m.to_concept_id, m.from_concept_id)"
                        " WHERE m.to_version_id = %s", v2["id"]):
        kinds.setdefault(m["kind"], []).append(m["name"])
    assert sorted(kinds["same"]) == sorted(["loss function", "mean squared error", "gradient descent", "learning rate", "overfitting"])
    assert kinds["new"] == ["regularization"] and set(kinds) == {"same", "new"}
    # the student's state carried over, with a migration event; version 1 rows stay for history
    gd2 = conn.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND name = 'gradient descent'", (v2["id"],)).fetchone()["id"]
    st = conn.execute("SELECT * FROM student_concepts WHERE student_id = %s AND concept_id = %s", (student, gd2)).fetchone()
    assert (st["theta"], st["theta_var"], st["n_obs"], st["half_life_days"]) == (pytest.approx(0.8), pytest.approx(0.3), 5, 6)
    ev = conn.execute("SELECT * FROM learner_events WHERE student_id = %s", (student,)).fetchall()
    assert len(ev) == 1 and ev[0]["kind"] == "migration" and ev[0]["concept_id"] == gd2 and st["last_event_id"] == ev[0]["id"]
    assert conn.execute("SELECT count(*) AS n FROM student_concepts WHERE student_id = %s AND concept_id = %s",
                        (student, gd)).fetchone()["n"] == 1
    # the API shows version 2 with its migration table, and version 1 by number
    out = client.get(f"/courses/{cid}/taxonomy").json()
    assert out["version"] == 2 and out["parent_version"] == 1 and out["active"] and out["status"] == "activated"
    assert {m["kind"] for m in out["migrations"]} == {"same", "new"} and out["stats"]["concepts"] == 6
    old = client.get(f"/courses/{cid}/taxonomy", params={"version": 1}).json()
    assert old["version"] == 1 and not old["active"] and old["migrations"] == []
    assert client.get(f"/courses/{cid}/taxonomy", params={"version": 9}).status_code == 404
    client.act_as(student)
    g = client.get(f"/courses/{cid}/graph", params={"student_id": student}).json()
    node = next(n for n in g["nodes"] if n["name"] == "gradient descent")
    assert g["version"] == 2 and node["mastery"] == pytest.approx(0.690, abs=0.001) and node["confidence"] == pytest.approx(0.7)


def test_failed_rebuild_leaves_the_active_version_serving(tx, client, conn):
    cid = tx.cid
    v1 = active(conn, cid)
    def boom(cands, verdicts):
        raise RuntimeError("verifier endpoint is down")
    tx.chat.edge_hook = boom
    r = client.post(f"/courses/{cid}/rebuild-taxonomy").json()
    run_pipeline(tx)                                              # 5 attempts, then the job is dead
    job = conn.execute("SELECT * FROM jobs WHERE id = %s", (r["id"],)).fetchone()
    assert job["status"] == "dead" and "verifier endpoint is down" in job["last_error"]
    course = conn.execute("SELECT * FROM courses WHERE id = %s", (cid,)).fetchone()
    assert course["state"] == "ready" and course["active_taxonomy_version_id"] == v1["id"]
    failed = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s AND version = 2", (cid,)).fetchone()
    assert failed["status"] == "failed" and not rows(conn, "SELECT 1 FROM concepts WHERE taxonomy_version_id = %s", failed["id"])
    assert conn.execute("SELECT reason FROM course_events WHERE course_id = %s ORDER BY id DESC LIMIT 1", (cid,)).fetchone()["reason"] == f"update_failed:{job['id']}"
    assert client.post("/chat", json={"course_id": cid, "message": "What is gradient descent?"}).status_code == 200
    assert client.get(f"/courses/{cid}/taxonomy").json()["version"] == 1
    assert client.post(f"/jobs/{job['id']}/retry").status_code == 409        # a failed version is not resumed
    tx.chat.edge_hook = None                                               # the endpoint is back: a new rebuild works
    assert client.post(f"/courses/{cid}/rebuild-taxonomy").status_code == 200
    run_pipeline(tx)
    assert active(conn, cid)["version"] == 3


def test_activation_is_atomic(tx, client, conn, monkeypatch):
    from app import taxonomy_migration as tm
    cid = tx.cid
    v1 = active(conn, cid)
    student = conn.execute("INSERT INTO students (name) VALUES ('s') RETURNING id").fetchone()["id"]
    gd = conn.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND name = 'gradient descent'", (v1["id"],)).fetchone()["id"]
    conn.execute("INSERT INTO student_concepts (student_id, concept_id, theta, theta_var, half_life_days) VALUES (%s, %s, 0.5, 0.5, 2)", (student, gd))
    conn.commit()

    def fail(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(tm, "_carry_misconceptions", fail)            # the last step before the pointer switch
    client.post(f"/courses/{cid}/rebuild-taxonomy")
    run_pipeline(tx)
    # nothing of the activation survived: no migration rows, no carried state, pointer and old version intact
    v2 = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s AND version = 2", (cid,)).fetchone()
    assert v2["status"] == "failed"                                           # the job exhausted its attempts
    assert not rows(conn, "SELECT 1 FROM concept_migrations") and not rows(conn, "SELECT 1 FROM learner_events")
    assert conn.execute("SELECT count(*) AS n FROM student_concepts").fetchone()["n"] == 1
    course = conn.execute("SELECT * FROM courses WHERE id = %s", (cid,)).fetchone()
    assert course["active_taxonomy_version_id"] == v1["id"] and course["state"] == "ready"
    assert client.post("/chat", json={"course_id": cid, "message": "What is gradient descent?"}).status_code == 200


def test_activation_retry_after_a_transient_failure_succeeds_once(tx, client, conn, monkeypatch):
    from app import taxonomy_migration as tm
    cid = tx.cid
    real, calls = tm._carry_misconceptions, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return real(*a, **k)
    monkeypatch.setattr(tm, "_carry_misconceptions", flaky)
    client.post(f"/courses/{cid}/rebuild-taxonomy")
    run_pipeline(tx)
    assert active(conn, cid)["version"] == 2 and len(calls) == 2
    n = conn.execute("SELECT count(*) AS n FROM concept_migrations").fetchone()["n"]
    assert n == 5 and conn.execute("SELECT count(*) AS n FROM jobs WHERE kind = 'activate_taxonomy' AND status = 'succeeded'").fetchone()["n"] == 2


def test_first_build_failure_fails_the_course_and_retry_resumes(stack, seed, client, conn):
    def boom(text, modality, concepts):
        raise RuntimeError("endpoint down")
    stack.chat.terms, stack.chat.prereq_truth, stack.chat.extract_hook = TERMS, TRUTH, boom
    cid, _, _ = seed(TEXTS)
    run_pipeline(stack)
    assert client.get(f"/courses/{cid}").json()["state"] == "failed"
    job = conn.execute("SELECT * FROM jobs WHERE course_id = %s AND kind = 'build_taxonomy'", (cid,)).fetchone()
    assert job["status"] == "dead"
    version = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s", (cid,)).fetchone()
    assert version["status"] == "building"                                   # kept: the retry resumes this version
    # A taxonomy failure does not make successfully indexed source evidence unusable.
    assert client.post("/chat", json={"course_id": cid, "message": "What is gradient descent?"}).status_code == 200
    stack.chat.extract_hook = None
    assert client.post(f"/jobs/{job['id']}/retry").status_code == 200
    assert client.get(f"/courses/{cid}").json()["state"] == "building_taxonomy"
    run_pipeline(stack)
    assert client.get(f"/courses/{cid}").json()["state"] == "ready" and active(conn, cid)["id"] == version["id"]


def test_late_source_is_picked_up_by_the_next_version(stack, seed, conn):
    """A source that becomes ready while version 1 is being built is tagged by version 2, started when the course is ready."""
    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    cid, sid, _ = seed(TEXTS)                                   # course is building_taxonomy, build queued
    late = []

    def source_arrives_mid_build(text, modality, concepts):
        if not late:
            late.append(seed([pad("Regularization adds a penalty on large weights to the loss.")], course_id=cid)[1])
        return concepts
    stack.chat.extract_hook = source_arrives_mid_build
    run_pipeline(stack)
    v = active(conn, cid)
    assert v["version"] == 2 and conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
    assert v["config"]["source_ids"] == sorted([sid, late[0]])
    v1 = conn.execute("SELECT * FROM taxonomy_versions WHERE course_id = %s AND version = 1", (cid,)).fetchone()
    assert v1["config"]["source_ids"] == [sid] and v1["status"] == "activated"
    events = [e["reason"] for e in rows(conn, "SELECT reason FROM course_events WHERE course_id = %s ORDER BY id", cid)]
    assert any(r.startswith("new_sources:") for r in events)


def test_rebuild_route_rules(stack, client, conn):
    from conftest import serve
    cid = client.post("/courses", json={"name": "c"}).json()["id"]
    assert client.post(f"/courses/{cid}/rebuild-taxonomy").status_code == 409        # created
    assert client.post("/courses/999/rebuild-taxonomy").status_code == 404
    # a ready course without calibrated thresholds fails fast when provisional ones are not allowed
    with stack.pool.connection() as c:
        c.execute("INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (%s, 'created', 'ingesting', 't')", (cid,))
        c.execute("INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (%s, 'ingesting', 'building_taxonomy', 't')", (cid,))
    serve(stack.pool, cid)
    client.app.state.settings = stack.settings.model_copy(update={"allow_provisional_thresholds": False})
    r = client.post(f"/courses/{cid}/rebuild-taxonomy")
    client.app.state.settings = stack.settings
    assert r.status_code == 503 and "calibrated" in r.json()["detail"]
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"      # nothing started
    assert client.post(f"/courses/{cid}/rebuild-taxonomy").status_code == 200
