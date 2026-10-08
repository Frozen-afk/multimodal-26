"""eval/calibrate.py for the slice 2 thresholds: sweeps, refusal rules, storage per model."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import calibrate as cal


def test_distance_threshold_maximises_pair_f1():
    items = [(0.05, True), (0.10, True), (0.20, True), (0.30, False), (0.45, False), (0.60, False), (0.22, False)]
    t, m = cal.best_distance_threshold(items)
    assert 0.20 < t < 0.22 and m["f1"] == pytest.approx(1.0)
    noisy = [(0.1, True), (0.2, False), (0.3, True), (0.5, False)]
    t, m = cal.best_distance_threshold(noisy)
    assert 0.0 <= m["f1"] <= 1.0 and m["f1"] == max(cal._prf(tp, fp, fn)[2] for tp, fp, fn in [(2, 1, 0), (1, 0, 1), (1, 1, 1)])


def test_tag_threshold_takes_max_recall_at_precision():
    items = [(0.95, True), (0.9, True), (0.8, True), (0.75, False), (0.7, True), (0.6, False), (0.5, False)]
    t, m = cal.best_score_threshold(items, 0.9)
    assert 0.75 < t <= 0.8 and m["precision"] == 1.0 and m["recall"] == pytest.approx(0.75)   # 0.7 would cost precision
    t, m = cal.best_score_threshold([(0.9, False), (0.8, True)], 0.9)                          # target unreachable
    assert m["precision_target_met"] is False


def test_files_are_checked(tmp_path):
    held = tmp_path / "heldout" / "x.jsonl"
    held.parent.mkdir()
    held.write_text("{}\n")
    with pytest.raises(cal.CalibrationError, match="heldout"):
        cal.check_file(held)
    ok = tmp_path / "calibration" / "s.jsonl"
    ok.parent.mkdir()
    ok.write_text("{}\n")
    assert len(cal.check_file(ok)) == 64
    frozen = cal.HERE / "gold" / "corpus" / "intro_ml.pdf"
    assert cal.check_file(frozen)                                                  # unchanged frozen file is fine
    assert cal.main(["cluster_distance", str(held)]) == 2                          # the CLI refuses too


def test_calibrate_and_store_per_model(stack, conn):
    emb = stack.embedder.embed
    rows = [{"kind": "pair", "a": "gradient descent: steps against the gradient", "b": "GD: steps against the gradient", "same": True},
            {"kind": "pair", "a": "learning rate: step size of updates", "b": "rate of learning: step size of updates", "same": True},
            {"kind": "pair", "a": "overfitting: fits noise in training data", "b": "entropy: impurity of labels", "same": False},
            {"kind": "pair", "a": "sigmoid: maps reals to zero one", "b": "decision tree: sequence of questions", "same": False},
            {"kind": "match", "candidate": "GD: steps against the gradient", "canonical": "gradient descent: steps against the gradient", "match": True},
            {"kind": "match", "candidate": "entropy: impurity of labels", "canonical": "gradient descent: steps against the gradient", "match": False}]
    r = cal.calibrate_cluster_distance(rows, emb)
    assert r["n"] == 4 and r["metrics"]["f1"] == pytest.approx(1.0) and r["distribution"]["same"]["n"] == 2
    assert 0 < r["value"] < 1 and {"q5", "q50", "q95"} <= set(r["distribution"]["same"])
    t = cal.calibrate_tag_min_cosine(rows, emb)
    assert t["n"] == 2 and t["metrics"]["precision"] == 1.0

    sha = "a" * 64
    embed_id = stack.models.model_id("embed")
    first = cal.store(conn, "cluster_distance", embed_id, r, sha)
    second = cal.store(conn, "cluster_distance", embed_id, {**r, "value": 0.3}, sha)
    conn.commit()
    rows_ = conn.execute("SELECT id, active, method, value FROM thresholds WHERE name = 'cluster_distance' ORDER BY id").fetchall()
    assert [(x["id"], x["active"]) for x in rows_] == [(first, False), (second, True)] and rows_[1]["method"] == "calibrated"
    # the build now uses the calibrated row for this model, not the provisional default
    from app import retrieval
    assert retrieval.get_threshold(conn, stack.settings, "cluster_distance", embed_id)["id"] == second
    # another model (the verifier) has no row for it: a threshold is never reused across models
    with pytest.raises(retrieval.ThresholdMissing):
        retrieval.get_threshold(conn, stack.settings.model_copy(update={"allow_provisional_thresholds": False}),
                                "cluster_distance", stack.models.model_id("verify"))


def test_edge_calibration_uses_verifier_direction_and_confidence():
    rows = [{"a": {"name": f"a{i}", "definition": "d"}, "b": {"name": f"b{i}", "definition": "d"}, "evidence": ["e"], "label": lab}
            for i, lab in enumerate(["a_prereq_of_b", "a_prereq_of_b", "b_prereq_of_a", "none", "none", "a_prereq_of_b"])]
    answers = iter([("a_prereq_of_b", 0.95), ("a_prereq_of_b", 0.85), ("b_prereq_of_a", 0.9), ("a_prereq_of_b", 0.6),
                    ("none", 0.1), ("b_prereq_of_a", 0.8)])      # last: wrong direction
    r = cal.calibrate_edge_confidence(rows, lambda text: next(answers))
    assert 0.6 < r["value"] <= 0.85 and r["metrics"]["precision"] == 1.0 and r["n"] == 6
    assert r["distribution"]["correct"]["n"] == 3 and r["distribution"]["other"]["n"] == 3
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_edge_confidence(rows[3:5], lambda text: ("none", 0.0))
    json.dumps(r)


def test_crosslink_calibration_and_the_link_job_uses_the_calibrated_row(stack, conn):
    rows = [{"keyframe": "plot of loss against training steps falling steadily", "page": "plot of loss against training steps falling", "linked": True},
            {"keyframe": "network diagram with hidden layers and arrows", "page": "network diagram hidden layers arrows between layers", "linked": True},
            {"keyframe": "plot of loss against training steps falling steadily", "page": "definition of entropy as impurity of labels", "linked": False},
            {"keyframe": "network diagram with hidden layers and arrows", "page": "a table of course dates and deadlines", "linked": False}]
    r = cal.calibrate_crosslink_cosine(rows, stack.embedder.embed)
    assert r["n"] == 4 and r["metrics"]["f1"] == pytest.approx(1.0) and r["objective"] == "max_f1"
    assert r["distribution"]["linked"]["n"] == 2 and r["distribution"]["unlinked"]["n"] == 2
    assert max(x for x in [r["distribution"]["unlinked"]["q95"]]) < r["value"] <= r["distribution"]["linked"]["q5"]
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_crosslink_cosine([{**rows[0]}, {**rows[1]}], stack.embedder.embed)        # no negatives
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_crosslink_cosine([], stack.embedder.embed)
    from app import retrieval
    embed_id = stack.models.model_id("embed")
    tid = cal.store(conn, "crosslink_cosine", embed_id, r, "b" * 64)
    conn.commit()
    assert retrieval.get_threshold(conn, stack.settings, "crosslink_cosine", embed_id)["id"] == tid   # beats the provisional 0.80
    assert cal.main(["crosslink_cosine", str(cal.HERE / "gold" / "heldout" / "rag.jsonl")]) == 2      # heldout is refused


def test_dedup_threshold_separates_paraphrases_from_distinct_questions(stack):
    rows = [{"a": "What is entropy?", "b": "Define entropy.", "same": True},
            {"a": "Which statement about entropy is correct?", "b": "Which statement about entropy is true?", "same": True},
            {"a": "What is entropy?", "b": "A set has labels 1 1 0 0. What is its entropy in bits?", "same": False},
            {"a": "What is a decision tree?", "b": "Name the quantity on the horizontal axis of the tree figure.", "same": False}]
    r = cal.calibrate_dedup_stem_cosine(rows, stack.embedder.embed)
    assert r["objective"] == "max_f1" and r["metrics"]["f1"] == pytest.approx(1.0) and 0 < r["value"] < 1
    assert r["distribution"]["paraphrase"]["n"] == 2 and r["distribution"]["distinct"]["n"] == 2
    with pytest.raises(cal.CalibrationError, match="both"):
        cal.calibrate_dedup_stem_cosine(rows[:2], stack.embedder.embed)


def test_refusal_threshold_maximises_refusal_f1_on_top_rerank_scores():
    # refuse when score < t; off_material questions have low scores
    items = [(0.9, False), (0.8, False), (0.7, False), (0.3, True), (0.2, True), (0.6, True), (0.1, True)]
    t, m = cal.best_refusal_threshold(items)
    assert 0.6 < t <= 0.7 and m["f1"] == pytest.approx(1.0)
    noisy = [(0.9, False), (0.5, True), (0.6, False), (0.4, True), (0.45, False)]
    t, m = cal.best_refusal_threshold(noisy)
    assert m["f1"] == pytest.approx(max(cal._prf(tp, fp, fn)[2] for tp, fp, fn in [(2, 1, 0), (2, 2, 0), (1, 1, 1), (1, 0, 1)]))


def test_sufficiency_calibration_scores_questions_and_handles_nothing_retrieved():
    rows = [{"question": f"q{i}", "type": t} for i, t in enumerate(["direct", "direct", "ambiguous", "off_material", "off_material"])]
    scores = {"q0": 0.9, "q1": 0.7, "q2": 0.5, "q3": 0.1, "q4": None}             # None: nothing was retrieved at all
    r = cal.calibrate_sufficiency(rows, scores.__getitem__)
    assert r["objective"] == "max_refusal_f1" and r["metrics"]["f1"] == pytest.approx(1.0) and 0.1 < r["value"] <= 0.5
    assert r["distribution"]["off_material"]["n"] == 2 and r["distribution"]["answerable"]["n"] == 3     # ambiguous counts with the rest
    with pytest.raises(cal.CalibrationError, match="both"):
        cal.calibrate_sufficiency(rows[:3], scores.__getitem__)
    with pytest.raises(cal.CalibrationError, match="nothing was retrieved"):
        cal.calibrate_sufficiency(rows, lambda q: None)


def test_sufficiency_is_scored_by_production_retrieval_and_leaves_no_rows(stack, ingest, conn):
    cid, _ = ingest(stack.pdf)
    score = cal.sufficiency_scorer(stack.pool, stack.models, stack.settings, cid)
    covered, off = score("What is gradient descent?"), score("Who won the 1966 FIFA World Cup?")
    assert covered is not None and (off is None or covered > off)
    assert conn.execute("SELECT count(*) AS n FROM retrievals").fetchone()["n"] == 0          # rolled back
    sufficiency = cal.run_calibration("sufficiency", cal.HERE / "gold" / "calibration" / "rag.jsonl", stack.pool, stack.models,
                                      stack.settings, cid)
    row = conn.execute("SELECT * FROM thresholds WHERE id = %s", (sufficiency["id"],)).fetchone()
    assert row["name"] == "sufficiency" and row["method"] == "calibrated" and row["model_id"] == stack.models.model_id("rerank")
    assert row["n_samples"] == 51 and row["calibration_sha"] and row["distribution"]["off_material"]["n"] == 12


def test_run_calibration_refuses_unlisted_and_heldout_files(tmp_path):
    with pytest.raises(cal.CalibrationError, match="heldout"):
        cal.check_file(cal.HERE / "gold" / "heldout" / "synonyms.jsonl")
    stray = cal.HERE / "gold" / "calibration" / "stray_test_file.jsonl"
    stray.write_text("{}\n")
    try:
        with pytest.raises(cal.CalibrationError, match="not listed in MANIFEST"):
            cal.check_file(stray)
    finally:
        stray.unlink()
    assert cal.check_file(cal.HERE / "gold" / "calibration" / "rag.jsonl")              # listed and unmodified: fine
