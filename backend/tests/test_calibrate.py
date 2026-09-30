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
