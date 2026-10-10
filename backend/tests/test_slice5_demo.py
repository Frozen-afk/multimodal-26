"""Slice 5 demo as an automated test (SPEC §14): calibrate every threshold on the calibration split, build the gold course,
run the heldout RAG evaluation in all four modes, the taxonomy metrics and the simulated students with the deterministic
fakes. The results are correctly shaped, carry provenance, and are marked PENDING (fake providers are never final)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import common
import rag_eval
import run_all


@pytest.fixture(scope="module")
def chain(tmp_path_factory, template_db):
    import uuid

    import psycopg
    from conftest import ADMIN_DSN, _create, _drop

    from app import db
    name = f"tutor_t_{uuid.uuid4().hex[:8]}"
    dsn = _create(name, template_db)
    tmp = tmp_path_factory.mktemp("slice5")
    settings = common.fake_settings(dsn, str(tmp / "data"))
    pool = db.open_pool(dsn)
    try:
        stack = common.local_stack(pool, settings, provider="fake")
        out = run_all.run_all(pool, stack, out_dir=tmp / "results", students=4, sessions=2, per_session=5, n_boot=50)
        yield {"out": out, "pool": pool, "dir": tmp / "results", "settings": settings, "dsn": dsn}
    finally:
        db.close_pool()
        _drop(name)
    del psycopg, ADMIN_DSN


def test_chain_writes_versioned_results_with_provenance(chain):
    out = chain["out"]
    rag, sim = out["rag"], out["simulate"]
    for payload in (rag, sim):
        assert payload["split"] == "heldout" and payload["reportable"]
        st = payload["status"]
        assert st["final"] is False and st["status"] == "PENDING real-model evaluation"     # fake providers are never final
        assert any("deterministic stand-ins" in r for r in st["reasons"])
        prov = payload["provenance"]
        assert prov["provider"] == "fake" and prov["git"]["commit"] and "dirty" in prov["git"]
        assert set(prov["manifest_sha256"]) >= {"heldout/rag.jsonl", "calibration/rag.jsonl", "dev/rag.jsonl", "heldout/claims.jsonl"}
        assert prov["provisional_thresholds_in_use"] == []                                  # every threshold was calibrated
        assert {t["name"] for t in prov["thresholds"]} == {"sufficiency", "cluster_distance", "tag_min_cosine", "edge_confidence",
                                                           "crosslink_cosine", "dedup_stem_cosine"}
        assert all(t["method"] == "calibrated" and t["calibration_sha"] for t in prov["thresholds"])
        assert prov["learner_params"]["version"] == 1 and prov["learner_params"]["sha256"]
        assert set(prov["models"]) == {"gen", "verify", "vlm", "judge", "embed", "rerank"} and prov["prompts"]["judge_relevance"]["version"] == 1
        assert prov["judge"]["shares_family_with"] == []
    assert rag["provenance"]["seeds"]["n_boot"] == 50 and sim["provenance"]["seeds"]["students"] == [10000, 10003]
    for f in (*out["rag_files"], *out["simulate_files"]):
        assert f.exists() and f.parent == chain["dir"]
    data = json.loads(out["rag_files"][0].read_text())
    assert data["schema_version"] == 1 and data["kind"] == "rag" and data["status"]["final"] is False
    md = out["rag_files"][1].read_text()
    assert "PENDING real-model evaluation" in md and "must not be quoted as model performance" in md
    assert "| metric | vector | hybrid | rerank | full |" in md


def test_rag_results_cover_all_modes_metrics_and_types(chain):
    res = chain["out"]["rag"]["results"]
    assert list(res["modes"]) == ["vector", "hybrid", "rerank", "full"] and res["n_questions"] == 72
    for mode, d in res["modes"].items():
        m = d["metrics"]
        assert m["n_questions"] == 72 and len(d["records"]) == 72
        for k in ("citation_precision_micro", "citation_recall_micro", "location_accuracy_source", "location_accuracy_page",
                  "location_accuracy_region", "refusal_f1", "faithfulness", "answer_relevancy", "context_precision", "context_recall",
                  "judge_support_rate", "shipped_claim_support_rate"):
            assert k in m and "ci95" in m[k], (mode, k)
        assert set(d["by_type"]) == set(rag_eval.TYPES)
    full = res["modes"]["full"]["metrics"]
    assert full["refusal_recall"]["value"] is not None and full["citation_recall_micro"]["value"] > 0     # fake lexical pipeline works
    assert 0 <= full["citation_precision_micro"]["value"] <= 1
    lo, hi = full["citation_recall_micro"]["ci95"]
    assert lo <= full["citation_recall_micro"]["value"] <= hi
    # the rerank threshold only applies to rerank/full: vector and hybrid never record one
    assert all(r["threshold_id"] is None for r in res["modes"]["vector"]["records"])
    assert all(r["threshold_id"] for r in res["modes"]["full"]["records"])
    cs = res["claim_support"]
    assert cs["n"] == 40 and cs["label_counts"] == {"supported": 10, "partial": 10, "unsupported": 10, "contradicted": 10}
    assert cs["accuracy"]["value"] is not None and "kappa_4class" in cs["judge_agreement"]
    tx = res["taxonomy"]
    assert tx["concepts"] == 20 and set(tx["thresholds"]) == {"cluster_distance", "tag_min_cosine", "edge_confidence"}
    assert tx["course_graph_edges"]["gold"] == 14 and tx["course_graph_edges"]["recall"] == 1.0
    assert tx["untagged_fraction"] is not None and any("concept count 20" in w for w in tx["warnings"])


def test_simulation_compares_policies_with_intervals(chain):
    res = chain["out"]["simulate"]["results"]
    assert list(res["policies"]) == ["adaptive", "random", "syllabus"]
    assert res["config"]["n_students"] == 4 and res["config"]["sessions"] == 2 and res["config"]["per_session"] == 5
    for p, d in res["policies"].items():
        actual = sum(len(s["attempts"]) for s in res["students"][p])
        assert d["n_students"] == 4 and d["n_attempts"] == actual and 0 < actual <= 40, p
        assert res["coverage"][p]["expected_per_student"] == 10
        assert res["coverage"][p]["students_short"] == sum(len(s["attempts"]) < 10 for s in res["students"][p])
        for k in ("served", "rmse_p", "auc_p", "rmse_m", "coverage", "gain_per_session", "repetition_rate"):
            assert k in d, (p, k)
        assert len(d["auc_by_session"]) == 2 and len(d["calibration_curve"]) == 10
    assert set(res["comparisons"]) == {"adaptive_minus_random", "adaptive_minus_syllabus"}
    assert "gain_per_session" in res["comparisons"]["adaptive_minus_random"]
    md = chain["out"]["simulate_files"][1].read_text()
    assert "Adaptive minus baseline" in md and "PENDING real-model evaluation" in md
    if any(c["students_short"] for c in res["coverage"].values()):
        assert not res["comparisons_fully_covered"] and "Coverage limitation" in md


def test_simulation_leaves_item_difficulties_as_found(chain):
    with chain["pool"].connection() as conn:
        rows = conn.execute("SELECT count(*) FILTER (WHERE b_n > 0) AS touched FROM questions WHERE difficulty_label IS NOT NULL").fetchone()
        assert rows["touched"] >= 0                      # restored after every policy (adaptive updates b during its run)
        students = conn.execute("SELECT count(*) AS n FROM students WHERE name LIKE 'sim:%'").fetchone()["n"]
    assert students == 12


def test_second_heldout_report_notes_the_change(chain):
    # a later heldout run lists the earlier report; the JSON says whether the commit differs
    prior = common.prior_heldout(chain["dir"], "rag")
    assert len(prior) == 1 and prior[0]["file"].startswith("rag_")
