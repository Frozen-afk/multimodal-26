"""eval/rag_eval.py: the citation matcher (page, IoU, +-15 s window), precision/recall arithmetic, claim metrics, refusal to
tune on heldout."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import common
import rag_eval as ev

G_PAGE = {"source": "a.pdf", "page": 3, "bbox": [72, 100, 523, 190]}
G_VIDEO = {"source": "v.mp4", "t": 754.0}


def cit(**kw):
    return {"filename": "a.pdf", "page": 3, "bbox": [72, 100, 523, 190], "t_start": None, "t_end": None, **kw}


def test_location_match_levels():
    assert ev.loc_match(cit(), G_PAGE, "source") and ev.loc_match(cit(), G_PAGE, "page") and ev.loc_match(cit(), G_PAGE, "region")
    assert not ev.loc_match(cit(filename="b.pdf"), G_PAGE, "source")                      # other file: nothing matches
    assert ev.loc_match(cit(page=4), G_PAGE, "source") and not ev.loc_match(cit(page=4), G_PAGE, "page")
    assert ev.loc_match(cit(), {"source": "a.pdf", "page": 3}, "region") is None          # no gold bbox: region undefined


def test_region_needs_iou_of_at_least_0_3():
    g = [0, 0, 100, 100]
    assert ev.iou(g, g) == 1.0 and ev.iou(g, [100, 0, 200, 100]) == 0.0
    assert ev.iou(g, [0, 0, 100, 50]) == pytest.approx(0.5)
    wide = cit(bbox=[0, 0, 100, 300])                                                      # IoU 1/3: counts
    assert ev.loc_match(wide, {**G_PAGE, "bbox": g}, "region") is True
    wider = cit(bbox=[0, 0, 100, 400])                                                     # IoU 1/4: does not
    assert ev.loc_match(wider, {**G_PAGE, "bbox": g}, "region") is False
    assert ev.loc_match(wider, {**G_PAGE, "bbox": g}, "page") is True                      # still the right page


def test_video_window_is_plus_minus_15_seconds():
    v = {"filename": "v.mp4", "page": None, "bbox": None}
    assert ev.loc_match({**v, "t_start": 700.0, "t_end": 740.0}, G_VIDEO, "page")          # ends 14 s before the gold time
    assert ev.loc_match({**v, "t_start": 700.0, "t_end": 739.0}, G_VIDEO, "page")          # exactly at t - 15
    assert not ev.loc_match({**v, "t_start": 700.0, "t_end": 738.9}, G_VIDEO, "page")
    assert ev.loc_match({**v, "t_start": 769.0, "t_end": 800.0}, G_VIDEO, "page")          # starts exactly at t + 15
    assert not ev.loc_match({**v, "t_start": 769.1, "t_end": 800.0}, G_VIDEO, "page")
    assert not ev.loc_match({"filename": "v.mp4", "t_start": None, "t_end": None}, G_VIDEO, "page")
    assert ev.loc_match({**v, "t_start": 0, "t_end": 1}, G_VIDEO, "source")                # the source level ignores time


def rec(citations, gold, *, type_="direct", refused=False):
    return {"type": type_, "refused": refused, "score": ev.score_answer(citations, gold)}


def test_precision_recall_arithmetic_micro_and_macro():
    g2 = [{"source": "a.pdf", "page": 3}, {"source": "a.pdf", "page": 4}]
    r1 = rec([cit(page=3), cit(page=9), cit(page=4)], g2)              # 2 of 3 citations hit, 2 of 2 gold matched
    r2 = rec([cit(page=3)], [{"source": "a.pdf", "page": 7}])          # 0 of 1 hit, 0 of 1 gold matched
    r3 = rec([], [{"source": "a.pdf", "page": 3}], refused=True)       # refused: counts as a miss, no citations
    micro = ev.citation_micro([r1, r2, r3])
    assert micro["precision"] == pytest.approx(2 / 4) and micro["recall"] == pytest.approx(2 / 4)
    macro = ev.citation_macro([r1, r2, r3])
    assert macro["precision"] == pytest.approx((2 / 3 + 0 + 0) / 3) and macro["recall"] == pytest.approx((1 + 0 + 0) / 3)
    assert ev.top1_accuracy([r1, r2, r3], "page") == pytest.approx(1 / 3)                   # only r1's first citation hits
    assert ev.top1_accuracy([r1, r2, r3], "source") == pytest.approx(2 / 3)                 # r2 cites the right file
    assert ev.top1_accuracy([r1], "region") is None                                          # no gold bbox anywhere


def test_off_material_answers_are_left_out_of_citation_metrics_but_not_refusal():
    off = rec([], [], type_="off_material", refused=True)
    assert off["score"]["gold_hit"]["page"] == []
    assert ev.citation_micro([off]) == {"precision": None, "recall": None}
    recs = [off, rec([cit()], [], type_="off_material"), rec([cit()], [G_PAGE]), rec([], [G_PAGE], refused=True)]
    p = ev.refusal_prf(recs)
    assert p["precision"] == pytest.approx(1 / 2) and p["recall"] == pytest.approx(1 / 2) and p["f1"] == pytest.approx(1 / 2)


def test_bootstrap_interval_is_deterministic_and_contains_the_estimate():
    items = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    mean = lambda xs: sum(xs) / len(xs)   # noqa: E731
    a, b = common.with_ci(items, mean, 200, seed=1), common.with_ci(items, mean, 200, seed=1)
    assert a == b and a["ci95"][0] <= a["value"] <= a["ci95"][1] and a["n"] == 8
    assert common.with_ci([], mean)["value"] is None


def test_cohen_kappa():
    assert common.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert common.cohen_kappa(list("aabb"), list("bbaa")) == -1.0
    assert common.cohen_kappa(list("abab"), list("aaaa")) == pytest.approx(0.0)
    assert common.cohen_kappa([], []) is None


def test_claim_normalisation_matches_punctuation_and_case():
    assert ev.norm_claim("Entropy  measures Impurity.") == ev.norm_claim("entropy measures impurity")


def test_heldout_cannot_be_tuned_on_or_calibrated(capsys):
    assert ev.main(["--course-id", "1", "--split", "heldout", "--tune"]) == 2
    assert "refused" in capsys.readouterr().err
    assert ev.main(["--course-id", "1", "--split", "calibration"]) == 2
    with pytest.raises(ev.EvalRefused, match="dev or heldout"):
        ev.evaluate(None, None, None, 1, split="calibration")


def test_modified_frozen_split_stops_the_evaluation(monkeypatch, tmp_path):
    import shutil
    dst = tmp_path / "gold"
    shutil.copytree(common.GOLD, dst)
    (dst / "heldout" / "claims.jsonl").write_text("{}\n")
    mod = common.gold_build()
    monkeypatch.setattr(mod, "HERE", dst)
    monkeypatch.setattr(common, "gold_build", lambda: mod)
    with pytest.raises(SystemExit, match="frozen file modified"):
        common.check_gold()
    with pytest.raises(SystemExit, match="frozen file modified"):
        ev.evaluate(None, None, None, 1, split="heldout")


def test_status_is_final_only_for_real_calibrated_heldout():
    prov = {"provider": "real", "provisional_thresholds_in_use": []}
    assert common.status(prov)["final"] is True
    assert common.status({**prov, "provider": "fake"})["final"] is False
    assert "provisional" in common.status({**prov, "provisional_thresholds_in_use": ["sufficiency"]})["reasons"][0]
    assert common.status(prov, heldout=False)["final"] is False
    assert common.banner(common.status({**prov, "provider": "fake"})).startswith("> **PENDING real-model evaluation.**")
