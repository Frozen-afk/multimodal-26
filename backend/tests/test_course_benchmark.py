import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from course_benchmark import DISTRIBUTION, complete_review, freeze, frozen, location, validate_cases
from ragas_adapter import aggregate


def dataset():
    units = [{"id": 1, "filename": "textbook.pdf", "modality": "figure", "page": 2, "t_start": None},
             {"id": 2, "filename": "lecture.mp4", "modality": "transcript", "page": None, "t_start": 12}]
    rows = []
    for kind, count in DISTRIBUTION.items():
        for _ in range(count):
            ids = [] if kind == "off_material" else [1, 2] if kind == "multi_source" else [1]
            rows.append({"id": f"q{len(rows)}", "type": kind, "question": f"A distinct question number {len(rows)}?",
                         "reference_answer": "A reviewed reference answer.", "unit_ids": ids,
                         "gold": [location(units[uid-1]) for uid in ids], "human_reviewed": True, "reviewed_by": "reviewer"})
    return rows, units


def test_freeze_requires_review_and_valid_locations_and_refuses_modified_labels(tmp_path):
    rows, units = dataset()
    sources = [{"filename": "textbook.pdf", "kind": "pdf", "sha256": "p"},
               {"filename": "slides.pptx", "kind": "pptx", "sha256": "s"},
               {"filename": "lecture.mp4", "kind": "video", "sha256": "v"}]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    freeze(path, 1, sources, units)
    assert frozen(path, 1, sources, units)["human_reviewed"]
    with pytest.raises(ValueError, match="already frozen"):
        freeze(path, 2, sources, units)
    with pytest.raises(ValueError, match="source hashes"):
        frozen(path, 1, [{**s, "sha256": "changed"} for s in sources], units)
    rows[0]["human_reviewed"] = False
    with pytest.raises(ValueError, match="human review"):
        validate_cases(rows, units)
    rows[0]["human_reviewed"] = True
    rows[0]["gold"] = [{"source": "textbook.pdf", "page": 999}]
    with pytest.raises(ValueError, match="locations"):
        validate_cases(rows, units)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        frozen(path, 1, sources, units)


def test_ragas_failed_samples_are_reported_instead_of_becoming_zero_scores():
    result = aggregate([{"faithfulness": 0.8}, {"faithfulness": float("nan")}])
    assert result["faithfulness"] == {"value": 0.8, "valid_samples": 1, "failed_samples": 1}
    assert result["context_recall"]["value"] is None


def test_review_rejects_missing_labels_and_retains_negative_results(tmp_path, monkeypatch):
    import course_benchmark

    reviews = [{"case_id": f"q{i}", "answer_id": i, "supported": i < 10,
                "usefulness_1_to_5": 2, "reviewer": "human"} for i in range(20)]
    payload = {"human_review": reviews, "provenance": {}, "ragas": None, "records": [],
               "citation_and_refusal": {}}
    result = tmp_path / "result.json"
    result.write_text(json.dumps(payload))
    review = tmp_path / "review.jsonl"
    review.write_text("".join(json.dumps(r) + "\n" for r in reviews))
    monkeypatch.setattr(course_benchmark.common, "status", lambda _: {"final": True, "status": "FINAL", "reasons": []})
    outputs = complete_review(result, review, tmp_path / "out")
    saved = json.loads(outputs[0].read_text())
    assert saved["human_review_summary"]["supported_rate"] == 0.5
    assert saved["human_review_summary"]["mean_usefulness"] == 2
    assert not saved["status"]["final"]  # human review cannot replace missing framework metrics
    assert json.loads(result.read_text()) == payload  # original report is preserved
    reviews[0]["supported"] = None
    review.write_text("".join(json.dumps(r) + "\n" for r in reviews))
    with pytest.raises(ValueError, match="human support"):
        complete_review(result, review, tmp_path / "out")
