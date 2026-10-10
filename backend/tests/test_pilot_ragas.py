import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import pilot_ragas
import ragas_adapter
from app import llm
from course_benchmark import DraftCases


def test_pilot_drafts_are_unreviewed_and_must_cite_actual_units(monkeypatch, make_settings):
    case = {"question": "What is mean squared error?", "reference_answer": "The mean of squared residuals.", "unit_ids": [4]}
    monkeypatch.setattr(llm, "structured_call", lambda *a, **kw: (DraftCases(cases=[case]), None))
    models = SimpleNamespace(chat_client=None, settings=make_settings())
    units = [{"id": 4, "text": "Mean squared error is the mean of squared residuals.",
              "filename": "lecture.mp4", "page": None, "t_start": 12}]
    rows = pilot_ragas.make_questions(models, units, 1)
    assert rows[0]["human_reviewed"] is False
    assert rows[0]["gold"] == [{"source": "lecture.mp4", "t": 12}]
    case["unit_ids"] = [999]
    with pytest.raises(ValueError, match="unknown evidence"):
        pilot_ragas.make_questions(models, units, 1)


def test_pilot_reports_actual_sample_counts_but_can_never_be_final(stack, seed, tmp_path, monkeypatch):
    cid, _, units = seed(["Gradient descent minimises a loss by moving against its gradient."])
    row = {"id": "pilot-1", "type": "direct", "question": "What is gradient descent?",
           "reference_answer": "It minimises a loss by moving against its gradient.",
           "unit_ids": units, "gold": [], "human_reviewed": False}
    monkeypatch.setattr(pilot_ragas, "make_questions", lambda *a: [row])
    captured = []

    def score(samples, settings):
        captured.extend(samples)
        return {"evaluator": settings.verify.model_dump(), "shares_family_with": ["verify"],
                "metrics": {k: {"value": 0.5, "valid_samples": 1, "failed_samples": 0}
                            for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}}

    monkeypatch.setattr(ragas_adapter, "evaluate_samples", score)
    pilot_ragas.run(stack.pool, stack.models, stack.settings, cid, 1, tmp_path)
    saved = json.loads(next(tmp_path.glob("pilot_ragas_*.json")).read_text())
    assert not saved["status"]["final"] and "unreviewed" in saved["status"]["status"]
    assert saved["sample_count"] == 1
    assert captured[0]["retrieved_contexts"] and captured[0]["reference"] == row["reference_answer"]
    assert Path(saved["question_file"]).is_file()
    assert saved["ragas"]["metrics"]["faithfulness"]["valid_samples"] == 1


def test_review_template_never_fakes_human_review_or_overwrites_work(tmp_path):
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({"course_id": 7, "questions": [{"id": "pilot-1", "question": "What is MSE?"}]}))
    target = tmp_path / "review.jsonl"
    pilot_ragas.prepare_review(pilot, target, 7)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(rows) == 9 and all(not r["human_reviewed"] and not r["reviewed_by"] for r in rows)
    assert all(not r["gold"] and not r["unit_ids"] for r in rows[1:])
    with pytest.raises(FileExistsError):
        pilot_ragas.prepare_review(pilot, target, 7)


def test_reviewed_dataset_scores_off_material_separately_and_rejects_unreviewed_rows(stack, seed, tmp_path, monkeypatch):
    cid, _, ids = seed(["Gradient descent minimises a loss by moving against its gradient."])
    with stack.pool.connection() as conn:
        _, units = pilot_ragas.catalog(conn, cid)
    row = {"id": "covered", "type": "direct", "question": "What is gradient descent?",
           "reference_answer": "It minimises a loss by moving against its gradient.", "unit_ids": ids,
           "gold": [pilot_ragas.location(u) for u in units], "human_reviewed": True, "reviewed_by": "test reviewer"}
    off = {"id": "off", "type": "off_material", "question": "Who wrote Pride and Prejudice?",
           "reference_answer": "Decline: outside this course.", "unit_ids": [], "gold": [],
           "human_reviewed": False, "reviewed_by": ""}
    path = tmp_path / "team.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (row, off)))
    with pytest.raises(ValueError, match="human review"):
        pilot_ragas.run(stack.pool, stack.models, stack.settings, cid, 6, tmp_path, path)
    off.update(human_reviewed=True, reviewed_by="test reviewer")
    path.write_text("\n".join(json.dumps(r) for r in (row, off)))
    samples_seen = []

    def score(samples, settings):
        samples_seen.extend(samples)
        return {"evaluator": settings.verify.model_dump(), "shares_family_with": ["verify"],
                "metrics": {k: {"value": 0.5, "valid_samples": len(samples), "failed_samples": 0}
                            for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}}

    monkeypatch.setattr(ragas_adapter, "evaluate_samples", score)
    pilot_ragas.run(stack.pool, stack.models, stack.settings, cid, 6, tmp_path, path)
    saved = json.loads(next(tmp_path.glob("pilot_ragas_*.json")).read_text())
    assert saved["sample_count"] == 2 and saved["covered_sample_count"] == 1 and len(samples_seen) == 1
    assert saved["ragas"]["off_material_excluded"] == 1
    assert saved["references_human_reviewed"] and not saved["status"]["final"]
    assert "citation_and_refusal" in saved
