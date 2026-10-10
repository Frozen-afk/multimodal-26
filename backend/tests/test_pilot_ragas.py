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
