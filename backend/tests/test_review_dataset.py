import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from review_dataset import review


def test_review_saves_only_explicitly_confirmed_cases_and_keeps_original_backup(tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [{"id": f"q{i}", "question": "What is MSE?", "reference_answer": "Old draft reference",
             "human_reviewed": False, "reviewed_by": "", "gold": []} for i in range(3)]
    original = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(original)
    replies = iter(["SKIP", "REVIEWED", "Corrected reference", "QUIT"])
    assert review(path, "Reviewer", ask=lambda _: next(replies)) == ["q0", "q2"]
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert saved[1]["human_reviewed"] is True and saved[1]["reviewed_by"] == "Reviewer"
    assert saved[1]["reference_answer"] == "Corrected reference"
    assert not saved[0]["human_reviewed"] and not saved[2]["human_reviewed"]
    assert next(tmp_path.glob("*.before-review-*")).read_text() == original


def test_case_selection_and_missing_reviewer_cannot_mark_anything(tmp_path):
    path = tmp_path / "cases.jsonl"
    original = json.dumps({"id": "pilot-1", "question": "What is MSE?", "reference_answer": "Draft"})
    path.write_text(original)
    with pytest.raises(ValueError, match="reviewer"):
        review(path, " ")
    with pytest.raises(ValueError, match="no case"):
        review(path, "Reviewer", "absent")
    assert path.read_text() == original
