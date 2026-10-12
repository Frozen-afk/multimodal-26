import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from review_dataset import GUIDE, review

UNITS = [{"id": 1, "filename": "textbook.pdf", "modality": "text", "page": 2, "t_start": None},
         {"id": 2, "filename": "lecture.mp4", "modality": "transcript", "page": None, "t_start": 12.0},
         {"id": 3, "filename": "textbook.pdf", "modality": "figure", "page": 2, "t_start": None}]


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path.read_text()


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def replies(*values):
    left = iter(values)
    return lambda _: next(left)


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


def case(**change):
    return {"id": "q0", "type": "direct", "question": "What is MSE?", "reference_answer": "Old draft reference",
            "unit_ids": [1], "gold": [{"source": "textbook.pdf", "page": 2}], "human_reviewed": False, "reviewed_by": "", **change}


def test_edit_changes_question_reference_and_units_and_derives_locations_from_the_catalog(tmp_path, capsys):
    path = tmp_path / "cases.jsonl"
    original = write(path, [case()])
    pending = review(path, "Reviewer", units=UNITS, ask=replies(
        "EDIT", "What is mean squared error?", "The mean of the squared residuals.", "2, 3, 2", "REVIEWED", ""))
    saved = load(path)[0]
    assert pending == [] and saved["human_reviewed"] is True and saved["reviewed_by"] == "Reviewer"
    assert saved["question"] == "What is mean squared error?" and saved["reference_answer"] == "The mean of the squared residuals."
    assert saved["unit_ids"] == [2, 3]
    assert saved["gold"] == [{"source": "lecture.mp4", "t": 12.0}, {"source": "textbook.pdf", "page": 2}]
    backups = list(tmp_path.glob("*.before-review-*"))
    assert len(backups) == 1 and backups[0].read_text() == original   # one backup, made before the first edit
    assert GUIDE in capsys.readouterr().out and "needs no rewriting" in GUIDE
    assert all(word in GUIDE for word in ("correct", "answerable", "evidence", "locations"))


def test_an_edited_but_unconfirmed_case_stays_unreviewed(tmp_path):
    path = tmp_path / "cases.jsonl"
    original = write(path, [case(), case(id="q1", question="What is variance?")])
    assert review(path, "Reviewer", units=UNITS, ask=replies("EDIT", "", "A corrected reference.", "", "SKIP", "QUIT")) == ["q0", "q1"]
    saved = load(path)
    assert saved[0]["reference_answer"] == "A corrected reference." and saved[0]["question"] == "What is MSE?"
    assert saved[0]["unit_ids"] == [1] and not saved[0]["human_reviewed"] and not saved[0]["reviewed_by"]
    assert next(tmp_path.glob("*.before-review-*")).read_text() == original
    assert review(path, "Reviewer", units=UNITS, ask=replies("EDIT", "", "", "", "QUIT")) == ["q0", "q1"]
    assert len(list(tmp_path.glob("*.before-review-*"))) == 1          # an edit that changes nothing writes nothing


def test_unit_ids_must_be_indexed_units_and_need_the_catalog(tmp_path):
    path = tmp_path / "cases.jsonl"
    original = write(path, [case()])
    for units, reply in ((UNITS, "99"), (UNITS, "2; DROP"), (UNITS, "U2"), (None, "2")):
        assert review(path, "Reviewer", units=units, ask=replies("EDIT", "", "", reply, "SKIP")) == ["q0"]
        assert path.read_text() == original
    write(path, [case(unit_ids=[99])])
    assert review(path, "Reviewer", units=UNITS, ask=replies("REVIEWED")) == ["q0"]         # unknown unit
    write(path, [case(gold=[{"source": "textbook.pdf", "page": 7}])])
    assert review(path, "Reviewer", units=UNITS, ask=replies("REVIEWED")) == ["q0"]         # location not of its unit
    assert not load(path)[0]["human_reviewed"]


def test_off_material_cases_have_no_units_or_locations(tmp_path):
    path = tmp_path / "cases.jsonl"
    write(path, [case(type="off_material")])
    assert review(path, "Reviewer", ask=replies("REVIEWED")) == ["q0"]                      # refused while it has locations
    assert load(path)[0]["unit_ids"] == [1] and not load(path)[0]["human_reviewed"]
    assert review(path, "Reviewer", ask=replies("EDIT", "", "", "REVIEWED", "")) == []     # no unit prompt for off-material
    saved = load(path)[0]
    assert saved["unit_ids"] == [] and saved["gold"] == [] and saved["human_reviewed"] is True
