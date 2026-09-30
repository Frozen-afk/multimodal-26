"""Slice 3: grading, cited feedback, misconception evidence, atomicity (SPEC §10.3)."""

from datetime import UTC, datetime

import pytest
from conftest import add_question, concept_id, make_attempt, new_student

from app import learner
from app.assessment import grading
from app.models import AttemptIn

NOW = datetime(2026, 4, 1, tzinfo=UTC)


def grade(stack, conn, attempt, **body):
    g = grading.grade_attempt(conn, stack.models, stack.settings, attempt, AttemptIn(**body), now=NOW)
    conn.commit()
    return g


def setup(bankc, conn, concept="gradient descent", qtype="mcq", **kw):
    sid = new_student(conn)
    qid = add_question(conn, bankc, bankc.cid, concept, qtype=qtype, unique=qtype + concept, **kw)
    at = make_attempt(conn, sid, bankc.cid, qid)
    conn.commit()
    return sid, qid, at


def test_mcq_correct_answer_raises_mastery_and_cites_the_evidence(bankc, conn):
    _sid, _qid, at = setup(bankc, conn)
    g = grade(bankc, conn, at, choice=0)
    assert g.score == 1.0 and g.correct_answer == "Right about gradient descent mcqgradient descent" and g.misconception is None
    assert g.feedback.startswith("Because it is so.")
    assert [c.unit_id for c in g.citations] and all(c.origin in ("source", "derived") and c.page for c in g.citations)
    assert g.citations[0].unit_id in bankc.units and g.assessment_done is True and g.next_question is None
    [m] = g.mastery_after
    assert m.concept_id == concept_id(conn, bankc.cid, "gradient descent") and m.mastery > 0.5 and 0 < m.confidence < 1
    row = conn.execute("SELECT * FROM attempts WHERE id = %s", (at,)).fetchone()
    assert row["score"] == 1.0 and row["answered_at"] == NOW and row["response"] == {"choice": 0} and row["misconception_id"] is None
    assert row["feedback"]["citation_unit_ids"] == [c.unit_id for c in g.citations]
    assert conn.execute("SELECT finished_at FROM assessments WHERE id = %s", (row["assessment_id"],)).fetchone()["finished_at"] == NOW


def test_wrong_misconception_distractor_lowers_mastery_and_is_recorded(bankc, conn):
    sid, qid, at = setup(bankc, conn)
    gd = concept_id(conn, bankc.cid, "gradient descent")
    g = grade(bankc, conn, at, choice=2)                       # option 2 = "Wrong 1"
    opts = conn.execute("SELECT options FROM questions WHERE id = %s", (qid,)).fetchone()["options"]
    wrong = conn.execute("SELECT * FROM misconceptions WHERE id = %s", (opts[2]["misconception_id"],)).fetchone()
    assert g.score == 0.0 and g.misconception == wrong["description"] and wrong["description"].startswith("Wrong idea 1")
    assert g.feedback.endswith(f"Common misconception: {wrong['description']}")
    assert g.mastery_after[0].mastery < 0.5
    st = learner.load_states(conn, sid, [gd])[gd]
    assert st.theta < 0 and st.n == 1
    row = conn.execute("SELECT * FROM attempts WHERE id = %s", (at,)).fetchone()
    assert row["misconception_id"] == wrong["id"] and row["score"] == 0.0
    ev = conn.execute("SELECT * FROM learner_events WHERE attempt_id = %s", (at,)).fetchone()
    assert ev["kind"] == "observation" and ev["before"]["theta"] == 0.0 and ev["after"]["theta"] == st.theta
    assert learner.replay_mismatches(conn, sid) == []


def test_item_difficulty_is_recalibrated(bankc, conn):
    _sid, qid, at = setup(bankc, conn, difficulty="hard")
    grade(bankc, conn, at, choice=0)
    q = conn.execute("SELECT b, b_var, b_n FROM questions WHERE id = %s", (qid,)).fetchone()
    assert q["b"] < 1.0 and q["b_var"] < 1.0 and q["b_n"] == 1                # a correct answer makes the item look easier


def test_an_attempt_is_answered_once(bankc, conn):
    _sid, _qid, at = setup(bankc, conn)
    grade(bankc, conn, at, choice=0)
    with pytest.raises(grading.AlreadyAnswered):
        grade(bankc, conn, at, choice=1)
    conn.rollback()
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE attempt_id = %s", (at,)).fetchone()["n"] == 1
    with pytest.raises(grading.AttemptNotFound):
        grade(bankc, conn, 999999, choice=0)


@pytest.mark.parametrize("qtype,body", [("mcq", {}), ("mcq", {"text": "x"}), ("mcq", {"choice": 7}), ("numeric", {"choice": 1}),
                                        ("short", {"text": "   "}), ("short", {"choice": 1})])
def test_bad_response_shape_is_refused_and_nothing_is_written(bankc, conn, qtype, body):
    sid, _qid, at = setup(bankc, conn, qtype=qtype)
    with pytest.raises(grading.BadResponse):
        grade(bankc, conn, at, **body)
    conn.rollback()
    assert conn.execute("SELECT score FROM attempts WHERE id = %s", (at,)).fetchone()["score"] is None
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0


# --- numeric -----------------------------------------------------------------------------------------------------------------------

def test_numeric_grading_uses_the_sandboxed_solver_and_stored_parameters(bankc, conn):
    _sid, qid, at = setup(bankc, conn, qtype="numeric")
    conn.execute("UPDATE attempts SET params = %s, rendered_stem = 'Compute 3 times 4' WHERE id = %s", ('{"a": 3, "b": 4}', at))
    conn.commit()
    g = grade(bankc, conn, at, value=12.05)                                     # within 1%
    assert g.score == 1.0 and g.correct_answer == "12"
    sid2 = new_student(conn, "b")
    at2 = make_attempt(conn, sid2, bankc.cid, qid)
    conn.execute("UPDATE attempts SET params = %s WHERE id = %s", ('{"a": 3, "b": 4}', at2))
    conn.commit()
    g = grade(bankc, conn, at2, value=13.0)
    assert g.score == 0.0 and g.correct_answer == "12" and g.misconception is None


def test_numeric_solver_failure_writes_nothing(bankc, conn):
    sid, qid, at = setup(bankc, conn, qtype="numeric")
    conn.execute("UPDATE questions SET numeric_spec = jsonb_set(numeric_spec, '{solver}', '\"def solve(**p):\\n    while True: pass\"') WHERE id = %s", (qid,))
    conn.execute("UPDATE attempts SET params = %s WHERE id = %s", ('{"a": 3, "b": 4}', at))
    conn.commit()
    with pytest.raises(grading.GradingError):
        grade(bankc, conn, at, value=12)
    conn.rollback()
    assert conn.execute("SELECT score FROM attempts WHERE id = %s", (at,)).fetchone()["score"] is None
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0


# --- short answer -------------------------------------------------------------------------------------------------------------------

def test_short_answer_score_is_hits_over_total_computed_by_code(bankc, conn):
    sid, _qid, at = setup(bankc, conn, qtype="short")
    bankc.chat.marks_hook = lambda points, answer, hits: [True, False]
    g = grade(bankc, conn, at, text="Some answer that states the first idea only")
    assert g.score == 0.5 and g.correct_answer == "states idea one of gradient descent shortgradient descent; states idea two of gradient descent shortgradient descent"
    row = conn.execute("SELECT * FROM attempts WHERE id = %s", (at,)).fetchone()
    assert row["grading_run_id"] and row["response"] == {"text": "Some answer that states the first idea only", "hits": [True, False]}
    run = conn.execute("SELECT role, status FROM model_runs WHERE id = %s", (row["grading_run_id"],)).fetchone()
    assert run == {"role": "verify", "status": "ok"}
    # half credit: evidence strength 0.8, direction follows y - p (0.5 vs p 0.5: no move up or down beyond the half-life rule)
    st = learner.load_states(conn, sid, [concept_id(conn, bankc.cid, "gradient descent")]).popitem()[1]
    assert st.n == 1 and st.theta == pytest.approx(0.0, abs=1e-9)


def test_short_answer_full_marks_use_strength_0_8(bankc, conn):
    _sid, _qid, at = setup(bankc, conn, qtype="short")
    bankc.chat.marks_hook = lambda points, answer, hits: [True, True]
    g = grade(bankc, conn, at, text="states idea one of gradient descent states idea two of gradient descent")
    assert g.score == 1.0
    ev = conn.execute("SELECT evidence_weight, after FROM learner_events WHERE attempt_id = %s", (at,)).fetchone()
    assert ev["evidence_weight"] == pytest.approx(0.8) and ev["after"]["inputs"]["s"] == 0.8


def test_wrong_short_answer_asks_for_a_listed_misconception_and_records_only_a_named_match(bankc, conn):
    _sid, _qid, at = setup(bankc, conn, qtype="short")
    cid = concept_id(conn, bankc.cid, "gradient descent")
    m = conn.execute("INSERT INTO misconceptions (concept_id, description) VALUES (%s, 'thinks gradient descent maximises the loss') RETURNING id", (cid,)).fetchone()["id"]
    conn.commit()
    seen = {}
    bankc.chat.marks_hook = lambda points, answer, hits: [False, False]
    bankc.chat.pick_hook = lambda listed, answer, out: (seen.update(listed=listed), {"misconception_id": m})[1]
    g = grade(bankc, conn, at, text="It maximises the loss")
    assert g.score == 0.0 and g.misconception == "thinks gradient descent maximises the loss"
    assert m in [i for i, _ in seen["listed"]]
    assert conn.execute("SELECT misconception_id FROM attempts WHERE id = %s", (at,)).fetchone()["misconception_id"] == m


@pytest.mark.parametrize("pick", [None, 999999])
def test_unnamed_or_unlisted_misconception_is_not_recorded(bankc, conn, pick):
    _sid, _qid, at = setup(bankc, conn, qtype="short")
    bankc.chat.marks_hook = lambda points, answer, hits: [False, False]
    bankc.chat.pick_hook = lambda listed, answer, out: {"misconception_id": pick}
    conn.execute("INSERT INTO misconceptions (concept_id, description) VALUES (%s, 'something')", (concept_id(conn, bankc.cid, "gradient descent"),))
    conn.commit()
    g = grade(bankc, conn, at, text="no idea")
    assert g.misconception is None
    assert conn.execute("SELECT misconception_id FROM attempts WHERE id = %s", (at,)).fetchone()["misconception_id"] is None


def test_correct_short_answer_never_asks_for_a_misconception(bankc, conn):
    _sid, _qid, at = setup(bankc, conn, qtype="short")
    bankc.chat.marks_hook = lambda points, answer, hits: [True, True]
    before = len([c for c in bankc.chat.calls if c["schema"] == "MisconceptionPick"])
    grade(bankc, conn, at, text="all of it")
    assert len([c for c in bankc.chat.calls if c["schema"] == "MisconceptionPick"]) == before


# --- failure leaves nothing -----------------------------------------------------------------------------------------------------------

def test_failed_marking_leaves_no_partial_state(bankc, conn):
    sid, _qid, at = setup(bankc, conn, qtype="short")
    bankc.chat.marks_hook = lambda points, answer, hits: [True]                  # does not fit the two-point rubric
    with pytest.raises(grading.GradingError):
        grade(bankc, conn, at, text="whatever")
    conn.rollback()
    assert conn.execute("SELECT score, answered_at, grading_run_id FROM attempts WHERE id = %s", (at,)).fetchone() == {
        "score": None, "answered_at": None, "grading_run_id": None}
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0
    assert conn.execute("SELECT count(*) AS n FROM student_concepts WHERE student_id = %s", (sid,)).fetchone()["n"] == 0
    # a model outage during marking is an LLM error: same, nothing recorded
    from app.llm import LLMError
    bankc.chat.marks_hook = None
    orig = bankc.chat.chat

    def down(**kw):
        raise ConnectionError("endpoint down")
    bankc.chat.chat = down
    with pytest.raises(LLMError):
        grade(bankc, conn, at, text="whatever")
    bankc.chat.chat = orig
    conn.rollback()
    assert conn.execute("SELECT score FROM attempts WHERE id = %s", (at,)).fetchone()["score"] is None


def test_failed_learner_update_rolls_back_the_attempt_too(bankc, conn, monkeypatch):
    sid, qid, at = setup(bankc, conn)
    real = learner._commit

    def flaky(*a, **kw):
        if kw.get("attempt_id") is not None:
            raise RuntimeError("disk full")
        return real(*a, **kw)
    monkeypatch.setattr(learner, "_commit", flaky)
    with pytest.raises(RuntimeError):
        grade(bankc, conn, at, choice=0)
    conn.rollback()
    row = conn.execute("SELECT score, answered_at, feedback, misconception_id FROM attempts WHERE id = %s", (at,)).fetchone()
    assert row == {"score": None, "answered_at": None, "feedback": None, "misconception_id": None}
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0
    assert conn.execute("SELECT b_n FROM questions WHERE id = %s", (qid,)).fetchone()["b_n"] == 0
    monkeypatch.setattr(learner, "_commit", real)
    g = grade(bankc, conn, at, choice=0)                                          # and the attempt can still be answered
    assert g.score == 1.0


def test_failed_grading_inside_one_request_transaction_rolls_back_everything(bankc, conn, monkeypatch):
    """Even with the caller's transaction left open (no rollback call), the savepoint removed the partial writes."""
    sid, _qid, at = setup(bankc, conn)
    real = learner._commit

    def flaky(*a, **kw):
        if kw.get("attempt_id") is not None:
            raise RuntimeError("boom")
        return real(*a, **kw)
    monkeypatch.setattr(learner, "_commit", flaky)
    with pytest.raises(RuntimeError):
        grading.grade_attempt(conn, bankc.models, bankc.settings, at, AttemptIn(choice=0), now=NOW)
    assert conn.execute("SELECT score FROM attempts WHERE id = %s", (at,)).fetchone()["score"] is None
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0


# --- carried questions ---------------------------------------------------------------------------------------------------------------------

def test_resolve_misconception_follows_carried_copies(bankc, conn):
    cid = concept_id(conn, bankc.cid, "gradient descent")
    v1 = conn.execute("SELECT taxonomy_version_id AS v FROM concepts WHERE id = %s", (cid,)).fetchone()["v"]
    tv2 = conn.execute("INSERT INTO taxonomy_versions (course_id, version, status, config, parent_version_id) VALUES (%s, 2, 'candidate', '{}', %s) RETURNING id", (bankc.cid, v1)).fetchone()["id"]
    c2 = conn.execute("INSERT INTO concepts (taxonomy_version_id, kind, name, syllabus_order) VALUES (%s, 'concept', 'gd2', 1) RETURNING id", (tv2,)).fetchone()["id"]
    m1 = conn.execute("INSERT INTO misconceptions (concept_id, description) VALUES (%s, 'm') RETURNING id", (cid,)).fetchone()["id"]
    m2 = conn.execute("INSERT INTO misconceptions (concept_id, description, migrated_from_id) VALUES (%s, 'm', %s) RETURNING id", (c2, m1)).fetchone()["id"]
    assert grading.resolve_misconception(conn, m1, v1) == m1
    assert grading.resolve_misconception(conn, m1, tv2) == m2
    assert grading.resolve_misconception(conn, m1, 999999) == m1                    # the concept did not survive: keep the original
    conn.rollback()
