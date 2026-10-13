"""Slice 3: question selection (SPEC §10.4) and the adaptive diagnostic."""

import math
from datetime import UTC, datetime, timedelta

import pytest
from conftest import add_question, concept_id, new_student, set_theta

from app.assessment import grading, selection
from app.assessment.selection import Graph
from app.models import AttemptIn

NOW = datetime(2026, 4, 1, tzinfo=UTC)


def quiz(stack, conn, student, scope=None, n=3, kind="quiz", types=None):
    aid, attempts = selection.create_assessment(conn, stack.models, stack.settings, student, stack.cid, kind, scope or {}, n,
                                                types, now=NOW)
    conn.commit()
    return aid, attempts


def picked(conn, attempts):
    return conn.execute(
        """SELECT a.id, a.selection, a.predicted_p, q.id AS qid, q.type, q.signature, q.difficulty_label, c.name
           FROM attempts a JOIN questions q ON q.id = a.question_id JOIN concepts c ON c.id = (a.selection->>'concept_id')::int
           WHERE a.id = ANY(%s) ORDER BY a.id""", (attempts,)).fetchall()


def answer(stack, conn, attempt_id, correct=True, now=NOW):
    """Answer an attempt right or wrong, whatever its type."""
    a = conn.execute("SELECT a.*, q.type, q.options, q.rubric, q.numeric_spec FROM attempts a JOIN questions q ON q.id = a.question_id"
                     " WHERE a.id = %s", (attempt_id,)).fetchone()
    if a["type"] == "mcq":
        idx = next(i for i, o in enumerate(a["options"]) if o["correct"] == correct)
        body = AttemptIn(choice=idx)
    elif a["type"] == "numeric":
        truth = 1.0
        from app.assessment import numeric
        truth = numeric.run_solver(a["numeric_spec"]["solver"], a["params"])
        body = AttemptIn(value=truth if correct else truth + 1000)
    else:
        body = AttemptIn(text=" ".join(r["point"] for r in a["rubric"]) if correct else "I do not know")
    g = grading.grade_attempt(conn, stack.models, stack.settings, attempt_id, body, now=now)
    conn.commit()
    return g


# --- which questions can be served ------------------------------------------------------------------------------------

def test_only_verified_questions_at_min_level_are_served(bankc, conn):
    """Every question of the concept is made non-servable in a different way; nothing is written in the request."""
    sid = new_student(conn)
    lr = concept_id(conn, bankc.cid, "learning rate")
    conn.execute("""UPDATE questions SET status = 'pending' WHERE id IN (
                       SELECT q.id FROM questions q JOIN question_concepts qc ON qc.question_id = q.id WHERE qc.concept_id = %s
                       AND q.difficulty_label = 'easy')""", (lr,))
    conn.execute("""UPDATE questions SET status = 'retired' WHERE id IN (
                       SELECT q.id FROM questions q JOIN question_concepts qc ON qc.question_id = q.id WHERE qc.concept_id = %s
                       AND q.difficulty_label = 'medium')""", (lr,))
    # hard ones stay 'verified' but get a level-1 verification (same model checked its own work)
    for i, qid in enumerate([r["id"] for r in conn.execute(
            """SELECT q.id FROM questions q JOIN question_concepts qc ON qc.question_id = q.id
               WHERE qc.concept_id = %s AND q.difficulty_label = 'hard'""", (lr,))]):
        add_question(conn, bankc, bankc.cid, "learning rate", difficulty="hard", level=1, unique=f"lvl1-{i}")
        conn.execute("UPDATE questions SET status = 'retired' WHERE id = %s", (qid,))
    add_question(conn, bankc, bankc.cid, "learning rate", difficulty="hard", status="rejected", unique="rej")
    conn.commit()
    bankc.chat.blind_hook = lambda q, out: {**out, "answerable": False}        # nothing new can be generated either
    with pytest.raises(selection.SelectionError, match="no servable question"):   # exam: no prerequisite stands in
        quiz(bankc, conn, sid, {"concept_ids": [lr]}, n=3, kind="exam")
    conn.rollback()
    assert conn.execute("SELECT count(*) AS n FROM attempts WHERE student_id = %s", (sid,)).fetchone()["n"] == 0
    # once something servable exists, it is that and only that
    good = add_question(conn, bankc, bankc.cid, "learning rate", difficulty="medium", unique="good")
    conn.commit()
    _, attempts = quiz(bankc, conn, sid, {"concept_ids": [lr]}, n=3)
    assert [r["qid"] for r in picked(conn, attempts)] == [good]


def test_served_questions_always_carry_a_level_at_or_above_the_minimum(bankc, conn):
    sid = new_student(conn)
    _, attempts = quiz(bankc, conn, sid, n=10)
    rows = conn.execute("""SELECT v.level, v.passed, q.status FROM attempts a JOIN questions q ON q.id = a.question_id
                           JOIN verifications v ON v.id = q.verification_id WHERE a.id = ANY(%s)""", (attempts,)).fetchall()
    assert len(rows) == 10 and all(r["level"] >= int(bankc.settings.verify_min_level) and r["passed"] and r["status"] == "verified" for r in rows)
    for a in attempts:
        assert selection.question_out(conn, a).verification_level >= 2


def test_question_out_has_no_answer_key(bankc, conn):
    sid = new_student(conn)
    _, attempts = quiz(bankc, conn, sid, {"concept_ids": [concept_id(conn, bankc.cid, "overfitting")]}, n=1, types=["mcq"])
    out = selection.question_out(conn, attempts[0]).model_dump()
    assert out["type"] == "mcq" and len(out["options"]) == 4 and all(isinstance(o, str) for o in out["options"])
    blob = str(out).lower()
    assert "correct" not in out and "misconception" not in blob and "explanation" not in blob


# --- priority, caps, difficulty zone ------------------------------------------------------------------------------------

def test_weakest_concept_first_and_no_concept_more_than_ceil_n_over_3(bankc, conn):
    sid = new_student(conn)
    for name, theta in [("loss function", 2.0), ("mean squared error", 1.5), ("gradient descent", 1.0), ("learning rate", 0.5),
                        ("overfitting", -1.0)]:
        set_theta(conn, sid, bankc.cid, name, theta, last=NOW - timedelta(minutes=1))
    conn.commit()
    _, attempts = quiz(bankc, conn, sid, n=7)
    rows = picked(conn, attempts)
    names = [r["name"] for r in rows]
    assert len(rows) == 7 and names[0] == "overfitting"
    assert all(names.count(n) <= math.ceil(7 / 3) for n in set(names))
    assert names[:5] == ["overfitting", "learning rate", "gradient descent", "mean squared error", "loss function"]   # weakest first


def test_p_zone_picks_the_question_closest_to_0_675(bankc, conn):
    lo = new_student(conn, "lo")
    hi = new_student(conn, "hi")
    set_theta(conn, lo, bankc.cid, "overfitting", 0.0, var=0.2, last=NOW)
    set_theta(conn, hi, bankc.cid, "overfitting", 2.0, var=0.2, last=NOW)
    conn.commit()
    scope = {"concept_ids": [concept_id(conn, bankc.cid, "overfitting")]}
    r_lo = picked(conn, quiz(bankc, conn, lo, scope, n=1, types=["mcq"])[1])[0]
    r_hi = picked(conn, quiz(bankc, conn, hi, scope, n=1, types=["mcq"])[1])[0]
    assert r_lo["difficulty_label"] == "easy" and r_lo["predicted_p"] == pytest.approx(1 / (1 + math.exp(-1.0)))   # p(easy) = .73
    assert r_hi["difficulty_label"] == "hard" and r_hi["predicted_p"] == pytest.approx(1 / (1 + math.exp(-1.0)))   # theta 2, b 1


# --- prerequisite-first -------------------------------------------------------------------------------------------------------

def test_weak_concept_with_weak_prerequisite_is_replaced_by_the_prerequisite(bankc, conn):
    sid = new_student(conn)
    set_theta(conn, sid, bankc.cid, "gradient descent", -1.0, last=NOW)         # m = .27 < .5
    set_theta(conn, sid, bankc.cid, "loss function", -1.2, last=NOW)             # its prerequisite, also weak
    conn.commit()
    gd, loss = concept_id(conn, bankc.cid, "gradient descent"), concept_id(conn, bankc.cid, "loss function")
    _, attempts = quiz(bankc, conn, sid, {"concept_ids": [gd]}, n=2)             # the prerequisite is outside the scope
    rows = picked(conn, attempts)
    assert all(r["selection"]["concept_id"] == loss and r["selection"]["for_concept_id"] == gd
               and r["selection"]["prerequisite_check"] is True for r in rows)
    out = selection.question_out(conn, attempts[0])
    assert out.prerequisite_check and out.for_concept == "gradient descent" and out.concept_names == ["loss function"]


@pytest.mark.parametrize("theta_gd,theta_loss,expect", [
    (-1.0, 1.0, "gradient descent"),        # prerequisite is fine: test the concept itself
    (1.0, -1.5, "gradient descent"),        # the concept is fine: no substitution even with a weak prerequisite
    (-1.0, 0.0, "gradient descent"),        # prerequisite at m = .5 is not below .5
    (-1.0, -0.01, "loss function"),         # just below
])
def test_substitution_thresholds(bankc, conn, theta_gd, theta_loss, expect):
    sid = new_student(conn)
    set_theta(conn, sid, bankc.cid, "gradient descent", theta_gd, last=NOW)
    set_theta(conn, sid, bankc.cid, "loss function", theta_loss, last=NOW)
    conn.commit()
    _, attempts = quiz(bankc, conn, sid, {"concept_ids": [concept_id(conn, bankc.cid, "gradient descent")]}, n=1)
    assert picked(conn, attempts)[0]["name"] == expect


def test_substitution_is_one_level_and_picks_the_weakest_prerequisite(bankc, conn):
    sid = new_student(conn)
    for name, theta in [("learning rate", -1.0), ("gradient descent", -1.0), ("loss function", -2.0)]:
        set_theta(conn, sid, bankc.cid, name, theta, last=NOW)
    conn.commit()
    lr = concept_id(conn, bankc.cid, "learning rate")
    _, attempts = quiz(bankc, conn, sid, {"concept_ids": [lr]}, n=1)
    assert picked(conn, attempts)[0]["name"] == "gradient descent"               # SPEC: replace c with p, one step


def test_exam_does_not_substitute_and_covers_topics_in_proportion(bankc, conn):
    sid = new_student(conn)
    set_theta(conn, sid, bankc.cid, "gradient descent", -1.0, last=NOW)
    set_theta(conn, sid, bankc.cid, "loss function", -1.5, last=NOW)
    conn.commit()
    aid, attempts = quiz(bankc, conn, sid, n=5, kind="exam")
    rows = picked(conn, attempts)
    assert not any(r["selection"]["prerequisite_check"] for r in rows)
    topics = {r["id"]: r["name"] for r in conn.execute("SELECT c.id, p.name FROM concepts c JOIN concepts p ON p.id = c.parent_id")}
    per_topic = {}
    for r in rows:
        per_topic[topics[r["selection"]["concept_id"]]] = per_topic.get(topics[r["selection"]["concept_id"]], 0) + 1
    assert per_topic == {"Topic 1": 3, "Topic 2": 2}                             # 3 of 5 concepts vs 2 of 5, n = 5
    assert {r["type"] for r in rows} <= {"mcq", "msq", "numeric"}                # never a short answer
    sel = conn.execute("SELECT selection_params, kind FROM assessments WHERE id = %s", (aid,)).fetchone()
    assert sel["kind"] == "exam" and sel["selection_params"]["policy"] == "exam" and not sel["selection_params"]["prerequisite_substitution"]


def test_type_mix_is_balanced_when_requested(bankc, conn):
    sid = new_student(conn)
    _, attempts = quiz(bankc, conn, sid, n=6, types=["mcq", "short"])
    kinds = [r["type"] for r in picked(conn, attempts)]
    assert set(kinds) == {"mcq", "short"} and abs(kinds.count("mcq") - kinds.count("short")) <= 1


# --- no repeats ---------------------------------------------------------------------------------------------------------------------

def test_no_question_repeats_within_or_across_quizzes(bankc, conn):
    sid = new_student(conn)
    seen_q, seen_sig = set(), set()
    for round_ in range(3):
        _, attempts = quiz(bankc, conn, sid, n=8)
        rows = picked(conn, attempts)
        assert len(rows) == 8
        for r in rows:
            assert r["qid"] not in seen_q and r["signature"] not in seen_sig
            seen_q.add(r["qid"])
            seen_sig.add(r["signature"])
        for a in attempts[:3]:
            answer(bankc, conn, a, correct=round_ % 2 == 0)        # answered or not, a served question counts as seen


def test_near_identical_stems_are_not_served_to_a_student_who_saw_one(bankc, conn):
    sid = new_student(conn)
    a = add_question(conn, bankc, bankc.cid, "overfitting", stem="What does overfitting mean for a trained model?", unique="a")
    b = add_question(conn, bankc, bankc.cid, "overfitting", stem="What does overfitting mean for a trained model?", unique="b")   # other signature, same stem
    c = add_question(conn, bankc, bankc.cid, "overfitting", stem="Name the main regularization penalty weights", unique="c")
    conn.execute("UPDATE questions SET status = 'retired' WHERE id IN (SELECT q.id FROM questions q JOIN question_concepts qc ON qc.question_id = q.id"
                 " WHERE qc.concept_id = %s AND q.id NOT IN (%s, %s, %s))", (concept_id(conn, bankc.cid, "overfitting"), a, b, c))
    conn.commit()
    scope = {"concept_ids": [concept_id(conn, bankc.cid, "overfitting")]}
    first = picked(conn, quiz(bankc, conn, sid, scope, n=1, types=["mcq"])[1])[0]["qid"]
    second = picked(conn, quiz(bankc, conn, sid, scope, n=1, types=["mcq"])[1])[0]["qid"]
    assert {first, second} != {a, b} and c in {first, second}       # the twin of a served stem is skipped (cosine 1.0)


def test_numeric_question_gets_fresh_parameters_each_time_until_exhausted(bankc, conn):
    sid = new_student(conn)
    lr = concept_id(conn, bankc.cid, "learning rate")
    conn.execute("UPDATE questions SET status = 'retired' WHERE id IN (SELECT question_id FROM question_concepts WHERE concept_id = %s)", (lr,))
    qid = add_question(conn, bankc, bankc.cid, "learning rate", qtype="numeric", numeric_params={"a": [1, 2, 1], "b": [1, 1, 1]}, unique="n")
    conn.commit()
    drawn = []
    for _ in range(2):
        _, attempts = quiz(bankc, conn, sid, {"concept_ids": [lr]}, n=1, types=["numeric"])
        row = conn.execute("SELECT * FROM attempts WHERE id = %s", (attempts[0],)).fetchone()
        assert row["question_id"] == qid and "{a}" not in row["rendered_stem"] and row["params"] not in drawn
        assert row["rendered_stem"] == f"Compute {row['params']['a']:g} times {row['params']['b']:g} for learning rate n"
        drawn.append(row["params"])
    with pytest.raises(selection.SelectionError):                              # both variants used, nothing else servable
        quiz(bankc, conn, sid, {"concept_ids": [lr]}, n=1, kind="exam", types=["numeric"])


def test_empty_bank_writes_nothing_in_the_request_and_queues_one_refill(bankc, conn):
    sid = new_student(conn)
    lr = concept_id(conn, bankc.cid, "learning rate")
    conn.execute("UPDATE questions SET status = 'retired' WHERE id IN (SELECT question_id FROM question_concepts WHERE concept_id = %s)", (lr,))
    conn.commit()
    before = conn.execute("SELECT count(*) AS n FROM questions").fetchone()["n"]
    for kind in ("exam", "exam"):                                               # asked twice, queued once
        with pytest.raises(selection.SelectionError, match="no servable question"):
            quiz(bankc, conn, sid, {"concept_ids": [lr]}, n=1, kind=kind)
        conn.rollback()
    _, attempts = quiz(bankc, conn, sid, {"concept_ids": [lr]}, n=1)             # adaptive quiz: a verified prerequisite
    sel = conn.execute("SELECT selection FROM attempts WHERE id = %s", (attempts[0],)).fetchone()["selection"]
    assert sel["prerequisite_check"] and sel["for_concept_id"] == lr and sel["concept_id"] != lr
    assert conn.execute("SELECT count(*) AS n FROM questions").fetchone()["n"] == before
    jobs = conn.execute("SELECT * FROM jobs WHERE dedupe_key LIKE 'refill_bank:%%'").fetchall()
    assert len(jobs) == 1 and jobs[0]["kind"] == "fill_bank" and jobs[0]["priority"] > 0
    assert jobs[0]["payload"]["cells"][0]["c"] == lr


# --- scope -------------------------------------------------------------------------------------------------------------------------

def test_scope_by_topic_source_and_validation(bankc, conn):
    sid = new_student(conn)
    t1 = conn.execute("SELECT id FROM concepts WHERE name = 'Topic 1'").fetchone()["id"]
    names = {r["name"] for r in picked(conn, quiz(bankc, conn, sid, {"topic_ids": [t1]}, n=6)[1])}
    assert names <= {"loss function", "mean squared error", "gradient descent"}
    _, attempts = quiz(bankc, conn, new_student(conn, "b"), {"source_ids": [bankc.sid]}, n=2)
    assert len(attempts) == 2
    for bad in ({"concept_ids": [999999]}, {"topic_ids": [concept_id(conn, bankc.cid, "overfitting")]}, {"source_ids": [999999]}):
        with pytest.raises(selection.SelectionError):
            selection.create_assessment(conn, bankc.models, bankc.settings, sid, bankc.cid, "quiz", bad, 2)
        conn.rollback()
    with pytest.raises(selection.SelectionError, match="unknown assessment kind"):
        selection.create_assessment(conn, bankc.models, bankc.settings, sid, bankc.cid, "bogus", {}, 2)


def test_assessment_records_taxonomy_version_and_selection_params(bankc, conn):
    sid = new_student(conn)
    aid, _ = quiz(bankc, conn, sid, n=2)
    a = conn.execute("SELECT a.*, c.active_taxonomy_version_id AS active FROM assessments a JOIN courses c ON c.id = a.course_id WHERE a.id = %s", (aid,)).fetchone()
    p = a["selection_params"]
    assert a["taxonomy_version_id"] == a["active"] and a["kind"] == "quiz"
    assert p["policy"] == "adaptive" and p["p_target"] == 0.675 and p["p_band"] == [0.6, 0.75] and p["prerequisite_substitution"] is True
    assert p["priority"] == {"weak": 0.6, "due": 0.4} and p["dedup_threshold_id"] and p["verify_min_level"] == 2 and p["learner_params_version"] == 1


def test_assessment_needs_a_serving_course(bankc, conn):
    sid = new_student(conn)
    conn.execute("INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (%s, 'ready', 'archived', 't')", (bankc.cid,))
    conn.commit()
    with pytest.raises(selection.AssessmentNotAllowed):
        selection.create_assessment(conn, bankc.models, bankc.settings, sid, bankc.cid, "quiz", {}, 2)


# --- diagnostic ----------------------------------------------------------------------------------------------------------------------

def test_diagnostic_frontier_rules():
    g = Graph({i: {"name": n, "parent_id": None, "syllabus_order": i, "kind": "concept"} for i, n in enumerate("ABCDE", 1)})
    for s, d in [(1, 3), (2, 3), (3, 4), (3, 5)]:              # A->C, B->C, C->D, C->E
        g.prereqs.setdefault(d, []).append(s)
        g.dependents.setdefault(s, []).append(d)
    scope = [1, 2, 3, 4, 5]
    assert selection.diagnostic_frontier(g, scope, {}, set()) == [1, 2]                       # roots only
    assert selection.diagnostic_frontier(g, scope, {1: True}, set()) == [2, 3]                # pass A: C opens, B still a root
    assert selection.diagnostic_frontier(g, scope, {1: True, 3: True}, set()) == [4, 5]       # pass C: its prerequisite B is skipped
    assert selection.diagnostic_frontier(g, scope, {1: False}, set()) == [2]                  # fail A: stop that branch
    assert selection.diagnostic_frontier(g, scope, {1: True, 2: False}, set()) == []          # C has a failed prerequisite
    assert selection.diagnostic_frontier(g, scope, {1: True}, {2, 3}) == []                   # unavailable concepts are not retried


def test_diagnostic_runs_the_branching_path_for_a_new_student(bankc, conn):
    sid = new_student(conn)
    aid, attempts = selection.create_assessment(conn, bankc.models, bankc.settings, sid, bankc.cid, "diagnostic", {}, 10, now=NOW)
    conn.commit()
    order = []
    current = attempts[0]
    outcomes = {"loss function": True, "mean squared error": False, "gradient descent": True, "learning rate": False,
                "overfitting": True}
    done = False
    while not done:
        row = picked(conn, [current])[0]
        assert row["difficulty_label"] == "medium" and row["type"] in ("mcq", "short", "numeric")      # one medium question each
        order.append(row["name"])
        g = answer(bankc, conn, current, outcomes[row["name"]])
        done = g.assessment_done
        current = g.next_question.attempt_id if g.next_question else None
    # roots first (loss function < overfitting by syllabus); loss passed -> its dependents in syllabus order
    assert order[:3] == ["loss function", "mean squared error", "gradient descent"]
    assert order[3:] == ["learning rate", "overfitting"] or order[3:] == ["overfitting", "learning rate"]
    assert len(set(order)) == len(order) == 5
    a = conn.execute("SELECT * FROM assessments WHERE id = %s", (aid,)).fetchone()
    assert a["finished_at"] is not None and a["kind"] == "diagnostic"
    assert selection.diagnostic_next(conn, bankc.models, bankc.settings, aid, NOW) is None


def test_diagnostic_stops_descending_after_a_wrong_answer(bankc, conn):
    sid = new_student(conn)
    _aid, attempts = selection.create_assessment(conn, bankc.models, bankc.settings, sid, bankc.cid, "diagnostic", {}, 10, now=NOW)
    conn.commit()
    asked = [picked(conn, attempts)[0]["name"]]
    g = answer(bankc, conn, attempts[0], correct=False)             # loss function wrong: gd and mse are never asked
    while g.next_question:
        asked.append(picked(conn, [g.next_question.attempt_id])[0]["name"])
        g = answer(bankc, conn, g.next_question.attempt_id, correct=False)
    assert asked == ["loss function", "overfitting"] and g.assessment_done


def test_diagnostic_budget_and_repeat_safety(bankc, conn):
    sid = new_student(conn)
    aid, attempts = selection.create_assessment(conn, bankc.models, bankc.settings, sid, bankc.cid, "diagnostic", {}, 2, now=NOW)
    conn.commit()
    assert selection.diagnostic_next(conn, bankc.models, bankc.settings, aid, NOW) == attempts[0]   # pending one is returned again
    g = answer(bankc, conn, attempts[0], True)
    g2 = answer(bankc, conn, g.next_question.attempt_id, True)
    assert g2.assessment_done and g2.next_question is None                                          # n = 2 used up
    assert conn.execute("SELECT count(*) AS n FROM attempts WHERE assessment_id = %s", (aid,)).fetchone()["n"] == 2


def test_diagnostic_skips_concepts_it_cannot_ask(bankc, conn):
    sid = new_student(conn)
    conn.execute("UPDATE questions SET status = 'retired' WHERE id IN (SELECT question_id FROM question_concepts WHERE concept_id = %s)",
                 (concept_id(conn, bankc.cid, "loss function"),))
    conn.commit()
    bankc.chat.blind_hook = lambda q, out: {**out, "answerable": False}
    aid, attempts = selection.create_assessment(conn, bankc.models, bankc.settings, sid, bankc.cid, "diagnostic", {}, 10, now=NOW)
    assert picked(conn, attempts)[0]["name"] == "overfitting"                                       # loss function unavailable: next root
    assert concept_id(conn, bankc.cid, "loss function") in conn.execute("SELECT selection_params FROM assessments WHERE id = %s", (aid,)).fetchone()["selection_params"]["unavailable"]
