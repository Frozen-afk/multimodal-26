"""Questions written on demand for a quiz (ondemand.py) and multiple-select grading. Models are the deterministic
fakes; what is checked is the planning, the job, the status the client polls and the grading rules."""

import pytest
from app.assessment import ondemand
from app.main import create_app
from conftest import concept_id
from fastapi.testclient import TestClient
from fakes import FakeChat

NONE = {"mcq": 0, "msq": 0, "numeric": 0}


@pytest.fixture
def api(bankc):
    with TestClient(create_app(bankc.settings, bankc.factory)) as client:
        yield client


def ask(api, sid, cid, counts, kind="quiz", scope=None, status=201):
    api.act_as(sid)
    r = api.post("/assessments", json={"student_id": sid, "course_id": cid, "kind": kind, "counts": counts,
                                       "scope": scope or {}})
    assert r.status_code == status, r.text
    return r.json()


def run_jobs(stack):
    while stack.pipeline.run_once():
        pass


def types_of(qs):
    return sorted(q["type"] for q in qs)


def correct_body(conn, attempt_id):
    a = conn.execute("SELECT q.type, q.options FROM attempts a JOIN questions q ON q.id = a.question_id WHERE a.id = %s",
                     (attempt_id,)).fetchone()
    right = [i for i, o in enumerate(a["options"]) if o["correct"]]
    return {"choices": right} if a["type"] == "msq" else {"choice": right[0]}


# --- request validation ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("counts,kind", [
    ({"mcq": 3}, "quiz"),                     # not one of 0, 2, 4, 6, 8, 10
    ({"mcq": 12}, "quiz"),
    ({}, "quiz"),                             # nothing asked for
    (NONE, "quiz"),
    ({"short": 2}, "quiz"),                   # descriptive questions are not offered
    ({"mcq": 2}, "diagnostic"),               # the diagnostic picks its own questions
])
def test_counts_are_validated(api, bankc, counts, kind):
    sid = api.act_as()
    ask(api, sid, bankc.cid, counts, kind=kind, status=422)


# --- bank first, then the job ------------------------------------------------------------------------------------------------

def test_what_the_bank_has_is_served_at_once_and_nothing_is_queued(api, bankc, conn):
    sid = api.act_as()
    calls = len(bankc.chat.calls)
    a = ask(api, sid, bankc.cid, {"mcq": 4})
    assert types_of(a["questions"]) == ["mcq"] * 4
    assert a["generation"] == {"status": "done", "requested": {**NONE, "mcq": 4}, "ready": {**NONE, "mcq": 4},
                               "missing": NONE, "progress": 1.0, "error": None}
    assert len(bankc.chat.calls) == calls                                          # no model call in the request
    row = conn.execute("SELECT generation_job_id, selection_params FROM assessments WHERE id = %s", (a["id"],)).fetchone()
    assert row["generation_job_id"] is None and row["selection_params"]["policy"] == "on_demand"
    assert row["selection_params"]["counts"] == {**NONE, "mcq": 4} and row["selection_params"]["from_bank"] == 4


def test_missing_questions_are_written_by_a_job_and_appear_in_the_assessment(api, bankc, conn):
    sid = api.act_as()
    calls = len(bankc.chat.calls)
    a = ask(api, sid, bankc.cid, {"mcq": 2, "msq": 4})
    assert types_of(a["questions"]) == ["mcq", "mcq"] and len(bankc.chat.calls) == calls    # the bank has no msq
    g = a["generation"]
    assert g["status"] == "writing" and g["ready"] == {**NONE, "mcq": 2} and g["progress"] == 0.0
    job = conn.execute("SELECT j.* FROM jobs j JOIN assessments a ON a.generation_job_id = j.id WHERE a.id = %s",
                       (a["id"],)).fetchone()
    assert job["kind"] == "generate_questions" and job["status"] == "queued" and job["priority"] == ondemand.JOB_PRIORITY
    assert [s["type"] for s in job["payload"]["slots"]] == ["msq"] * 4
    assert all(len(s["alternates"]) <= ondemand.MAX_ALTERNATES for s in job["payload"]["slots"])

    bankc.pipeline.run_once()                                                       # one slot per claim, then it yields
    mid = api.get(f"/assessments/{a['id']}").json()
    assert mid["generation"]["status"] == "writing" and mid["generation"]["ready"]["msq"] == 1
    assert 0 < mid["generation"]["progress"] < 1
    run_jobs(bankc)
    done = api.get(f"/assessments/{a['id']}").json()
    assert done["generation"] == {"status": "done", "requested": {**NONE, "mcq": 2, "msq": 4},
                                  "ready": {**NONE, "mcq": 2, "msq": 4}, "missing": NONE, "progress": 1.0, "error": None}
    assert [q["attempt_id"] for q in done["questions"]][:2] == [q["attempt_id"] for q in a["questions"]]
    assert all(q["verification_level"] >= 2 and len(q["options"]) == 4 for q in done["questions"])
    outcomes = [r["outcome"] for r in conn.execute("SELECT outcome FROM job_attempts WHERE job_id = %s ORDER BY started_at", (job["id"],))]
    assert outcomes == ["yielded"] * 3 + ["succeeded"]
    # every written question stays in the bank: another student asking the same is served from it at once, in the request
    written = {q["question_id"] for q in done["questions"] if q["type"] == "msq"}
    other = api.act_as(name="other")
    calls = len(bankc.chat.calls)
    again = ask(api, other, bankc.cid, {"msq": 4})
    assert len(again["questions"]) >= 3 and {q["question_id"] for q in again["questions"]} <= written
    assert len(bankc.chat.calls) == calls


def test_slots_of_different_types_are_written_in_turn(api, bankc, conn):
    sid = api.act_as()
    a = ask(api, sid, bankc.cid, {"msq": 4, "mcq": 0, "numeric": 0})
    conn.execute("UPDATE questions SET status = 'retired' WHERE course_id = %s AND type = 'mcq'", (bankc.cid,))
    conn.commit()
    b = ask(api, sid, bankc.cid, {"mcq": 2, "msq": 2})
    slots = conn.execute("SELECT j.payload FROM jobs j JOIN assessments a ON a.generation_job_id = j.id WHERE a.id = %s",
                         (b["id"],)).fetchone()["payload"]["slots"]
    assert [s["type"] for s in slots] == ["mcq", "msq", "mcq", "msq"]
    assert a["id"] != b["id"]


def test_a_type_the_material_cannot_carry_is_reported_missing(api, bankc):
    sid = api.act_as()
    # TEXTS has no equation, so no concept can carry a numeric question
    ask(api, sid, bankc.cid, {"numeric": 2}, status=422)
    a = ask(api, sid, bankc.cid, {"mcq": 2, "numeric": 4})
    assert types_of(a["questions"]) == ["mcq", "mcq"]
    assert a["generation"]["status"] == "done" and a["generation"]["missing"] == {**NONE, "numeric": 4}


def test_a_slot_that_never_verifies_tries_other_concepts_then_counts_as_missing(api, bankc, conn):
    sid = api.act_as()
    lr = concept_id(conn, bankc.cid, "learning rate")
    a = ask(api, sid, bankc.cid, {"msq": 2})
    slots = conn.execute("SELECT j.payload FROM jobs j JOIN assessments a ON a.generation_job_id = j.id WHERE a.id = %s",
                         (a["id"],)).fetchone()["payload"]["slots"]
    assert all(s["alternates"] and s["concept_id"] not in s["alternates"] for s in slots)
    bankc.chat.blind_hook = lambda q, out: {**out, "answerable": False}               # nothing ever verifies
    before = len([c for c in bankc.chat.calls if c["schema"] == "GeneratedQuestion"])
    run_jobs(bankc)
    tries = len([c for c in bankc.chat.calls if c["schema"] == "GeneratedQuestion"]) - before
    per_slot = [1 + len(s["alternates"]) for s in slots]
    assert tries == bankc.settings.bank_max_tries * sum(per_slot)
    done = api.get(f"/assessments/{a['id']}").json()
    assert done["questions"] == [] and done["generation"]["status"] == "done"
    assert done["generation"]["missing"] == {**NONE, "msq": 2}
    assert lr                                                                          # the scope had concepts to try


def test_a_job_that_dies_reports_stopped_and_keeps_what_it_made(api, bankc, conn):
    sid = api.act_as()
    a = ask(api, sid, bankc.cid, {"msq": 2})
    orig = bankc.chat.chat

    def chat(**kw):
        if FakeChat.schema_name(kw["response_format"], kw["messages"][-1]["content"]) == "GeneratedQuestion":
            raise RuntimeError("endpoint down")
        return orig(**kw)
    bankc.chat.chat = chat
    run_jobs(bankc)
    g = api.get(f"/assessments/{a['id']}").json()["generation"]
    assert g["status"] == "stopped" and "endpoint down" in g["error"] and g["missing"] == {**NONE, "msq": 2}


# --- finishing ---------------------------------------------------------------------------------------------------------------

def test_the_assessment_is_done_only_when_writing_is_over(api, bankc, conn):
    sid = api.act_as()
    a = ask(api, sid, bankc.cid, {"mcq": 2, "msq": 2})
    for q in a["questions"]:                                                           # the two from the bank
        g = api.post(f"/attempts/{q['attempt_id']}", json=correct_body(conn, q["attempt_id"])).json()
        assert g["score"] == 1.0
    assert g["assessment_done"] is False                                               # msq still being written
    run_jobs(bankc)
    rest = api.get(f"/assessments/{a['id']}").json()["questions"][2:]
    assert types_of(rest) == ["msq", "msq"]
    for q in rest:
        g = api.post(f"/attempts/{q['attempt_id']}", json=correct_body(conn, q["attempt_id"])).json()
    assert g["assessment_done"] is True
    assert conn.execute("SELECT finished_at FROM assessments WHERE id = %s", (a["id"],)).fetchone()["finished_at"]


def test_the_job_finishes_an_assessment_whose_questions_were_all_answered(api, bankc, conn):
    sid = api.act_as()
    a = ask(api, sid, bankc.cid, {"mcq": 2, "msq": 2})
    for q in a["questions"]:
        api.post(f"/attempts/{q['attempt_id']}", json=correct_body(conn, q["attempt_id"]))
    bankc.chat.blind_hook = lambda q, out: {**out, "answerable": False}               # the msq slots fail
    run_jobs(bankc)
    assert conn.execute("SELECT finished_at FROM assessments WHERE id = %s", (a["id"],)).fetchone()["finished_at"]
    rep = api.get(f"/assessments/{a['id']}/report").json()
    assert rep["answered"] == rep["total"] == 2


def test_only_the_owner_can_read_an_assessment(api, bankc):
    sid = api.act_as()
    a = ask(api, sid, bankc.cid, {"mcq": 2})
    assert api.get(f"/assessments/{a['id']}").status_code == 200
    api.act_as(name="someone else")
    assert api.get(f"/assessments/{a['id']}").status_code == 404
    assert api.get("/assessments/999999").status_code == 404


def test_exam_order_goes_round_the_topics():
    from app.assessment.selection import Graph
    g = Graph({1: {"parent_id": None, "syllabus_order": 0}, 2: {"parent_id": None, "syllabus_order": 1},
               10: {"parent_id": 1, "syllabus_order": 2}, 11: {"parent_id": 1, "syllabus_order": 3},
               12: {"parent_id": 1, "syllabus_order": 4}, 20: {"parent_id": 2, "syllabus_order": 5}})
    assert ondemand._by_topic(g, [11, 12, 10, 20]) == [11, 20, 12, 10]


# --- multiple-select grading ----------------------------------------------------------------------------------------------------

@pytest.fixture
def msq_attempt(api, bankc, conn):
    sid = api.act_as()
    a = ask(api, sid, bankc.cid, {"msq": 2})
    run_jobs(bankc)
    q = api.get(f"/assessments/{a['id']}").json()["questions"][0]
    opts = conn.execute("SELECT q.options FROM attempts a JOIN questions q ON q.id = a.question_id WHERE a.id = %s",
                        (q["attempt_id"],)).fetchone()["options"]
    return sid, q, opts


def test_msq_needs_every_correct_option_and_names_a_marked_misconception(api, msq_attempt, conn):
    _sid, q, opts = msq_attempt
    right = [i for i, o in enumerate(opts) if o["correct"]]
    wrong = next(i for i, o in enumerate(opts) if not o["correct"])
    g = api.post(f"/attempts/{q['attempt_id']}", json={"choices": [right[0], wrong]}).json()
    assert g["score"] == 0.0 and g["misconception"]                                     # a wrong mark scores 0
    assert g["correct_answer"] == "; ".join(opts[i]["text"] for i in right)
    saved = api.get(f"/attempts/{q['attempt_id']}/feedback").json()
    assert saved["response"] == {"choices": sorted([right[0], wrong])} and saved["graded"]["score"] == 0.0


def test_msq_exact_set_scores_one_and_a_subset_earns_its_share(api, bankc, msq_attempt, conn):
    _sid, q, opts = msq_attempt
    right = [i for i, o in enumerate(opts) if o["correct"]]
    g = api.post(f"/attempts/{q['attempt_id']}", json={"choices": list(reversed(right))}).json()
    assert g["score"] == 1.0 and g["misconception"] is None
    second = api.get(f"/assessments/{conn.execute('SELECT assessment_id FROM attempts WHERE id = %s', (q['attempt_id'],)).fetchone()['assessment_id']}").json()["questions"][1]
    opts2 = conn.execute("SELECT q.options FROM attempts a JOIN questions q ON q.id = a.question_id WHERE a.id = %s",
                         (second["attempt_id"],)).fetchone()["options"]
    subset = [i for i, o in enumerate(opts2) if o["correct"]][:1]
    g2 = api.post(f"/attempts/{second['attempt_id']}", json={"choices": subset}).json()
    n_right = sum(o["correct"] for o in opts2)
    assert g2["score"] == pytest.approx(1 / n_right) and 0 < g2["score"] < 1          # partial credit
    assert g2["misconception"] is None                                                 # nothing wrong was marked


@pytest.mark.parametrize("body", [{"choice": 0}, {"choices": []}, {"choices": [7]}])
def test_msq_rejects_a_response_that_does_not_fit(api, msq_attempt, conn, body):
    _sid, q, _ = msq_attempt
    assert api.post(f"/attempts/{q['attempt_id']}", json=body).status_code == 422
    assert conn.execute("SELECT score FROM attempts WHERE id = %s", (q["attempt_id"],)).fetchone()["score"] is None


def test_msq_flashcard_lists_every_correct_option(bankc, conn):
    from app.flashcards import _card_text
    front, back = _card_text({"type": "msq", "stem": "Which hold?", "options": [
        {"text": "one", "correct": True}, {"text": "two", "correct": False}, {"text": "three", "correct": True},
        {"text": "four", "correct": False}]})
    assert "Select all that apply" in front and back == "A. one\nC. three"


def test_a_quiz_being_written_is_not_course_work(api, bankc):
    sid = api.act_as()
    ask(api, sid, bankc.cid, {"msq": 2})
    course = api.get(f"/courses/{bankc.cid}").json()
    assert course["state"] == "ready" and course["progress"] == 1.0 and course["practice_ready"]
    assert all(j["kind"] != "generate_questions" for j in course["jobs"])
