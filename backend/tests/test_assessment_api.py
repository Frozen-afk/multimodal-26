"""Slice 3 end to end through the HTTP API: students, intake, diagnostic, adaptive quizzes, misconceptions in the report,
no repeats, prerequisite checks, micro-checks, taxonomy-version isolation, atomic failures.
Models are the deterministic fakes; the rules and the bookkeeping are what is checked."""

import pytest
from app import learner
from app.main import create_app
from conftest import concept_id, first_question, make_attempt, new_student, run_pipeline
from fastapi.testclient import TestClient
from test_e2e import drain, gold_terms, upload


@pytest.fixture
def api(bankc):
    with TestClient(create_app(bankc.settings, bankc.factory)) as client:
        yield client


def student(api, name="Asha", **kw):
    """A new user (and learner profile); the client acts as it from now on."""
    sid = api.act_as(name=name)
    r = api.patch(f"/students/{sid}", json={"goals": "pass the exam", "language": "en", **kw})
    assert r.status_code == 200, r.text
    return sid


def body_for(conn, attempt_id, correct=True, distractor=None):
    """The response a student would send: the right answer, or a wrong one (a specific distractor if given)."""
    a = conn.execute("SELECT a.params, q.type, q.options, q.rubric, q.numeric_spec FROM attempts a JOIN questions q ON q.id = a.question_id"
                     " WHERE a.id = %s", (attempt_id,)).fetchone()
    if a["type"] == "mcq":
        if distractor is not None:
            return {"choice": distractor}
        return {"choice": next(i for i, o in enumerate(a["options"]) if o["correct"] == correct)}
    if a["type"] == "msq":
        if distractor is not None:
            return {"choices": [distractor]}
        return {"choices": [i for i, o in enumerate(a["options"]) if o["correct"]] if correct
                else [next(i for i, o in enumerate(a["options"]) if not o["correct"])]}
    if a["type"] == "numeric":
        from app.assessment import numeric
        truth = numeric.run_solver(a["numeric_spec"]["solver"], a["params"])
        return {"value": truth if correct else truth * 3 + 7}
    return {"text": " ".join(r["point"] for r in a["rubric"]) if correct else "I have no idea"}


def start(api, sid, cid, kind="quiz", n=4, **kw):
    api.act_as(sid)
    r = api.post("/assessments", json={"student_id": sid, "course_id": cid, "kind": kind, "n": n, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def mastery(api, cid, sid):
    api.act_as(sid)
    return {n["name"]: n["mastery"] for n in api.get(f"/courses/{cid}/graph", params={"student_id": sid}).json()["nodes"]}


# --- students and intake -----------------------------------------------------------------------------------------------------------

def test_create_list_and_validate_students(api):
    sid = student(api, exam_date="2026-12-01", language="hi")
    assert api.get("/students").json() == [{"id": sid, "name": "Asha", "goals": "pass the exam", "exam_date": "2026-12-01", "language": "hi"}]
    assert api.get("/students/me").json()["id"] == sid
    assert api.patch(f"/students/{sid}", json={"language": "fr"}).status_code == 422
    assert api.patch(f"/students/{sid}", json={"exam_date": "soon"}).status_code == 422
    assert api.post("/students", json={"name": "x"}).status_code == 405   # profiles come from registration


def test_intake_turns_topic_self_ratings_into_priors_and_events(api, bankc, conn):
    sid = student(api)
    tax = api.get(f"/courses/{bankc.cid}/taxonomy").json()
    topics = {c["name"]: c["id"] for c in tax["concepts"] if c["kind"] == "topic"}
    r = api.post(f"/students/{sid}/intake", json={"course_id": bankc.cid, "self_ratings": {topics["Topic 1"]: 5, topics["Topic 2"]: 1}})
    assert r.status_code == 200 and r.json() == {"ok": True, "concepts_rated": 5}
    rows = {c["name"]: c for c in conn.execute("SELECT c.name, sc.* FROM student_concepts sc JOIN concepts c ON c.id = sc.concept_id WHERE sc.student_id = %s", (sid,))}
    assert rows["gradient descent"]["theta"] == pytest.approx(1.5) and rows["gradient descent"]["self_rating"] == 5
    assert rows["overfitting"]["theta"] == pytest.approx(-1.5) and rows["overfitting"]["theta_var"] == pytest.approx(0.8)
    kinds = {e["kind"] for e in conn.execute("SELECT kind FROM learner_events WHERE student_id = %s", (sid,))}
    assert kinds == {"self_rating"}
    assert learner.replay_mismatches(conn, sid) == []
    g = mastery(api, bankc.cid, sid)
    assert g["gradient descent"] > 0.7 > 0.3 > g["overfitting"]
    # the rating shapes selection: the student who rated Topic 2 low is quizzed there first
    first = start(api, sid, bankc.cid, n=1)["questions"][0]
    assert first["concept_names"][0] in ("learning rate", "overfitting")


@pytest.mark.parametrize("ratings,status", [({"999999": 3}, 422), ({"__topic__": 9}, 422), ({"__topic__": 0}, 422), ({"x": 3}, 422)])
def test_intake_validation(api, bankc, conn, ratings, status):
    sid = student(api)
    topic = conn.execute("SELECT id FROM concepts WHERE kind = 'topic' LIMIT 1").fetchone()["id"]
    ratings = {(str(topic) if k == "__topic__" else k): v for k, v in ratings.items()}
    assert api.post(f"/students/{sid}/intake", json={"course_id": bankc.cid, "self_ratings": ratings}).status_code == status
    assert api.post("/students/999999/intake", json={"course_id": bankc.cid, "self_ratings": {}}).status_code == 404
    assert api.post(f"/students/{sid}/intake", json={"course_id": 999999, "self_ratings": {}}).status_code == 404
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0


# --- quiz, answers, errors ------------------------------------------------------------------------------------------------------------

def test_quiz_answer_cycle_and_error_codes(api, bankc, conn):
    sid = student(api)
    quiz = start(api, sid, bankc.cid, n=3)
    assert quiz["kind"] == "quiz" and quiz["taxonomy_version"] == 1 and len(quiz["questions"]) == 3
    for q in quiz["questions"]:
        assert q["verification_level"] >= 2
        assert set(q) == {"attempt_id", "question_id", "type", "stem", "options", "concept_names", "difficulty",
                          "verification_level", "prerequisite_check", "for_concept", "answered", "sources"}  # no key, no explanation
        assert q["sources"] and all(c["excerpt"] == "" and c["filename"] for c in q["sources"])   # where, not what
        assert q["answered"] is False
    qs = quiz["questions"]
    a0 = qs[0]["attempt_id"]
    g = api.post(f"/attempts/{a0}", json=body_for(conn, a0, True))
    assert g.status_code == 200 and g.json()["score"] == 1.0 and g.json()["citations"] and g.json()["assessment_done"] is False
    assert api.post(f"/attempts/{a0}", json=body_for(conn, a0, True)).status_code == 409           # final
    assert api.post("/attempts/999999", json={"choice": 0}).status_code == 404
    a1 = qs[1]["attempt_id"]
    assert api.post(f"/attempts/{a1}", json={}).status_code == 422
    assert api.post(f"/attempts/{a1}", json={"choice": 99}).status_code == 422
    assert api.post(f"/attempts/{a1}", json={"value": "abc"}).status_code == 422
    last = None
    for q in qs[1:]:
        last = api.post(f"/attempts/{q['attempt_id']}", json=body_for(conn, q["attempt_id"], False)).json()
    assert last["assessment_done"] is True
    # errors on creation
    assert api.post("/assessments", json={"student_id": 999999, "course_id": bankc.cid, "kind": "quiz", "n": 2}).status_code == 404
    assert api.post("/assessments", json={"student_id": sid, "course_id": 999999, "kind": "quiz", "n": 2}).status_code == 404
    assert api.post("/assessments", json={"student_id": sid, "course_id": bankc.cid, "kind": "microcheck", "n": 1}).status_code == 422
    assert api.post("/assessments", json={"student_id": sid, "course_id": bankc.cid, "kind": "quiz", "n": 0}).status_code == 422
    assert api.post("/assessments", json={"student_id": sid, "course_id": bankc.cid, "kind": "quiz", "n": 2, "scope": {"concept_ids": [1]}}).status_code == 422
    for bad in ({"concept_ids": "x"}, {"topic_ids": [True]}, {"bogus": [1]}, {"source_ids": [1.5]}):
        assert api.post("/assessments", json={"student_id": sid, "course_id": bankc.cid, "kind": "quiz", "n": 2, "scope": bad}).status_code == 422
    assert api.post(f"/attempts/{a1}", content='{"value": NaN}', headers={"content-type": "application/json"}).status_code == 422
    assert api.get("/assessments/999999/report").status_code == 404
    # another user sees neither the assessment nor its attempts
    assert api.get(f"/assessments/{quiz['id']}/report").status_code == 200
    other = student(api, "Other")
    assert api.get(f"/assessments/{quiz['id']}/report").status_code == 404
    assert api.post(f"/attempts/{a1}", json=body_for(conn, a1, True)).status_code == 404
    assert api.post("/assessments", json={"student_id": sid, "course_id": bankc.cid, "kind": "quiz", "n": 2}).status_code == 404
    api.act_as(sid)
    assert other != sid
    conn.execute("INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (%s, 'ready', 'archived', 't')", (bankc.cid,))
    conn.commit()
    assert api.post("/assessments", json={"student_id": sid, "course_id": bankc.cid, "kind": "quiz", "n": 2}).status_code == 409


def test_course_is_ready_for_practice_as_soon_as_its_map_is_active(stack, seed, conn):
    """No bank stage: right after activation a quiz can be asked for; its questions are queued, chat has no
    micro-check yet (micro-checks only use the verified bank), and a course still mapping cannot assess."""
    from test_taxonomy import TERMS, TEXTS, TRUTH

    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    cid, _, _ = seed(TEXTS)
    sid = new_student(conn)
    while conn.execute("SELECT 1 FROM jobs WHERE course_id = %s AND kind = 'ingest_source' AND status = 'queued'", (cid,)).fetchone():
        stack.pipeline.run_once()
        conn.commit()
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "building_taxonomy"
    with TestClient(create_app(stack.settings, stack.factory)) as c:
        c.act_as(sid)
        assert c.post("/assessments", json={"student_id": sid, "course_id": cid, "kind": "quiz",
                                            "counts": {"mcq": 2}}).status_code == 409
        for kind in ("build_taxonomy", "activate_taxonomy"):
            while conn.execute("SELECT 1 FROM jobs WHERE course_id = %s AND kind = %s AND status = 'queued'", (cid, kind)).fetchone():
                stack.pipeline.run_once()
                conn.commit()
        assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
        assert c.get(f"/courses/{cid}").json()["practice_ready"] is True
        r = c.post("/assessments", json={"student_id": sid, "course_id": cid, "kind": "quiz", "counts": {"mcq": 2}})
        assert r.status_code == 201, r.text
        assert r.json()["questions"] == [] and r.json()["generation"]["status"] == "writing"
        ans = c.post("/chat", json={"course_id": cid, "message": "What is gradient descent?", "student_id": sid}).json()
        assert not ans["refused"] and ans["micro_check"] is None                # no verified question yet


def test_grading_failure_returns_503_and_records_nothing(api, bankc, conn):
    sid = student(api)
    # short answers are no longer written, but older banks hold them and they are still graded
    at = make_attempt(conn, sid, bankc.cid, first_question(conn, bankc.cid, "overfitting", "short"))
    conn.commit()
    bankc.chat.marks_hook = lambda points, answer, hits: []
    r = api.post(f"/attempts/{at}", json={"text": "an answer"})
    assert r.status_code == 503 and "nothing was recorded" in r.json()["detail"]
    assert conn.execute("SELECT score FROM attempts WHERE id = %s", (at,)).fetchone()["score"] is None
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0
    bankc.chat.marks_hook = None
    assert api.post(f"/attempts/{at}", json={"text": "an answer"}).status_code == 200


# --- misconception -> mastery -> report ---------------------------------------------------------------------------------------------------------

def test_distractor_lowers_mastery_and_shows_up_in_the_report_and_repeats_are_flagged(api, bankc, conn):
    sid = student(api)
    gd = concept_id(conn, bankc.cid, "gradient descent")
    before = mastery(api, bankc.cid, sid)["gradient descent"]
    assert before is None                                                        # never practiced
    q = start(api, sid, bankc.cid, n=1, scope={"concept_ids": [gd]}, types=["mcq"])
    at = q["questions"][0]["attempt_id"]
    row = conn.execute("SELECT q.options FROM attempts a JOIN questions q ON q.id = a.question_id WHERE a.id = %s", (at,)).fetchone()
    pick = next(i for i, o in enumerate(row["options"]) if o["misconception_id"])
    desc = conn.execute("SELECT description FROM misconceptions WHERE id = %s", (row["options"][pick]["misconception_id"],)).fetchone()["description"]
    g = api.post(f"/attempts/{at}", json={"choice": pick}).json()
    assert g["score"] == 0.0 and g["misconception"] == desc and g["mastery_after"][0]["mastery"] < 0.5
    assert mastery(api, bankc.cid, sid)["gradient descent"] == pytest.approx(g["mastery_after"][0]["mastery"])
    rep = api.get(f"/assessments/{q['id']}/report").json()
    assert rep["score"] == 0.0 and rep["answered"] == rep["total"] == 1 and rep["taxonomy_version"] == 1
    assert [m["description"] for m in rep["misconceptions"]] == [desc] and rep["misconceptions"][0]["concept"] == "gradient descent"
    assert rep["misconceptions"][0]["evidence_attempt_ids"] == [at] and rep["misconceptions"][0]["repeated"] is False
    weak = {w["name"]: w for w in rep["weak_topics"]}
    assert weak["gradient descent"]["mastery"] < 0.5 and 0 < weak["gradient descent"]["confidence"] < 1
    assert rep["items"][0]["verification_level"] >= 2 and rep["items"][0]["concepts"] == ["gradient descent"]

    # the same misconception, on another question of the concept, in a later assessment: repeated, both attempts are evidence
    q2 = start(api, sid, bankc.cid, n=1, scope={"concept_ids": [gd]}, types=["mcq"])
    at2 = q2["questions"][0]["attempt_id"]
    assert at2 != at
    row2 = conn.execute("SELECT q.options FROM attempts a JOIN questions q ON q.id = a.question_id WHERE a.id = %s", (at2,)).fetchone()
    same = next(i for i, o in enumerate(row2["options"]) if o["misconception_id"] == row["options"][pick]["misconception_id"]) \
        if any(o["misconception_id"] == row["options"][pick]["misconception_id"] for o in row2["options"]) else None
    if same is None:                                                             # the fake names a distinct idea per question: make them the same one
        conn.execute("UPDATE questions SET options = %s WHERE id = (SELECT question_id FROM attempts WHERE id = %s)",
                     (__import__("json").dumps([{**o, "misconception_id": row["options"][pick]["misconception_id"] if i == 1 else o["misconception_id"]}
                                                for i, o in enumerate(row2["options"])]), at2))
        conn.commit()
        same = 1
    api.post(f"/attempts/{at2}", json={"choice": same})
    rep2 = api.get(f"/assessments/{q2['id']}/report").json()
    assert rep2["misconceptions"][0]["repeated"] is True and rep2["misconceptions"][0]["evidence_attempt_ids"] == [at, at2]
    assert learner.replay_mismatches(conn, sid) == []


def test_report_next_concepts_name_a_prerequisite_with_a_code_built_reason(api, bankc, conn):
    sid = student(api)
    lr = concept_id(conn, bankc.cid, "learning rate")
    from conftest import set_theta
    set_theta(conn, sid, bankc.cid, "learning rate", -1.0)
    set_theta(conn, sid, bankc.cid, "gradient descent", -0.8)
    set_theta(conn, sid, bankc.cid, "loss function", 2.0)
    conn.commit()
    q = start(api, sid, bankc.cid, n=1, scope={"concept_ids": [lr]})
    assert q["questions"][0]["prerequisite_check"] is True and q["questions"][0]["for_concept"] == "learning rate"
    assert q["questions"][0]["concept_names"] == ["gradient descent"]
    at = q["questions"][0]["attempt_id"]
    api.post(f"/attempts/{at}", json=body_for(conn, at, True))
    rep = api.get(f"/assessments/{q['id']}/report").json()
    assert len(rep["next_concepts"]) == 3
    assert rep["items"][0]["prerequisite_check"] is True
    top = rep["next_concepts"][0]
    assert top["reason"].startswith("prerequisite of learning rate, mastery ")
    assert [w["mastery"] for w in rep["weak_topics"]] == sorted(w["mastery"] for w in rep["weak_topics"])


# --- micro-check in the tutor ------------------------------------------------------------------------------------------------------------------

def test_chat_answer_carries_a_micro_check_and_records_exposure(api, bankc, conn):
    sid = student(api)
    r = api.post("/chat", json={"course_id": bankc.cid, "student_id": sid, "message": "What is gradient descent?"})
    ans = r.json()
    assert not ans["refused"] and ans["micro_check"] is not None
    mc = ans["micro_check"]
    assert mc["concept_names"] == ["gradient descent"] and mc["verification_level"] >= 2 and mc["prerequisite_check"] is False
    a = conn.execute("SELECT a.*, s.kind FROM attempts a JOIN assessments s ON s.id = a.assessment_id WHERE a.id = %s", (mc["attempt_id"],)).fetchone()
    assert a["kind"] == "microcheck" and a["student_id"] == sid and a["score"] is None
    gd = concept_id(conn, bankc.cid, "gradient descent")
    st = learner.load_states(conn, sid, [gd])[gd]
    assert st.exposure >= 1 and st.n == 0 and st.theta == 0.0 and st.var == 1.0         # passive: exposure only
    kinds = [e["kind"] for e in conn.execute("SELECT kind FROM learner_events WHERE student_id = %s AND concept_id = %s ORDER BY id", (sid, gd))]
    assert kinds[0] == "prior" and set(kinds[1:]) == {"passive"}
    # answering the micro-check is a normal observation
    g = api.post(f"/attempts/{mc['attempt_id']}", json=body_for(conn, mc["attempt_id"], True)).json()
    assert g["score"] == 1.0 and g["assessment_done"] is True
    st = learner.load_states(conn, sid, [gd])[gd]
    assert st.n == 1 and st.theta > 0 and st.exposure >= 1
    assert "observation" in [e["kind"] for e in conn.execute("SELECT kind FROM learner_events WHERE student_id = %s ORDER BY id", (sid,))]
    assert learner.replay_mismatches(conn, sid) == []


def test_chat_does_not_generate_optional_questions_when_verified_bank_is_empty(api, bankc, conn, monkeypatch):
    from app.assessment import bank

    conn.execute("UPDATE questions SET status = 'retired' WHERE course_id = %s", (bankc.cid,))
    conn.commit()

    def unexpected(*args, **kwargs):
        raise AssertionError("an optional micro-check must not add generation to chat latency")

    monkeypatch.setattr(bank, "generate_one", unexpected)
    result = api.post("/chat", json={"course_id": bankc.cid, "message": "What is gradient descent?"})
    assert result.status_code == 200 and result.json()["citations"]
    assert result.json()["micro_check"] is None
    saved = conn.execute("SELECT latency_ms FROM answers WHERE id = %s", (result.json()["answer_id"],)).fetchone()
    assert saved["latency_ms"] is not None and saved["latency_ms"] >= 0


def test_refused_answer_has_no_micro_check_and_no_learner_event(api, bankc, conn):
    sid = student(api)
    ans = api.post("/chat", json={"course_id": bankc.cid, "student_id": sid, "message": "Who won the 1966 FIFA World Cup?"}).json()
    assert ans["refused"] and ans["micro_check"] is None
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0


def test_saved_feedback_restores_without_regrading_or_exposing_unanswered_keys(api, bankc, conn):
    sid = student(api)
    question = start(api, sid, bankc.cid, n=1, types=["mcq"])["questions"][0]
    attempt = question["attempt_id"]
    assert api.get(f"/attempts/{attempt}/feedback").json() == {"graded": None, "response": None}
    response = body_for(conn, attempt, True)
    sent = api.post(f"/attempts/{attempt}", json=response).json()
    events = conn.execute("SELECT count(*) AS n FROM learner_events").fetchone()["n"]
    for _ in range(2):
        restored = api.get(f"/attempts/{attempt}/feedback")
        assert restored.status_code == 200
        assert restored.json() == {"graded": sent, "response": response}
    assert conn.execute("SELECT count(*) AS n FROM learner_events").fetchone()["n"] == events
    # Existing attempts without the new snapshot still restore their stored score and cited feedback.
    conn.execute("UPDATE attempts SET feedback = feedback - 'graded' WHERE id = %s", (attempt,))
    conn.commit()
    old = api.get(f"/attempts/{attempt}/feedback").json()["graded"]
    assert old["score"] == sent["score"] and old["correct_answer"] == sent["correct_answer"] and old["citations"]
    api.act_as(name="Other account")
    assert api.get(f"/attempts/{attempt}/feedback").status_code == 404


def test_outside_claims_never_reach_the_learner_model(bankc, conn, make_settings):
    """With outside knowledge on, an answer that also carries an outside claim still only counts units cited by source claims."""
    s = bankc.settings.model_copy(update={"allow_outside_knowledge": True})
    from app.llm import Models
    m = Models(s, bankc.pool, chat=bankc.chat, embedder=bankc.embedder, reranker=bankc.reranker)
    bankc.chat.answer_hook = lambda q, passages, claims: [*claims, {"text": "Learning rate is also called the step length in some books.",
                                                                      "citation_ids": [], "kind": "outside"}]
    sid = new_student(conn)
    from app import tutor
    ans = tutor.chat_turn(conn, m, s, bankc.cid, "What is gradient descent?", {}, sid)
    conn.commit()
    assert any(c.kind == "outside" for c in ans.claims)
    passive = {r["concept_id"] for r in conn.execute("SELECT concept_id FROM learner_events WHERE student_id = %s AND kind = 'passive'", (sid,))}
    tagged = {r["concept_id"] for r in conn.execute("SELECT concept_id FROM unit_concepts WHERE unit_id = ANY(%s) AND status = 'accepted'",
                                                    ([c.unit_id for c in ans.citations],))}
    assert passive == tagged and passive                                       # cited source units only; the outside claim adds nothing
    assert all(not c.citation_ids for c in ans.claims if c.kind == "outside")


# --- taxonomy versions do not mix -----------------------------------------------------------------------------------------------------------------------

def test_taxonomy_version_change_keeps_assessment_and_learner_records_apart(api, bankc, conn, seed):
    from conftest import pad
    sid = student(api)
    gd1 = concept_id(conn, bankc.cid, "gradient descent")
    q1 = start(api, sid, bankc.cid, n=3, scope={"concept_ids": [gd1]})
    a1 = q1["questions"][0]["attempt_id"]
    wrong = api.post(f"/attempts/{a1}", json=body_for(conn, a1, False)).json()
    assert wrong["score"] == 0.0
    old_row = conn.execute("SELECT * FROM student_concepts WHERE student_id = %s AND concept_id = %s", (sid, gd1)).fetchone()

    seed([pad("Regularization adds a penalty on large weights so that overfitting is reduced."),
          pad("Gradient descent repeats small steps downhill until the loss stops falling.")], course_id=bankc.cid)
    assert api.post(f"/courses/{bankc.cid}/rebuild-taxonomy").status_code == 409  # source arrival already queued the update
    run_pipeline(bankc)
    course = api.get(f"/courses/{bankc.cid}").json()
    assert course["state"] == "ready" and course["active_taxonomy_version"] == 2

    gd2 = concept_id(conn, bankc.cid, "gradient descent")
    assert gd2 != gd1
    carried = conn.execute("SELECT * FROM student_concepts WHERE student_id = %s AND concept_id = %s", (sid, gd2)).fetchone()
    assert carried["n_obs"] == old_row["n_obs"] == 1 and carried["theta"] == old_row["theta"]
    assert conn.execute("SELECT kind FROM learner_events WHERE student_id = %s AND concept_id = %s", (sid, gd2)).fetchone()["kind"] == "migration"

    q2 = start(api, sid, bankc.cid, n=3, scope={"concept_ids": [gd2]})
    assert q2["taxonomy_version"] == 2 and q2["id"] != q1["id"]
    versions = {r["id"]: r["taxonomy_version_id"] for r in conn.execute("SELECT id, taxonomy_version_id FROM assessments")}
    v1, v2 = versions[q1["id"]], versions[q2["id"]]
    assert v1 != v2
    a2 = q2["questions"][0]["attempt_id"]
    assert q2["questions"][0]["concept_names"] == ["gradient descent"]
    api.post(f"/attempts/{a2}", json=body_for(conn, a2, True))
    # the v2 answer moved the v2 row only; the v1 row is exactly as it was
    assert conn.execute("SELECT * FROM student_concepts WHERE student_id = %s AND concept_id = %s", (sid, gd1)).fetchone() == old_row
    after = conn.execute("SELECT * FROM student_concepts WHERE student_id = %s AND concept_id = %s", (sid, gd2)).fetchone()
    assert after["n_obs"] == 2 and after["theta"] != carried["theta"]
    ev2 = conn.execute("SELECT * FROM learner_events WHERE attempt_id = %s", (a2,)).fetchall()
    assert [e["concept_id"] for e in ev2] == [gd2]
    # every attempt's concept belongs to its own assessment's version; no v1 concept appears in a v2 report or the reverse
    for aid, version in versions.items():
        rows = conn.execute(
            """SELECT DISTINCT c.taxonomy_version_id FROM attempts a JOIN question_concepts qc ON qc.question_id = a.question_id
               JOIN concepts c ON c.id = qc.concept_id WHERE a.assessment_id = %s AND c.taxonomy_version_id = %s""", (aid, version)).fetchall()
        assert rows or not conn.execute("SELECT 1 FROM attempts WHERE assessment_id = %s", (aid,)).fetchone()
    r1, r2 = (api.get(f"/assessments/{i}/report").json() for i in (q1["id"], q2["id"]))
    assert r1["taxonomy_version"] == 1 and r2["taxonomy_version"] == 2
    ids1 = {w["concept_id"] for w in r1["weak_topics"]} | {n["concept_id"] for n in r1["next_concepts"]}
    ids2 = {w["concept_id"] for w in r2["weak_topics"]} | {n["concept_id"] for n in r2["next_concepts"]}
    in_v = lambda ids, v: all(conn.execute("SELECT taxonomy_version_id AS v FROM concepts WHERE id = %s", (i,)).fetchone()["v"] == v for i in ids)   # noqa: E731
    assert in_v(ids1, v1) and in_v(ids2, v2)
    # a question carried from v1 is served in v2 with the v2 concept, and a repeated v1 question is not served again
    seen_v1 = {r["question_id"] for r in conn.execute("SELECT question_id FROM attempts WHERE assessment_id = %s", (q1["id"],))}
    served_v2 = {r["question_id"] for r in conn.execute("SELECT question_id FROM attempts WHERE assessment_id = %s", (q2["id"],))}
    assert not (seen_v1 & served_v2 & {r["id"] for r in conn.execute("SELECT id FROM questions WHERE type <> 'numeric'")})
    assert learner.replay_mismatches(conn, sid) == []


def test_misconception_of_a_carried_question_resolves_to_the_new_versions_copy(api, bankc, conn, seed):
    from conftest import pad
    sid = student(api)
    gd1 = concept_id(conn, bankc.cid, "gradient descent")
    seed([pad("Regularization adds a penalty on large weights so that overfitting is reduced.")], course_id=bankc.cid)
    assert api.post(f"/courses/{bankc.cid}/rebuild-taxonomy").status_code == 409  # source arrival already queued the update
    run_pipeline(bankc)
    gd2 = concept_id(conn, bankc.cid, "gradient descent")
    carried = conn.execute(
        """SELECT q.id, q.taxonomy_version_id FROM questions q JOIN question_concepts qc ON qc.question_id = q.id
           WHERE qc.concept_id = %s AND q.taxonomy_version_id <> (SELECT taxonomy_version_id FROM concepts WHERE id = %s) AND q.type = 'mcq'
           AND q.status = 'verified' ORDER BY q.id LIMIT 1""", (gd2, gd2)).fetchone()
    assert carried is not None                                                   # carried from version 1, same/renamed concept
    conn.execute("UPDATE questions SET status = 'retired' WHERE status = 'verified' AND id <> %s AND id IN"
                 " (SELECT question_id FROM question_concepts WHERE concept_id = %s)", (carried["id"], gd2))
    conn.commit()
    q = start(api, sid, bankc.cid, n=1, scope={"concept_ids": [gd2]}, types=["mcq"])
    at = q["questions"][0]["attempt_id"]
    assert conn.execute("SELECT question_id FROM attempts WHERE id = %s", (at,)).fetchone()["question_id"] == carried["id"]
    opts = conn.execute("SELECT options FROM questions WHERE id = %s", (carried["id"],)).fetchone()["options"]
    pick = next(i for i, o in enumerate(opts) if o["misconception_id"])
    g = api.post(f"/attempts/{at}", json={"choice": pick}).json()
    recorded = conn.execute("SELECT m.*, c.taxonomy_version_id AS v FROM attempts a JOIN misconceptions m ON m.id = a.misconception_id"
                            " JOIN concepts c ON c.id = m.concept_id WHERE a.id = %s", (at,)).fetchone()
    assert recorded["migrated_from_id"] == opts[pick]["misconception_id"] and recorded["concept_id"] == gd2 and g["misconception"]
    assert gd1 != gd2


# --- the whole demo on the gold course --------------------------------------------------------------------------------------------------------------------

def test_new_student_diagnostic_then_adaptive_quizzes_on_the_gold_course(stack, conn):
    """Upload -> ingest -> taxonomy -> ready -> starter bank -> a new student: diagnostic (from the starter bank),
    a quiz asking 2 single-correct, 2 multiple-select and 2 numeric questions (written by the generate_questions job)
    with a deliberate misconception, report, a second quiz with no repeated question, replay."""
    stack.chat.terms, stack.chat.prereq_truth = gold_terms()
    stack.settings.bank_starter_per_concept = 1
    with TestClient(create_app(stack.settings, stack.factory)) as api:
        cid = api.post("/courses", json={"name": "ML"}).json()["id"]
        upload(api, cid, stack.pdf)
        drain(stack.pipeline)
        got = api.get(f"/courses/{cid}").json()
        assert got["state"] == "ready" and got["bank"]["starter_ready"] and not got["bank"]["generating"]
        assert got["bank"]["covered"] > 0
        sid = student(api, "New student")

        # diagnostic
        diag = start(api, sid, cid, "diagnostic", n=10)
        assert len(diag["questions"]) == 1 and diag["questions"][0]["difficulty"] == "medium"
        asked, cur, steps = [], diag["questions"][0], 0
        while cur:
            assert cur["verification_level"] >= 2
            row = conn.execute("SELECT selection FROM attempts WHERE id = %s", (cur["attempt_id"],)).fetchone()
            asked.append(row["selection"]["concept_id"])
            steps += 1
            g = api.post(f"/attempts/{cur['attempt_id']}", json=body_for(conn, cur["attempt_id"], correct=steps % 3 != 0)).json()
            cur = g["next_question"]
        assert g["assessment_done"] and len(asked) == len(set(asked)) <= 10 and steps >= 5
        roots = {r["id"] for r in conn.execute("SELECT id FROM concepts WHERE kind = 'concept' AND id NOT IN (SELECT dst FROM prerequisites)")}
        assert asked[0] in roots
        assert conn.execute("SELECT finished_at FROM assessments WHERE id = %s", (diag["id"],)).fetchone()["finished_at"] is not None
        assert learner.replay_mismatches(conn, sid) == []

        def ask(counts):
            made = start(api, sid, cid, "quiz", counts=counts)
            assert made["generation"]["requested"] == {"mcq": 0, "msq": 0, "numeric": 0, **counts}
            drain(stack.pipeline)                                         # the generate_questions job
            done = api.get(f"/assessments/{made['id']}").json()
            assert done["generation"]["status"] == "done" and done["generation"]["missing"] == {"mcq": 0, "msq": 0, "numeric": 0}
            assert [q["attempt_id"] for q in done["questions"]][:len(made["questions"])] == [q["attempt_id"] for q in made["questions"]]
            return done

        # adaptive quiz with a deliberate misconception
        before = mastery(api, cid, sid)
        quiz = ask({"mcq": 2, "msq": 2, "numeric": 2})
        assert len(quiz["questions"]) == 6 and all(q["verification_level"] >= 2 for q in quiz["questions"])
        assert sorted(q["type"] for q in quiz["questions"]) == ["mcq", "mcq", "msq", "msq", "numeric", "numeric"]
        assert all(len(q["options"]) == 4 for q in quiz["questions"] if q["type"] in ("mcq", "msq"))
        mcq = next(q for q in quiz["questions"] if q["type"] == "mcq")
        opts = conn.execute("SELECT q.options FROM attempts a JOIN questions q ON q.id = a.question_id WHERE a.id = %s", (mcq["attempt_id"],)).fetchone()["options"]
        pick = next(i for i, o in enumerate(opts) if o["misconception_id"])
        concept = mcq["concept_names"][0]
        g = api.post(f"/attempts/{mcq['attempt_id']}", json={"choice": pick}).json()
        assert g["score"] == 0.0 and g["misconception"] and not g["assessment_done"]
        after = mastery(api, cid, sid)[concept]
        assert after < 0.5 and (before[concept] is None or after < before[concept])
        rest = [q for q in quiz["questions"] if q["attempt_id"] != mcq["attempt_id"]]
        for q in rest:
            g = api.post(f"/attempts/{q['attempt_id']}", json=body_for(conn, q["attempt_id"], correct=True)).json()
            assert g["score"] == 1.0
        assert g["assessment_done"]
        rep = api.get(f"/assessments/{quiz['id']}/report").json()
        assert g["misconception"] is None and rep["misconceptions"]
        assert rep["answered"] == 6 and len(rep["next_concepts"]) == 3 and all(n["reason"] for n in rep["next_concepts"])

        # a second quiz repeats no question
        first = conn.execute("SELECT a.question_id, q.signature, q.type, a.params FROM attempts a JOIN questions q ON q.id = a.question_id"
                             " WHERE a.student_id = %s", (sid,)).fetchall()
        quiz2 = ask({"mcq": 2, "msq": 2, "numeric": 2})
        second = conn.execute("SELECT a.question_id, q.signature, q.type, a.params FROM attempts a JOIN questions q ON q.id = a.question_id"
                              " WHERE a.assessment_id = %s", (quiz2["id"],)).fetchall()
        assert len(second) == 6
        old_sigs = {r["signature"] for r in first if r["type"] != "numeric"}
        assert not any(r["signature"] in old_sigs for r in second if r["type"] != "numeric")
        assert not ({r["question_id"] for r in first if r["type"] != "numeric"} & {r["question_id"] for r in second})
        for r in second:                                                               # numeric: same question allowed, new parameters
            if r["type"] == "numeric":
                assert all(r["params"] != o["params"] for o in first if o["question_id"] == r["question_id"])
        assert learner.replay_mismatches(conn, sid) == []
        assert {r["kind"] for r in conn.execute("SELECT DISTINCT kind FROM learner_events WHERE student_id = %s", (sid,))} >= {"prior", "observation"}
