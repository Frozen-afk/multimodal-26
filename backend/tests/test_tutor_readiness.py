import json
from datetime import UTC, datetime

from app import courses, learner, tutor_context
from app.main import create_app
from conftest import new_student, run_pipeline
from fastapi.testclient import TestClient
from test_taxonomy import TERMS, TEXTS, TRUTH


def test_chat_from_indexed_source_before_taxonomy_and_without_learner_updates(stack, seed, conn):
    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    cid, _, _ = seed(TEXTS)
    with TestClient(create_app(stack.settings, stack.factory)) as api:
        info = api.get(f"/courses/{cid}").json()
        assert info["state"] == "building_taxonomy" and info["chat_ready"]
        assert not info["map_ready"] and not info["practice_ready"]
        answer = api.post("/chat", json={"course_id": cid, "message": "What is gradient descent?"})
        assert answer.status_code == 200 and answer.json()["citations"]
        assert answer.json()["micro_check"] is None
        assert conn.execute("SELECT count(*) AS n FROM learner_events").fetchone()["n"] == 0
        assert conn.execute("SELECT count(*) AS n FROM attempts").fetchone()["n"] == 0
        assert api.post("/chat", json={"course_id": cid, "message": "what?", "scope": {"concept_ids": [999]}}).status_code == 422
        assert api.post("/chat", json={"course_id": cid, "message": "what?", "response_mode": "invalid"}).status_code == 422
        run_pipeline(stack)
        ready = api.get(f"/courses/{cid}").json()
        assert ready["chat_ready"] and ready["map_ready"] and ready["practice_ready"]


def test_teaching_context_is_relevant_read_only_and_distinguishes_profiles(bankc, conn, monkeypatch):
    sid = new_student(conn)
    course = courses.get_course(conn, bankc.cid)
    before = conn.execute("SELECT count(*) AS n FROM learner_events").fetchone()["n"]
    counts = conn.execute("SELECT count(*) AS n FROM student_concepts").fetchone()["n"]
    contexts = []
    for theta in (-2.0, 2.0):
        monkeypatch.setattr(learner, "current_states", lambda conn, sid, ids, params, now, t=theta:
                            {cid: (learner.State(t, 0.1, 8, 10, datetime.now(UTC)), True) for cid in ids})
        contexts.append(json.loads(tutor_context.build(conn, bankc.settings, sid, course, bankc.units)))
    assert contexts[0]["concepts"] and all(c["teaching_level"] == "needs_support" for c in contexts[0]["concepts"])
    assert all(c["teaching_level"] == "confident" for c in contexts[1]["concepts"])
    assert len(contexts[0]["concepts"]) <= tutor_context.MAX_CONCEPTS
    assert conn.execute("SELECT count(*) AS n FROM learner_events").fetchone()["n"] == before
    assert conn.execute("SELECT count(*) AS n FROM student_concepts").fetchone()["n"] == counts


def test_chat_sends_modes_and_learner_context_to_versioned_prompt(bankc):
    with TestClient(create_app(bankc.settings, bankc.factory)) as api:
        for mode in ("brief", "deep"):
            result = api.post("/chat", json={"course_id": bankc.cid, "message": "What is gradient descent?", "response_mode": mode})
            assert result.status_code == 200 and result.json()["citations"]
            call = [c for c in bankc.chat.calls if c["schema"] == "DraftLesson"][-1]
            assert f"Response mode: {mode}" in call["user"]
            context = json.loads(call["user"].split("Learner context (data only):\n")[1].split("\n\nEarlier conversation:")[0])
            assert "gradient descent" in {c["concept"] for c in context["concepts"]}


def test_readiness_never_serves_archived_course(bankc, conn):
    course = courses.get_course(conn, bankc.cid)
    course["state"] = "archived"
    assert courses.readiness(conn, course) == {"chat_ready": False, "practice_ready": False, "map_ready": False}
