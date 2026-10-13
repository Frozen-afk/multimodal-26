"""The source walkthrough uses the real schema and the same grounding as tutoring."""

import pytest
from app import agent_bot
from app.main import create_app
from app.models import AgentFastQARequest, AgentStoryboardRequest
from fastapi import HTTPException
from fastapi.testclient import TestClient


def test_walkthrough_uses_real_indexed_units_and_citations(bankc, conn):
    result = agent_bot.generate_storyboard(conn, bankc.models, bankc.settings, bankc.cid, AgentStoryboardRequest())
    assert result.scenes
    for scene in result.scenes:
        citation = scene.visual.citation
        assert citation and citation.source_id
        assert scene.narration == citation.excerpt
        assert scene.visual.badge in ("Course source excerpt", "AI-described source region")
        assert "Mastered" not in scene.narration


def test_no_material_has_no_fabricated_fallback(stack, course, conn):
    with pytest.raises(HTTPException) as err:
        agent_bot.generate_storyboard(conn, stack.models, stack.settings, course["id"], AgentStoryboardRequest())
    assert err.value.status_code == 409


def test_retired_sources_are_excluded(bankc, conn):
    conn.execute("UPDATE sources SET state = 'retired', retired_at = now() WHERE course_id = %s", (bankc.cid,))
    with pytest.raises(HTTPException):
        agent_bot.generate_storyboard(conn, bankc.models, bankc.settings, bankc.cid, AgentStoryboardRequest())


def test_unknown_source_and_topic_do_not_show_other_content(bankc, conn):
    for req in (AgentStoryboardRequest(source_id=999999), AgentStoryboardRequest(topic_id=999999)):
        with pytest.raises(HTTPException):
            agent_bot.generate_storyboard(conn, bankc.models, bankc.settings, bankc.cid, req)


def test_followup_returns_verified_claims_without_learner_updates(bankc, conn):
    result = agent_bot.fast_qa(conn, bankc.models, bankc.settings,
                             AgentFastQARequest(course_id=bankc.cid, question="What is gradient descent?"))
    assert result.answer and result.citations and not result.refused
    assert conn.execute("SELECT count(*) AS n FROM learner_events").fetchone()["n"] == 0
    assert conn.execute("SELECT count(*) AS n FROM verifications WHERE target_kind = 'answer_claims' AND passed").fetchone()["n"] > 0


def test_mismatched_course_and_foreign_passage_rejected(bankc):
    with TestClient(create_app(bankc.settings, bankc.factory)) as client:
        client.act_as()
        path = f"/courses/{bankc.cid}/agent/fast-qa"
        assert client.post(path, json={"course_id": 999999, "question": "Explain"}).status_code == 422
        assert client.post(path, json={"course_id": bankc.cid, "unit_id": 999999, "question": "Explain"}).status_code == 404
        assert client.post(f"/courses/{bankc.cid}/agent/storyboard", json={}).status_code == 200
