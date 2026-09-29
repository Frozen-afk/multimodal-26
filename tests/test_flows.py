import pymupdf as fitz
import pytest
from pydantic import ValidationError

from study.assessment import generate_bank
from study.learner import bkt_update
from study.schemas import PageLocator, Question, VideoLocator


def ingest_pdf(client, course):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Force equals mass times acceleration. F = ma.")
    data = doc.tobytes()
    doc.close()
    response = client.post(
        "/api/sources", data={"course_id": course}, files={"file": ("mechanics.pdf", data, "application/pdf")}
    )
    assert response.status_code == 200, response.text
    return response.json(), data


def test_pdf_citation_refusal_and_mastery_unchanged(app_context):
    client, db, models, course, settings = app_context
    source, pdf = ingest_pdf(client, course)
    sources = client.get(f"/api/courses/{course}/sources").json()
    assert sources[0]["status"] == "ready"
    assert sources[0]["unit_count"] >= 2
    duplicate = client.post("/api/sources", data={"course_id": course}, files={"file": ("copy.pdf", pdf)})
    assert duplicate.json()["id"] == source["id"]
    before = client.get(f"/api/courses/{course}/dashboard").json()
    result = client.post("/api/chat", json={"course_id": course, "message": "What is force?"}).json()
    assert not result["declined"]
    cite = result["segments"][0]["citations"][0]
    assert cite["locator"]["page"] == 1
    assert client.get(cite["url"]).status_code == 200
    assert client.get(f"/api/units/{cite['unit_id']}/asset").headers["content-type"] == "image/png"
    refusal = client.post("/api/chat", json={"course_id": course, "message": "How to make pizza?"}).json()
    assert refusal["declined"] and not refusal["segments"]
    after = client.get(f"/api/courses/{course}/dashboard").json()
    assert before == after


def test_unverified_and_unknown_citations_never_reach_client(app_context):
    client, db, models, course, settings = app_context
    ingest_pdf(client, course)
    for attr in ("reject", "bad_citation"):
        setattr(models, attr, True)
        result = client.post("/api/chat", json={"course_id": course, "message": "Explain force"}).json()
        assert result["declined"] and result["segments"] == []
        setattr(models, attr, False)


def test_assessment_answer_is_private_and_idempotent(app_context):
    client, db, models, course, settings = app_context
    ingest_pdf(client, course)
    assert len(generate_bank(db, models, course, [], ["mcq"], 1)) == 1
    response = client.post("/api/assessments", json={"course_id": course, "count": 1})
    assert response.status_code == 200, response.text
    ident = response.json()["id"]
    question = client.get(f"/api/assessments/{ident}/next").json()["question"]
    assert "answer" not in question and "rationale" not in question
    assert all("misconception" not in o for o in question["options"])
    assert client.get(f"/api/assessments/{ident}/next").json()["question"] == question
    data = {"question_id": question["id"], "response": "B", "event_id": "attempt-0001"}
    first = client.post(f"/api/assessments/{ident}/answer", json=data)
    repeat = client.post(f"/api/assessments/{ident}/answer", json=data)
    assert first.status_code == 200, first.text
    assert first.json() == repeat.json()
    assert first.json()["score"] == 0
    reused = client.post(f"/api/assessments/{ident}/answer", json={**data, "response": "A"})
    assert reused.status_code == 400
    state = client.get(f"/api/courses/{course}/dashboard").json()["concepts"][0]
    assert state["attempts"] == 1
    assert state["misconceptions"]
    report = client.get(f"/api/assessments/{ident}/report").json()
    assert report["status"] == "complete" and report["answered"] == 1
    assert client.get(f"/api/assessments/{ident}/next").json()["question"] is None
    assert client.post("/api/assessments", json={"course_id": course, "count": 1}).status_code == 400


def test_scope_isolation_and_empty_upload(app_context):
    client, db, models, course, settings = app_context
    ingest_pdf(client, course)
    other = client.post("/api/courses", json={"title": "Other"}).json()["id"]
    response = client.post("/api/chat", json={"course_id": other, "message": "Explain force"}).json()
    assert response["declined"]
    assert (
        client.post(
            "/api/sources", data={"course_id": course}, files={"file": ("empty.pdf", b"")}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/sources", data={"course_id": "missing"}, files={"file": ("x.pdf", b"x")}
        ).status_code
        == 404
    )
    assert client.get("/viewer/missing").status_code == 404


def test_failed_extraction_visible(app_context):
    client, db, models, course, settings = app_context
    response = client.post(
        "/api/sources", data={"course_id": course}, files={"file": ("bad.pdf", b"not a pdf")}
    )
    assert response.status_code == 200
    source = client.get(f"/api/courses/{course}/sources").json()[0]
    assert source["status"] == "failed" and source["error"]


@pytest.mark.parametrize("p", [0, 0.01, 0.3, 0.8, 1])
@pytest.mark.parametrize("correct", [False, True])
def test_bkt_bounds_and_zero_weight(p, correct):
    assert 0 <= bkt_update(p, correct) <= 1
    assert bkt_update(p, correct, weight=0) == p
    posterior = bkt_update(p, correct, learn=0)
    assert posterior >= p if correct else posterior <= p


def test_bkt_rejects_invalid_probabilities():
    for value in [-1, 1.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            bkt_update(value, True)
    with pytest.raises(ValueError):
        bkt_update(0.5, True, guess=0.9, slip=0.2)


def test_locator_and_numeric_validation():
    with pytest.raises(ValidationError):
        VideoLocator(source_id="x", t0=10, t1=5)
    with pytest.raises(ValidationError):
        PageLocator(source_id="x", page=0, bbox=(0, 0, 10, 10), width=100, height=100)
    with pytest.raises(ValidationError):
        PageLocator(source_id="x", page=1, bbox=(0, 0, 110, 10), width=100, height=100)
    with pytest.raises(ValidationError):
        Question(
            type="numeric",
            stem="x",
            answer="NaN",
            rationale="x",
            concept_id="x",
            source_unit_ids=["x"],
            difficulty=0.4,
        )


def test_graded_teachback_updates_once(app_context):
    client, db, models, course, settings = app_context
    ingest_pdf(client, course)
    concept = client.get(f"/api/courses/{course}/concepts").json()[0]["id"]
    request = {
        "course_id": course,
        "message": "Force is mass times acceleration.",
        "mode": "teach_back",
        "concept_id": concept,
        "event_id": "teachback-001",
    }
    first = client.post("/api/chat", json=request)
    assert first.status_code == 200, first.text
    assert first.json()["graded"]
    assert client.post("/api/chat", json=request).json() == first.json()
    dashboard = client.get(f"/api/courses/{course}/dashboard").json()
    assert dashboard["concepts"][0]["attempts"] == 1
    assert client.post("/api/chat", json={**request, "message": "changed"}).status_code == 400
    models.reject = True
    assert client.post("/api/chat", json={**request, "event_id": "teachback-002"}).status_code == 503
    assert client.get(f"/api/courses/{course}/dashboard").json()["concepts"][0]["attempts"] == 1


def test_numeric_and_short_grading(app_context):
    from study.assessment import grade_response

    client, db, models, course, settings = app_context
    q = Question(
        type="numeric",
        stem="A 2 kg mass accelerates at 3 m/s². Force?",
        answer="6",
        rationale="F = ma = 6 N.",
        concept_id="force",
        source_unit_ids=["unit"],
        difficulty=0.4,
        tolerance=0.01,
        unit="N",
    )
    assert grade_response(models, q, "6.005", "N").score == 1
    assert grade_response(models, q, "6", "kg").score == 0
    assert grade_response(models, q, "7", "N").score == 0
    with pytest.raises(ValueError):
        grade_response(models, q, "NaN", "N")
    short = q.model_copy(
        update={
            "type": "short",
            "answer": "Force is mass times acceleration",
            "rubric": ["States F = ma"],
            "unit": "",
        }
    )
    assert grade_response(models, short, "F = ma", "").score == 1


def test_prerequisite_cycles_and_selection():
    from study.graph import would_cycle
    from study.learner import selection_score

    assert would_cycle({("a", "b"), ("b", "c")}, "c", "a")
    assert not would_cycle({("a", "b")}, "b", "c")
    assert selection_score({"mastery": 0.2}, 0.2) < selection_score({"mastery": 0.8}, 0.8)


def test_end_session_releases_only_unseen_candidates(app_context):
    client, db, models, course, settings = app_context
    ingest_pdf(client, course)
    generate_bank(db, models, course, [], ["mcq"], 1)
    original = client.post("/api/assessments", json={"course_id": course, "count": 1}).json()["id"]
    # No item served: ending releases the candidate for a new session.
    assert client.post(f"/api/assessments/{original}/finish").json()["status"] == "ended"
    second = client.post("/api/assessments", json={"course_id": course, "count": 1}).json()["id"]
    client.get(f"/api/assessments/{second}/next")
    client.post(f"/api/assessments/{second}/finish")
    # An item that has been displayed must not reappear in another assessment.
    assert client.post("/api/assessments", json={"course_id": course, "count": 1}).status_code == 400
    assert client.get(f"/api/assessments/{second}/next").json()["question"] is None


def test_mixed_assessment_requires_type_coverage(app_context):
    client, db, models, course, settings = app_context
    ingest_pdf(client, course)
    generate_bank(db, models, course, [], ["mcq"], 1)
    response = client.post(
        "/api/assessments", json={"course_id": course, "count": 2, "types": ["mcq", "numeric"]}
    )
    assert response.status_code == 400
