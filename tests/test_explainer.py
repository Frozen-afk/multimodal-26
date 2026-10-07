"""Pip is a separate text-to-explanation flow, independent of course citations."""

from study.schemas import ExplainerScript, Verdict


def test_explainer_generates_script_without_course_or_citations(app_context):
    client, _, models, _, _ = app_context
    page = client.get("/explainer")
    assert page.status_code == 200
    assert 'id="pip-form"' in page.text
    assert 'id="pip-caption"' in page.text

    text = "Force equals mass times acceleration. An applied force can change an object's motion."
    response = client.post("/api/explainer/script", json={"text": text})
    assert response.status_code == 200, response.text
    assert response.json() == {
        "title": "Force and motion",
        "lines": ["Force changes motion.", "Mass times acceleration gives the force."],
    }
    assert models.calls[-2] == ("generator", ExplainerScript, {"text": text})
    role, schema, context = models.calls[-1]
    assert (role, schema) == ("verifier", Verdict)
    assert context["text"] == text
    assert context["lines"] == response.json()["lines"]
    assert client.post("/api/explainer/script", json={"text": "too short"}).status_code == 422


def test_explainer_rejects_unsupported_script(app_context):
    client, _, models, _, _ = app_context
    models.reject = True
    response = client.post(
        "/api/explainer/script",
        json={"text": "Force equals mass times acceleration. This is the complete source passage."},
    )
    assert response.status_code == 503
    assert "could not verify" in response.json()["detail"]
