import pytest
from fastapi.testclient import TestClient

from study.config import Settings
from study.main import create_app
from study.schemas import (
    Caption,
    Draft,
    ExplainerScript,
    Grade,
    Question,
    RewrittenQuery,
    Solve,
    Sufficiency,
    Tags,
    Verdict,
)


class FakeModels:
    """Deterministic boundary fixture, never used in production or quality evaluation."""

    roles = {"generator": "family-a", "verifier": "family-b", "vision": "vision", "embedding": "embed"}

    def __init__(self, settings=None):
        self.settings = settings or Settings(_env_file=None, vector_backend="memory", reranker_enabled=False)
        self.reject = False
        self.bad_citation = False
        self.calls = []
        self.counter = 0

    def health(self):
        return {"reachable": True, "roles": {r: {"model": m, "ready": True} for r, m in self.roles.items()}}

    def embed(self, texts):
        return [[1.0, float("force" in t.casefold()), 0.25] for t in texts]

    def structured(self, role, schema, instruction, context, images=()):
        self.calls.append((role, schema, context))
        if schema is Caption:
            return Caption(text="Force equals mass times acceleration.")
        if schema is Tags:
            return Tags(
                concepts=[
                    {
                        "name": "Force",
                        "topic": "Mechanics",
                        "definition": "Force equals mass times acceleration.",
                        "prerequisites": [],
                    }
                ]
            )
        if schema is Sufficiency:
            return Sufficiency(
                coverage="none" if "pizza" in context["question"] else "full",
                reason="Fixture evidence gate",
                evidence_ids=[u["id"] for u in context["evidence"]],
            )
        if schema is RewrittenQuery:
            return RewrittenQuery(query=context["message"])
        if schema is ExplainerScript:
            return ExplainerScript(
                title="Force and motion",
                lines=["Force changes motion.", "Mass times acceleration gives the force."],
            )
        if schema is Draft:
            if "pizza" in context["query"]:
                return Draft(answerable=False)
            return Draft(
                answerable=True,
                segments=[
                    {
                        "text": "Force equals mass times acceleration.",
                        "citations": ["not-retrieved" if self.bad_citation else context["evidence"][0]["id"]],
                    }
                ],
                example={
                    "text": "For a 2 kg mass accelerating at 3 m/s², F = ma gives 6 N.",
                    "citations": [context["evidence"][0]["id"]],
                },
            )
        if schema is Verdict:
            return Verdict(supported=not self.reject, reason="Fixture verdict")
        if schema is Solve:
            assert "answer" not in context and "rationale" not in context
            return Solve(answer="A", unambiguous=True, supported=True, reason="Fixture solution")
        if schema is Grade:
            return Grade(score=1, feedback="Matches the rubric.")
        if schema is Question:
            self.counter += 1
            return Question(
                type="mcq",
                stem=f"Which relationship defines force? {self.counter}",
                options=[
                    {"id": "A", "text": "Mass times acceleration"},
                    {
                        "id": "B",
                        "text": "Mass divided by acceleration",
                        "misconception": "Division instead of multiplication",
                    },
                ],
                answer="A",
                rationale="F = ma.",
                concept_id=context["concept_id"],
                source_unit_ids=[context["evidence"][0]["id"]],
                difficulty=0.4,
            )
        raise AssertionError(schema)


@pytest.fixture
def app_context(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        database_url=f"sqlite:///{tmp_path}/test.db",
        queue_mode="inline",
        vector_backend="memory",
        reranker_enabled=False,
    )
    models = FakeModels(settings)
    app = create_app(settings, models)
    with TestClient(app) as client:
        course = client.post("/api/courses", json={"title": "Mechanics"}).json()["id"]
        yield client, app.state.db, models, course, settings
