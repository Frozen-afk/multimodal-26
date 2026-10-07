from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PageLocator(Schema):
    type: Literal["page"] = "page"
    source_id: str
    page: int = Field(ge=1)
    bbox: tuple[float, float, float, float]
    width: float = Field(gt=0)
    height: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        x0, y0, x1, y1 = self.bbox
        if not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
            raise ValueError("bbox must lie inside the page")
        return self


class VideoLocator(Schema):
    type: Literal["video"] = "video"
    source_id: str
    t0: float = Field(ge=0)
    t1: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.t1 <= self.t0:
            raise ValueError("end must follow start")
        return self


Locator = Annotated[PageLocator | VideoLocator, Field(discriminator="type")]


class Unit(Schema):
    id: str
    source_id: str
    text: str = Field(min_length=1)
    locator: Locator
    modality: Literal["text", "figure", "slide", "transcript"]
    image: str | None = None
    concepts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def source_matches(self):
        if self.locator.source_id != self.source_id:
            raise ValueError("locator source mismatch")
        return self


class ConceptTag(Schema):
    name: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=120)
    definition: str = Field(max_length=1500)
    prerequisites: list[str] = Field(default_factory=list, max_length=5)


class Tags(Schema):
    concepts: list[ConceptTag] = Field(max_length=6)


class Caption(Schema):
    text: str = Field(min_length=1, max_length=8000)


class Segment(Schema):
    text: str = Field(min_length=1, max_length=500)
    citations: list[str] = Field(default_factory=list, max_length=10)


class Draft(Schema):
    answerable: bool
    segments: list[Segment] = Field(default_factory=list, max_length=3)
    example: Segment | None = None


class Verdict(Schema):
    supported: bool
    reason: str


class ChatRequest(Schema):
    course_id: str
    learner_id: str = "local"
    message: str = Field(min_length=1, max_length=4000)
    mode: Literal["ask", "explain", "guided", "teach_back"] = "ask"
    concept_id: str | None = None
    event_id: str | None = Field(default=None, min_length=8, max_length=100)


class ExplainerRequest(Schema):
    text: str = Field(min_length=20, max_length=4000)


class ExplainerScript(Schema):
    title: str = Field(min_length=1, max_length=100)
    lines: list[Annotated[str, Field(min_length=1, max_length=240)]] = Field(min_length=2, max_length=6)


class Option(Schema):
    id: str = Field(min_length=1, max_length=10)
    text: str = Field(min_length=1, max_length=1000)
    misconception: str = Field(default="", max_length=1000)


class Question(Schema):
    type: Literal["mcq", "short", "numeric"]
    stem: str = Field(min_length=1, max_length=4000)
    options: list[Option] = Field(default_factory=list, max_length=6)
    answer: str = Field(min_length=1, max_length=4000)
    rubric: list[str] = Field(default_factory=list, max_length=8)
    rationale: str = Field(min_length=1, max_length=4000)
    concept_id: str
    source_unit_ids: list[str] = Field(min_length=1, max_length=8)
    difficulty: float = Field(ge=0, le=1)
    tolerance: float = Field(default=0, ge=0, le=1e6)
    unit: str = Field(default="", max_length=50)
    expression: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def valid_key(self):
        import math

        if self.type == "mcq":
            ids = [o.id for o in self.options]
            if len(ids) < 2 or len(ids) != len(set(ids)) or self.answer not in ids:
                raise ValueError("MCQ needs distinct options and one valid answer ID")
            if len({o.text.casefold() for o in self.options}) != len(ids):
                raise ValueError("duplicate option text")
        elif self.options:
            raise ValueError("only MCQ has options")
        if self.type == "numeric" and not math.isfinite(float(self.answer)):
            raise ValueError("numeric answer must be finite")
        if self.type == "short" and not self.rubric:
            raise ValueError("short answer needs a rubric")
        return self


class Solve(Schema):
    answer: str
    unambiguous: bool
    supported: bool
    reason: str


class Grade(Schema):
    score: float = Field(ge=0, le=1)
    feedback: str = Field(min_length=1, max_length=4000)
    misconception: str = Field(default="", max_length=1000)


class AssessmentRequest(Schema):
    course_id: str
    learner_id: str = "local"
    kind: Literal["adaptive", "mock", "diagnostic"] = "adaptive"
    count: int = Field(default=5, ge=1, le=30)
    types: list[Literal["mcq", "short", "numeric"]] = Field(default=["mcq"], min_length=1)
    concept_ids: list[str] = Field(default_factory=list)


class AnswerRequest(Schema):
    question_id: str
    response: str = Field(min_length=1, max_length=5000)
    unit: str = Field(default="", max_length=50)
    event_id: str = Field(min_length=8, max_length=100)


class Intake(Schema):
    course_id: str
    learner_id: str = "local"
    goal: str = Field(default="Understand the course", max_length=1000)
    self_rating: float = Field(default=0.3, ge=0, le=1)
    language: str = Field(default="English", max_length=80)


class RewrittenQuery(Schema):
    """Self-contained retrieval query derived from conversation history."""
    query: str = Field(min_length=1, max_length=4000)
    needs_retrieval: bool = True


class ConceptMergeDecision(Schema):
    """Whether two concept names refer to the same concept."""
    same_concept: bool
    reason: str = Field(min_length=1, max_length=500)


class Sufficiency(Schema):
    coverage: Literal["full", "partial", "none"]
    reason: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=20)
