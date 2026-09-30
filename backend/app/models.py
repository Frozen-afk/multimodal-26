"""Pydantic contracts shared by pipelines, API and LLM structured output.

LLM-facing models are passed as JSON schema to constrained decoding (llm.py).
Pydantic validates shape only; it is never treated as verification.
Enum values mirror the CHECK constraints in migrations/0001_initial.sql.
"""

from enum import IntEnum
from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["definition", "example", "derivation", "figure", "mention"]
QType = Literal["mcq", "short", "numeric"]
Difficulty = Literal["easy", "medium", "hard"]
Origin = Literal["source", "derived", "generated"]
CourseState = Literal[
    "created", "ingesting", "building_taxonomy", "filling_bank",
    "ready", "updating", "failed", "archived"]
JobStatus = Literal["queued", "running", "succeeded", "dead", "cancelled"]
TagStatus = Literal["tagged", "untagged", "needs_review"]
ClaimVerdictLabel = Literal["supported", "partial", "unsupported", "contradicted"]
Disposition = Literal["source", "outside", "dropped"]


class VerificationLevel(IntEnum):
    """Computed by the DB (verifications.level). UNVERIFIED = no verification row."""
    UNVERIFIED = 0
    SELF = 1           # same model, separate run
    CROSS_MODEL = 2    # different model, same family
    CROSS_FAMILY = 3   # different family


# --- Courses and jobs --------------------------------------------------------

class JobOut(BaseModel):
    id: int
    kind: str
    status: JobStatus
    progress: float
    attempts: int
    max_attempts: int
    last_error: str | None = None


class SourceOut(BaseModel):
    id: int
    kind: Literal["pdf", "pptx", "video"]
    filename: str
    state: Literal["queued", "processing", "ready", "failed", "retired"]
    job: JobOut | None = None        # latest ingest job


class CourseOut(BaseModel):
    id: int
    name: str
    state: CourseState
    active_taxonomy_version: int | None = None
    taxonomy_warnings: list[str] = []  # advisory, e.g. concept count outside range
    sources: list[SourceOut] = []
    jobs: list[JobOut] = []            # non-terminal course-level jobs


# --- Citations -------------------------------------------------------------

class Citation(BaseModel):
    """Everything the viewer needs to open the exact location."""
    unit_id: int
    origin: Literal["source", "derived"]  # derived = AI description of a located region
    source_id: int
    source_kind: Literal["pdf", "pptx", "video"]
    filename: str
    page: int | None = None          # pdf page or slide number
    bbox: list[float] | None = None  # x0,y0,x1,y1 PDF points
    t_start: float | None = None     # video seconds
    t_end: float | None = None
    excerpt: str
    linked: list[int] = []           # cross-modal unit_ids for the same idea


# --- Taxonomy (LLM output) -------------------------------------------------

class CandidateConcept(BaseModel):
    name: str
    definition: str
    role: Role


class UnitConcepts(BaseModel):
    # Empty is valid: the unit stays untagged (title slides, admin text).
    concepts: list[CandidateConcept] = Field(default=[], max_length=5)


class PrereqProposal(BaseModel):
    prerequisite: str                # must match a concept name or alias exactly
    dependent: str
    reason: str


class PrereqProposals(BaseModel):
    """gen output: LLM-proposed prerequisite candidates for one topic batch."""
    items: list[PrereqProposal]


class EdgeVerdict(BaseModel):
    """verify output for one candidate pair (A, B), judged from evidence units."""
    idx: int                         # candidate index in the batch
    relation: Literal["a_prereq_of_b", "b_prereq_of_a", "none"]
    confidence: float = Field(ge=0, le=1)
    evidence_unit_ids: list[int]     # must be a subset of the evidence pack
    reason: str


class EdgeVerdicts(BaseModel):
    """Batched edge verification. Code requires exactly one verdict per index."""
    verdicts: list[EdgeVerdict]


class ConceptMigrationOut(BaseModel):
    from_concept_id: int | None
    to_concept_id: int | None
    kind: Literal["same", "renamed", "merged", "split", "dropped", "new"]
    weight: float
    evidence: dict


# --- Retrieval ---------------------------------------------------------------

class ScoredUnit(BaseModel):
    unit_id: int
    origin: Literal["source", "derived"]
    via: Literal["direct", "graph"]
    graph_path: list[int] | None = None  # concept ids, seed -> this unit's concept
    rrf: float | None = None
    rerank_score: float | None = None


class SufficiencyCheck(BaseModel):
    """verify output: can the question be answered from the passages alone?"""
    sufficient: bool


# --- Grounded answers ----------------------------------------------------------

class DraftClaim(BaseModel):
    """gen output. citation_ids must come from the retrieved set."""
    text: str
    citation_ids: list[int]
    kind: Literal["source", "outside"]


class DraftAnswer(BaseModel):
    claims: list[DraftClaim]


class ClaimVerdict(BaseModel):
    idx: int                         # claim index in the batch
    verdict: ClaimVerdictLabel
    supporting_unit_ids: list[int]   # subset of that claim's citation_ids


class ClaimVerdicts(BaseModel):
    """verify output for one batch. Code requires one verdict per claim index;
    a missing or duplicated index makes that claim unsupported (fail closed)."""
    verdicts: list[ClaimVerdict]


class Claim(BaseModel):
    """A shown claim. Dropped claims are stored but never returned."""
    text: str
    kind: Literal["source", "outside"]
    citation_ids: list[int] = []     # empty for outside claims


class Answer(BaseModel):
    answer_id: int | None = None
    refused: bool = False
    refusal_reason: Literal["insufficient_evidence", "no_supported_claims"] | None = None
    outside_knowledge_enabled: bool = False
    verification_level: VerificationLevel = VerificationLevel.UNVERIFIED
    claims: list[Claim] = []
    citations: list[Citation] = []   # filled by code, not the LLM
    nearest: list[Citation] = []     # shown on refusal
    micro_check: "QuestionOut | None" = None


# --- Assessment ------------------------------------------------------------

class MCQOption(BaseModel):
    text: str
    correct: bool
    misconception: str | None = None  # required when correct is False


class RubricPoint(BaseModel):
    point: str
    unit_id: int


class NumericSpec(BaseModel):
    params: dict[str, tuple[float, float, float]]  # name -> (lo, hi, step)
    solver: str                                      # "def solve(**p) -> float"
    tolerance: float = 0.01                          # relative


class GeneratedQuestion(BaseModel):
    """Generator output, before verification."""
    type: QType
    stem: str
    options: list[MCQOption] | None = None
    rubric: list[RubricPoint] | None = None
    numeric: NumericSpec | None = None
    explanation: str
    difficulty: Difficulty
    source_unit_ids: list[int] = Field(min_length=1)


class BlindAnswer(BaseModel):
    """Verifier output: answers from evidence only, never sees the key."""
    answer: str
    answerable: bool


class KeyPointMarks(BaseModel):
    hits: list[bool]                 # one per rubric point, same order


class MisconceptionPick(BaseModel):
    """verify output for a wrong short answer: a listed id or none."""
    misconception_id: int | None


class QuestionOut(BaseModel):
    """What the student sees. No answer key."""
    attempt_id: int
    question_id: int
    type: QType
    stem: str
    options: list[str] | None = None
    concept_names: list[str]
    difficulty: Difficulty
    verification_level: VerificationLevel


class ConceptState(BaseModel):
    concept_id: int
    mastery: float                   # sigma(theta_eff)
    confidence: float                # 1 - theta_var / var0


class Graded(BaseModel):
    attempt_id: int
    score: float                     # 0..1
    correct_answer: str
    feedback: str
    citations: list[Citation]
    misconception: str | None = None
    mastery_after: list[ConceptState]


class Report(BaseModel):
    assessment_id: int
    score: float
    weak_topics: list[dict]          # {concept_id, name, mastery, confidence}
    misconceptions: list[dict]       # {concept, description, evidence_attempt_ids}
    next_concepts: list[dict]        # {concept_id, name, reason}


Answer.model_rebuild()
