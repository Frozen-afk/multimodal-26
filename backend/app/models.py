"""Pydantic contracts shared by pipelines, API and LLM structured output.

LLM-facing models are passed as JSON schema to constrained decoding (llm.py).
Pydantic validates shape only; it is never treated as verification.
Enum values mirror the CHECK constraints in migrations/0001_initial.sql.
"""

from datetime import date, datetime
from enum import IntEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["definition", "example", "derivation", "figure", "mention"]
QType = Literal["mcq", "msq", "short", "numeric"]       # mcq = single correct, msq = multiple correct
AskType = Literal["mcq", "msq", "numeric"]              # the types a quiz can ask for (short answers are not written)
Difficulty = Literal["easy", "medium", "hard"]
Origin = Literal["source", "derived", "generated"]
CourseState = Literal[
    "created", "ingesting", "building_taxonomy", "filling_bank",
    "ready", "updating", "failed", "archived"]
JobStatus = Literal["queued", "running", "succeeded", "dead", "cancelled"]
TagStatus = Literal["tagged", "untagged", "needs_review"]
ClaimVerdictLabel = Literal["supported", "partial", "unsupported", "contradicted"]
Disposition = Literal["source", "outside", "dropped"]
# How a tutor question relates to the course (SPEC §7.1). None everywhere = a strict, course-only run.
Category = Literal["course_supported", "course_mentioned", "course_related", "off_topic"]
# Parts of a tutor lesson, in the order the student reads them (SPEC §8.2). Every part is optional.
SectionType = Literal[
    "direct_answer", "prerequisite_bridge", "intuition", "core_explanation", "working_steps", "examples", "equations",
    "diagram_walkthroughs", "comparisons", "limitations", "common_confusions", "exam_summary", "next_topics"]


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


class CourseSummary(BaseModel):
    """One row of GET /courses (the course picker); GET /courses/{id} has the detail."""
    id: int
    name: str
    state: CourseState


class BankStatusOut(BaseModel):
    """Question bank of the active topic map (bank.coverage). It never holds the course back: `starter_ready` says the
    starter fill has gone through its concepts, `generating` that more questions are being written in the background."""
    starter_ready: bool
    generating: bool
    concepts: int               # concepts of the active map
    covered: int                # of those, with at least one verified question


class CourseOut(BaseModel):
    id: int
    name: str
    state: CourseState
    progress: float = 0.0       # entire ingest -> taxonomy -> bank pipeline; 1 only when all current work is done
    chat_ready: bool = False
    practice_ready: bool = False
    map_ready: bool = False
    bank: BankStatusOut | None = None  # None before the first topic map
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
    modality: Literal["text", "table", "figure", "transcript"] = "text"
    image_kind: Literal["figure", "slide", "keyframe"] | None = None   # derived units: what image the description is of
    page: int | None = None          # pdf page or slide number
    bbox: list[float] | None = None  # x0,y0,x1,y1 PDF points
    t_start: float | None = None     # video seconds
    t_end: float | None = None
    excerpt: str
    linked: list[int] = []           # cross-modal unit_ids for the same idea


# --- Figures (VLM output) --------------------------------------------------

class FigureDescription(BaseModel):
    """What the VLM says an image shows. Stored as a `derived` unit: an AI description, never source text."""
    description: str = Field(min_length=1, max_length=4000)


# --- Taxonomy (LLM output) -------------------------------------------------

class CandidateConcept(BaseModel):
    name: str
    definition: str
    role: Role


class UnitConcepts(BaseModel):
    # Empty is valid: the unit stays untagged (title slides, admin text).
    concepts: list[CandidateConcept] = Field(default=[], max_length=5)


class CanonicalConcept(BaseModel):
    """gen output for one synonym cluster: the name must be copied from the member list."""
    name: str
    definition: str


class TopicGroup(BaseModel):
    name: str
    definition: str
    concepts: list[str]              # canonical concept names


class TopicGroups(BaseModel):
    """gen output: every concept belongs to exactly one topic (code checks this)."""
    topics: list[TopicGroup]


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


# --- Taxonomy and graph API -------------------------------------------------

class ConceptOut(BaseModel):
    id: int
    kind: Literal["topic", "concept"]
    name: str
    definition: str
    aliases: list[str]
    parent_id: int | None
    syllabus_order: int
    tagged_units: int = 0            # accepted tags
    review_units: int = 0            # tags waiting for review


class TagReviewOut(BaseModel):
    unit_id: int
    concept_id: int
    concept: str
    match_cosine: float
    role: Role
    excerpt: str


class MigrationOut(BaseModel):
    id: int
    from_concept_id: int | None
    from_name: str | None
    to_concept_id: int | None
    to_name: str | None
    kind: Literal["same", "renamed", "merged", "split", "dropped", "new"]
    weight: float
    evidence: dict


class TaxonomyStats(BaseModel):
    units: int
    tagged: int
    needs_review: int
    untagged: int
    concepts: int
    topics: int
    accepted_edges: int
    rejected_edges: int
    rejected_cycle_edges: int


class VersionInfo(BaseModel):
    version: int
    status: Literal["building", "candidate", "activated", "rejected", "failed"]
    active: bool
    reviewer: str | None = None      # set for a version made by a taxonomy review


class ConceptUnitOut(BaseModel):
    """One tagged unit of a concept (the review screen needs these to split a concept)."""
    unit_id: int
    role: Role
    status: Literal["accepted", "needs_review", "rejected"]
    match_cosine: float
    excerpt: str


class TaxonomyOut(BaseModel):
    version: int
    status: Literal["building", "candidate", "activated", "rejected", "failed"]
    active: bool
    parent_version: int | None
    warnings: list[str]
    config: dict
    stats: TaxonomyStats
    concepts: list[ConceptOut]
    review_tags: list[TagReviewOut]
    migrations: list[MigrationOut]
    versions: list[VersionInfo] = []         # every version of the course, oldest first
    pending_version: int | None = None       # a version being built or waiting for activation, if any


class GraphNode(BaseModel):
    id: int
    kind: Literal["topic", "concept"]
    name: str
    parent_id: int | None
    mastery: float | None = None     # only with student_id; sigma(theta_eff)
    confidence: float | None = None
    tagged_units: int = 0
    review_units: int = 0


class GraphEdge(BaseModel):
    src: int                         # prerequisite
    dst: int
    confidence: float
    evidence_unit_ids: list[int]


class GraphOut(BaseModel):
    version: int
    warnings: list[str]
    nodes: list[GraphNode]
    edges: list[GraphEdge]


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


class QueryClass(BaseModel):
    """verify output (enriched tutoring): how much of the question the passages cover, and whether the question
    belongs to the course's subject at all."""
    coverage: Literal["full", "brief", "none"]
    related: bool


# --- Grounded answers ----------------------------------------------------------

class DraftPoint(BaseModel):
    """gen output: one checkable statement. citation_ids must come from the retrieved set."""
    text: str
    citation_ids: list[int]
    kind: Literal["source", "outside"]


class DraftClaim(DraftPoint):
    section: str = ""                # unused by the strict `answer` prompt; a tutor lesson sets its part by code


class DraftAnswer(BaseModel):
    """gen output of the strict `answer` prompt."""
    claims: list[DraftClaim]


class SymbolDef(BaseModel):
    symbol: str                      # raw LaTeX, no delimiters
    meaning: str


class DraftMath(BaseModel):
    """gen output: one formula as data, never as Markdown. `latex` is raw LaTeX without `$` delimiters."""
    latex: str
    explanation: str                 # what the formula says in plain words; shown alone when the LaTeX cannot be used
    symbols: list[SymbolDef]
    mode: Literal["inline", "display"]
    kind: Literal["source", "outside"]
    citation_ids: list[int]


class DiagramComponent(BaseModel):
    label: str                       # as it is labelled in the figure
    role: str                        # what that part does


class DraftDiagram(BaseModel):
    """gen output: how to read one course figure. `figure_unit_id` must be one of the figures code listed."""
    figure_unit_id: int
    components: list[DiagramComponent]
    flow: list[str]                  # how information moves through the figure, in order
    takeaway: str                    # the one thing the learner should take from it


class DraftLesson(BaseModel):
    """gen output of the `tutor_answer` prompt: an adaptive lesson. Every part is optional; an unused part is empty.
    The field order is the reading order (`SectionType`). Each point, equation and walkthrough is one claim for
    verification (grounding.py)."""
    direct_answer: list[DraftPoint] = []
    prerequisite_bridge: list[DraftPoint] = []
    intuition: list[DraftPoint] = []
    core_explanation: list[DraftPoint] = []
    working_steps: list[DraftPoint] = []
    examples: list[DraftPoint] = []
    equations: list[DraftMath] = []
    diagram_walkthroughs: list[DraftDiagram] = []
    comparisons: list[DraftPoint] = []
    limitations: list[DraftPoint] = []
    common_confusions: list[DraftPoint] = []
    exam_summary: list[DraftPoint] = []
    next_topics: list[DraftPoint] = []


class RepairedPart(BaseModel):
    idx: int                         # index of the accepted claim it rewords
    text: str


class RepairedLesson(BaseModel):
    """gen output of `repair_lesson`: one rewording per accepted claim of a part that lost claims. Code requires
    exactly one per index and re-checks every changed text."""
    parts: list[RepairedPart]


class RepairedMath(BaseModel):
    """gen output of `repair_equation`: the same formula with its syntax fixed."""
    latex: str


class ClaimVerdict(BaseModel):
    idx: int                         # claim index in the batch
    verdict: ClaimVerdictLabel
    supporting_unit_ids: list[int]   # subset of that claim's citation_ids


class ClaimVerdicts(BaseModel):
    """verify output for one batch. Code requires one verdict per claim index;
    a missing or duplicated index makes that claim unsupported (fail closed)."""
    verdicts: list[ClaimVerdict]


class FactVerdict(BaseModel):
    idx: int                         # claim index in the batch
    verdict: Literal["supported", "unsupported", "contradicted"]


class FactVerdicts(BaseModel):
    """verify output for one batch of general-knowledge claims (enriched tutoring). Same rule: exactly one verdict per
    index, else the claim is unsupported. Only `supported` claims are shown."""
    verdicts: list[FactVerdict]


class RelevanceVerdict(BaseModel):
    idx: int
    relevant: bool


class RelevanceVerdicts(BaseModel):
    """judge output for evaluation: one relevance verdict per item."""
    verdicts: list[RelevanceVerdict]


class TranslatedClaim(BaseModel):
    idx: int                         # index of the shown claim
    text: str


class TranslatedClaims(BaseModel):
    """gen output for a Hindi answer: one translation per shown claim, by idx. Code checks idx and numbers."""
    claims: list[TranslatedClaim]


class Claim(BaseModel):
    """A shown claim. Dropped claims are stored but never returned."""
    text: str                        # the student's language once translated
    kind: Literal["source", "outside"]
    citation_ids: list[int] = []     # empty for outside claims; never touched by translation
    section: str = ""                # lesson part (a SectionType) of a tutor answer; "" = strict answer
    # Level of the check that let the claim through: the course-claim check for `source`, the enrichment check for an
    # `outside` claim of an enriched answer. 0 = unchecked (an `outside` claim of a strict answer).
    verification_level: VerificationLevel = VerificationLevel.UNVERIFIED
    original_text: str | None = None  # the grounded English text, set only when `text` is a translation


class MathBlock(BaseModel):
    """A shown formula. `claim` indexes Answer.claims: that claim carries its kind, citations and verification level."""
    claim: int
    latex: str | None                # raw LaTeX, no delimiters; None = it could not be made valid: show `explanation`
    mode: Literal["inline", "display"]
    explanation: str
    symbols: list[SymbolDef]
    # valid / repaired: KaTeX parsed it (after one repair run); fallback: it did not; unchecked: no KaTeX on the server.
    status: Literal["valid", "repaired", "fallback", "unchecked"]
    repair_run_id: int | None = None


class DiagramWalkthrough(BaseModel):
    """How to read one course figure. `figure` is built by code from the stored unit; the walkthrough is a verified
    `source` claim (`claim` indexes Answer.claims) that cites the figure and the course text around it."""
    claim: int
    figure: Citation
    components: list[DiagramComponent]
    flow: list[str]
    takeaway: str


class LessonBlock(BaseModel):
    """Consecutive shown claims of one provenance: rendered as one piece of connected prose."""
    kind: Literal["source", "outside"]
    claims: list[int]                # indexes into Answer.claims, in order


class LessonSection(BaseModel):
    type: SectionType
    blocks: list[LessonBlock] = []
    equations: list[MathBlock] = []
    diagrams: list[DiagramWalkthrough] = []
    repaired: bool = False           # claims were rejected here and the remaining prose was reworded (and re-checked)


class Lesson(BaseModel):
    """The shown structure of an enriched tutor answer. It holds no prose of its own: every block points at shown
    claims, so provenance, citations and translation stay per claim."""
    sections: list[LessonSection]
    repair_run_id: int | None = None  # the `repair_lesson` run, when rejected claims left a part incomplete


class Answer(BaseModel):
    answer_id: int | None = None
    refused: bool = False
    refusal_reason: Literal["insufficient_evidence", "no_supported_claims"] | None = None
    outside_knowledge_enabled: bool = False
    category: Category | None = None   # None = strict course-only answer (no classification)
    verification_level: VerificationLevel = VerificationLevel.UNVERIFIED
    claims: list[Claim] = []
    citations: list[Citation] = []   # filled by code, not the LLM
    nearest: list[Citation] = []     # shown on refusal
    diagrams: list[Citation] = []    # course figures worth showing, built by code from stored units (never model output)
    lesson: Lesson | None = None     # enriched tutor answers: how the shown claims form a lesson (SPEC §8.2)
    translated_to: Literal["hi"] | None = None   # claim texts are a translation of the grounded English claims
    translation_failed: bool = False             # Hindi was wanted but could not be produced: English is shown
    micro_check: "QuestionOut | None" = None
    visual_available: bool = False    # local image service configured; generated visuals remain separate from citations
    interactive_visuals: bool = False  # the client may ask for an interactive visual of this answer (SPEC §8.3)


class ChatSource(BaseModel):
    id: int
    filename: str


class ChatTurn(BaseModel):
    """One question of a saved tutor conversation and the answer it got (GET /courses/{id}/chat)."""
    id: int                                        # the question's chat message id
    question: str
    response_mode: Literal["brief", "deep"]
    sources: list[ChatSource] = []                 # the sources the question was limited to; empty = all of the course
    status: Literal["pending", "answered", "failed"] = "pending"   # pending = the answer is still being prepared
    answer: Answer | None = None
    error: str | None = None                       # why there is no answer (failed)


# --- Topics page (SPEC §6.4) -------------------------------------------------

class TopicPlace(BaseModel):
    """Where a concept appears in the material: one file, its pages (or first video time) and how many passages."""
    source_id: int
    filename: str
    kind: Literal["pdf", "pptx", "video"]
    pages: list[int] = []
    t_start: float | None = None
    passages: int


SummaryStatus = Literal["ready", "failed", "pending"]   # failed = no verified sentence: the definition is shown


class TopicConcept(BaseModel):
    id: int
    name: str
    definition: str
    summary: dict | None = None        # an Answer (claims, citations); None until written or when it failed
    summary_status: SummaryStatus
    learn_first: list[str] = []        # accepted prerequisites
    leads_to: list[str] = []
    places: list[TopicPlace] = []
    mastery: float | None = None       # the student's, once practised


class TopicNode(BaseModel):
    id: int                            # 0 = concepts outside every topic
    name: str
    definition: str
    summary: dict | None = None
    summary_status: SummaryStatus
    concepts: list[TopicConcept]


class TopicsOut(BaseModel):
    version: int | None
    status: Literal["missing", "writing", "done", "stopped"]   # of the summaries
    progress: float
    topics: list[TopicNode]


# --- Interactive visuals (SPEC §8.3) -----------------------------------------
# The model fills typed data for one approved component; it never writes HTML, CSS, script or a URL. `claim_ids` are
# indexes into Answer.claims (the shown claims), which carry the provenance and the citations. Limits and cross-checks
# are code (app/visuals.py), not schema keywords, so the schema stays inside the strict structured-output subset.

VisualType = Literal[
    "labelled_diagram", "flowchart", "state_diagram", "comparison_table", "timeline", "plot", "truth_table", "graph",
    "slider_demo", "step_simulation", "toggle_comparison", "expandable", "source_figure", "point_animation"]


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")   # an unknown property fails validation


class VNode(_Closed):
    """A labelled part: diagram part, graph or circuit node, state, part of a course figure."""
    id: str
    label: str
    detail: str = ""
    claim_ids: list[int] = []


class VEdge(_Closed):
    source: str                      # node ids
    target: str
    label: str = ""


class VPoint(_Closed):
    """point_animation: something drawn at (x, y). `point` = a data point coloured by its group, `center` = a group's
    centre (a centroid, a mean, a prototype), `marker` = a moving position (the current parameter value, a ball rolling
    down a curve). Centres and markers leave a trail as they move."""
    id: str
    x: float
    y: float
    group: int = 0                   # 0-5: colour; a point is linked to the centre of its group
    kind: Literal["point", "center", "marker"] = "point"
    label: str = ""


class VMove(_Closed):
    """point_animation: what changes in one step for one point (unset = unchanged)."""
    id: str
    x: float | None = None
    y: float | None = None
    group: int | None = None


class VItem(_Closed):
    """A process step, timeline event, simulation step, compared variant or expandable section."""
    title: str
    text: str
    marker: str = ""                 # timeline: when
    highlight: list[str] = []        # step simulation: node ids active in this step
    claim_ids: list[int] = []
    moves: list[VMove] = []          # point animation: the changes this step makes
    links: bool = False              # point animation: draw each point's link to the centre of its group in this step


class VTable(_Closed):
    columns: list[str]
    rows: list[list[str]]


class VControl(_Closed):
    """A learner control. Its id is a variable of the expressions. A toggle is 0 or 1."""
    id: str
    type: Literal["slider", "toggle"]
    label: str
    min: float = 0
    max: float = 1
    step: float = 1
    default: float = 0


class VExpr(_Closed):
    """A numeric or boolean expression over the control ids (and `x` for a plotted series), in the approved operators."""
    label: str
    expr: str
    unit: str = ""


class VAxis(_Closed):
    min: float                       # range of x
    max: float
    x_label: str = "x"
    y_label: str = "y"


class VFormula(_Closed):
    latex: str                       # raw LaTeX, no delimiters
    explanation: str


class DraftVisual(_Closed):
    """gen output of `interactive_visual`. `decision`: `interactive` = the fields below describe one approved
    component; `static_image` = a picture would help but no approved component can show it; `none` = no visual would
    materially improve the explanation."""
    decision: Literal["interactive", "static_image", "none"]
    type: VisualType | None = None
    title: str = ""
    objective: str = ""              # what the learner should be able to see or do
    alt: str = ""                    # accessibility label of the graphic
    fallback_text: str = ""          # the same explanation without the visual
    claim_ids: list[int] = []
    figure_unit_id: int | None = None
    nodes: list[VNode] = []
    edges: list[VEdge] = []
    items: list[VItem] = []
    table: VTable | None = None
    controls: list[VControl] = []
    series: list[VExpr] = []         # plotted y = f(x, controls)
    outputs: list[VExpr] = []        # computed readouts; boolean outputs of a truth table
    axis: VAxis | None = None
    formulas: list[VFormula] = []
    step_ms: int = 1500
    points: list[VPoint] = []        # point animation: the starting picture


class VisualVerdict(BaseModel):
    """verify output of `verify_visual`: does the whole visual follow from the verified claims it was built from."""
    verdict: Literal["supported", "unsupported", "contradicted"]
    reason: str


class VisualExpr(BaseModel):
    label: str
    expr: str                        # as written, for display only
    unit: str = ""
    ast: Any                         # validated tree: number | variable name | [operator, *arguments]


class VisualAxis(VAxis):
    y_min: float                     # computed by code over the control ranges
    y_max: float


class VisualTruth(BaseModel):
    """Truth table computed by code from the boolean outputs."""
    inputs: list[str]                # control ids
    outputs: list[str]               # labels
    rows: list[list[int]]            # inputs then outputs, 0 or 1


class VisualFormula(BaseModel):
    latex: str | None                # None = KaTeX rejected it: the explanation alone is shown
    explanation: str
    status: Literal["valid", "fallback", "unchecked"]


class VisualSpec(BaseModel):
    """A validated visual as the fixed frontend renderer receives it. Built by code from a DraftVisual."""
    version: Literal[1] = 1
    type: VisualType
    title: str
    objective: str
    alt: str
    fallback_text: str
    claim_ids: list[int]             # shown claims the visual is built from
    source_claims: list[int]         # those backed by course citations
    enrichment_claims: list[int]     # those from general knowledge that passed the enrichment check
    figure: Citation | None = None   # a trusted course figure, built by code from the stored unit
    nodes: list[VNode] = []
    edges: list[VEdge] = []
    items: list[VItem] = []
    table: VTable | None = None
    controls: list[VControl] = []
    series: list[VisualExpr] = []
    outputs: list[VisualExpr] = []
    axis: VisualAxis | None = None
    truth: VisualTruth | None = None
    formulas: list[VisualFormula] = []
    step_ms: int = 1500
    points: list[VPoint] = []
    scene: "VisualScene | None" = None   # point animation: the drawing area, computed by code over every step


class VisualScene(BaseModel):
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    x_label: str = ""
    y_label: str = ""


VisualSpec.model_rebuild()


class VisualOut(BaseModel):
    """`ready`: show `spec`. `none`: no visual is needed. `static_fallback`: only the static image path can show it.
    `failed`: generation, validation or verification failed; nothing is shown."""
    answer_id: int
    status: Literal["ready", "none", "static_fallback", "failed"]
    reason: str = ""
    spec: VisualSpec | None = None
    generator_run_id: int | None = None
    verification_id: int | None = None
    verification_level: VerificationLevel = VerificationLevel.UNVERIFIED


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
    prerequisite_check: bool = False     # asked about a prerequisite of the concept that was due (SPEC §10.4)
    for_concept: str | None = None       # the weak concept the prerequisite check stands in for
    answered: bool = False               # the student already submitted an answer (resuming a quiz)
    # Where the question comes from in the student's material (file, page or time, figure). Excerpts are left empty so
    # the reference does not give the answer away before it is submitted.
    sources: list["Citation"] = []


class ConceptState(BaseModel):
    concept_id: int
    mastery: float                   # sigma(theta_eff): estimated chance of answering this concept correctly now
    confidence: float                # 1 - theta_var / var0: how settled that estimate is (grows with answers)
    name: str | None = None
    mastery_before: float | None = None   # before this answer (graded feedback only)
    answers: int | None = None            # graded answers the estimate rests on


class Graded(BaseModel):
    attempt_id: int
    score: float                     # 0..1
    correct_answer: str
    feedback: str
    citations: list[Citation]
    misconception: str | None = None
    mastery_after: list[ConceptState]
    assessment_done: bool = False
    next_question: QuestionOut | None = None   # diagnostic only: the adaptive diagnostic picks the next one here


class StudentIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    goals: str = Field(default="", max_length=2000)
    exam_date: date | None = None
    language: Literal["en", "hi"] = "en"


class StudentOut(BaseModel):
    id: int
    name: str
    goals: str
    exam_date: date | None
    language: Literal["en", "hi"]


class StudentUpdate(BaseModel):
    """PATCH /students/{id}: only the fields sent change; `exam_date: null` clears the date."""
    goals: str | None = Field(default=None, max_length=2000)
    exam_date: date | None = None
    language: Literal["en", "hi"] | None = None


class IntakeIn(BaseModel):
    course_id: int
    self_ratings: dict[int, int]     # topic concept id -> 1..5


COUNT_CHOICES = (0, 2, 4, 6, 8, 10)  # questions per type a student can ask for


class QuestionCounts(BaseModel):
    """How many questions of each type a quiz or exam asks for: single correct, multiple correct, numeric."""
    model_config = ConfigDict(extra="forbid")
    mcq: int = 0
    msq: int = 0
    numeric: int = 0

    def model_post_init(self, _ctx: Any) -> None:
        for name in ("mcq", "msq", "numeric"):
            if getattr(self, name) not in COUNT_CHOICES:
                raise ValueError(f"{name} must be one of {', '.join(map(str, COUNT_CHOICES))}")
        if self.total == 0:
            raise ValueError("ask for at least one question")

    @property
    def total(self) -> int:
        return self.mcq + self.msq + self.numeric

    def as_dict(self) -> dict[str, int]:
        return {"mcq": self.mcq, "msq": self.msq, "numeric": self.numeric}


class AssessmentIn(BaseModel):
    student_id: int
    course_id: int
    kind: Literal["quiz", "exam", "diagnostic"]
    scope: dict = {}                 # {concept_ids?, topic_ids?, source_ids?}
    n: int = Field(default=5, ge=1, le=30)
    types: list[AskType] | None = None  # type mix; default every type a quiz can ask for
    # Quiz/exam: exact questions per type. What the bank cannot supply is written in the background (generation).
    counts: QuestionCounts | None = None


class GenerationOut(BaseModel):
    """Questions still being written for an assessment (ondemand.py). Counts are per type."""
    status: Literal["writing", "done", "stopped"]      # stopped = the job failed; the questions made so far stay
    requested: dict[str, int]
    ready: dict[str, int]                              # questions already in the assessment
    missing: dict[str, int]                            # could not be written (no material for the type, or every try failed)
    progress: float                                    # share of the questions to write that has been tried
    error: str | None = None
    # Why a type has questions missing: no_formulas (numeric without equations), not_configured (MCQ verifier prompt
    # older than blind_answer v2), not_verified (every try was rejected by the checks).
    reasons: dict[str, str] = {}


class AssessmentSummary(BaseModel):
    """One past assessment of a course, for the practice history."""
    id: int
    kind: Literal["quiz", "exam", "diagnostic"]
    created_at: datetime
    finished_at: datetime | None
    requested: dict[str, int] | None = None            # counts asked for (on-demand quizzes)
    types: dict[str, int]                              # questions per type in the assessment
    total: int
    answered: int
    score: float | None                                # mean over answered questions
    writing: bool = False                              # questions still being written


class AssessmentOut(BaseModel):
    id: int
    kind: Literal["quiz", "exam", "diagnostic", "microcheck"]
    taxonomy_version: int
    questions: list[QuestionOut]
    generation: GenerationOut | None = None            # None: every question was there from the start
    bank: BankStatusOut | None = None                  # fewer questions than asked + generating = a refill is on its way


class AttemptIn(BaseModel):
    """The student's response. Exactly the field for the question type: mcq `choice`, msq `choices` (every option the
    student marks), numeric `value`, short `text`."""
    choice: int | None = Field(default=None, ge=0, le=9)
    choices: list[Annotated[int, Field(ge=0, le=9)]] | None = Field(default=None, max_length=10)
    value: float | None = Field(default=None, allow_inf_nan=False)
    text: str | None = Field(default=None, max_length=4000)


class Report(BaseModel):
    assessment_id: int
    kind: str = "quiz"
    taxonomy_version: int = 0
    score: float
    answered: int = 0
    total: int = 0
    weak_topics: list[dict]          # {concept_id, name, mastery, confidence}
    misconceptions: list[dict]       # {misconception_id, concept, description, evidence_attempt_ids, repeated}
    next_concepts: list[dict]        # {concept_id, name, reason}
    items: list[dict] = []           # {attempt_id, concepts, score, verification_level, prerequisite_check}


# --- Dashboard, schedule, flashcards (slice 6) ------------------------------------------------------------

class DashConcept(BaseModel):
    concept_id: int
    name: str
    topic_id: int | None
    mastery: float                   # sigma(theta_eff), not stored
    confidence: float
    practiced: bool                  # has graded observations; otherwise mastery is a cold-start prior
    due: datetime | None = None      # when retention drops to 0.7; None = never practiced


class DashTopic(BaseModel):
    topic_id: int
    name: str
    mastery: float                   # mean over its concepts
    confidence: float
    concepts: list[DashConcept]


class ScheduleItem(BaseModel):
    concept_id: int
    name: str
    day: date
    status: Literal["new", "review", "overdue"]
    mastery: float


class ExamPlan(BaseModel):
    exam_date: date
    days_left: int
    daily_minutes: int
    per_day_cap: int                 # concepts per day (daily_minutes / 4)
    scheduled: int
    over_capacity: bool              # more concepts than days x cap: the last day carries the overflow


class RecentReport(BaseModel):
    assessment_id: int
    kind: Literal["quiz", "exam", "diagnostic"]
    taxonomy_version: int
    finished_at: datetime | None
    answered: int
    total: int
    score: float


class Dashboard(BaseModel):
    student: StudentOut
    course_id: int
    course_name: str
    taxonomy_version: int
    topics: list[DashTopic]
    schedule: list[ScheduleItem]
    exam_plan: ExamPlan | None = None
    recent_reports: list[RecentReport]


class Flashcard(BaseModel):
    """A card made from one verified, source-backed bank question. Nothing here is model-written at request time."""
    question_id: int
    concept_id: int
    concept: str
    type: QType
    difficulty: Difficulty
    front: str
    back: str
    explanation: str
    verification_level: VerificationLevel
    citations: list[Citation]


# --- Taxonomy review (slice 6) ---------------------------------------------------------------------------

class RenameEdit(BaseModel):
    op: Literal["rename"]
    concept_id: int                  # a topic or a concept of the active version
    name: str = Field(min_length=1, max_length=200)


class MergeEdit(BaseModel):
    op: Literal["merge"]
    concept_ids: list[int] = Field(min_length=2)
    name: str | None = Field(default=None, min_length=1, max_length=200)   # default: the first concept's name


class SplitPart(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    definition: str = ""
    unit_ids: list[int] = Field(min_length=1)    # accepted units of the concept that go to this part


class SplitEdit(BaseModel):
    op: Literal["split"]
    concept_id: int
    parts: list[SplitPart] = Field(min_length=2)   # must partition the concept's accepted units


class DeleteEdit(BaseModel):
    op: Literal["delete"]
    concept_id: int                  # a concept, or a topic with no concepts left


class TagEdit(BaseModel):
    op: Literal["tag"]
    unit_id: int
    concept_id: int
    decision: Literal["accept", "reject"]


ReviewEdit = Annotated[RenameEdit | MergeEdit | SplitEdit | DeleteEdit | TagEdit, Field(discriminator="op")]


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=200)
    edits: list[ReviewEdit] = Field(min_length=1, max_length=200)


class AgentVisual(BaseModel):
    citation: Citation | None = None
    type: Literal["diagram", "video_clip", "math", "interactive", "figure", "takeaway"]
    unit_id: int | None = None
    filename: str | None = None
    excerpt: str | None = None
    origin: str | None = None
    source_id: int | None = None
    start: float | None = None
    end: float | None = None
    latex: str | None = None
    explanation: str | None = None
    spec: dict | None = None
    bullets: list[str] = []
    badge: str | None = None


class AgentScene(BaseModel):
    id: int
    title: str
    narration: str
    visual: AgentVisual
    duration_est_sec: int = 15
    quick_questions: list[str] = []


class AgentStoryboard(BaseModel):
    topic_name: str
    summary: str = ""
    scenes: list[AgentScene] = []


class AgentStoryboardRequest(BaseModel):
    topic_id: int | None = Field(default=None, ge=1)
    concept_name: str | None = Field(default=None, min_length=1, max_length=200)
    source_id: int | None = Field(default=None, ge=1)
    page: int | None = Field(default=None, ge=1)


class AgentFastQARequest(BaseModel):
    unit_id: int | None = Field(default=None, ge=1)
    course_id: int
    question: str = Field(min_length=1, max_length=1000)
    topic: str = Field(default="", max_length=200)
    current_scene_title: str | None = Field(default=None, max_length=500)
    current_scene_narration: str | None = Field(default=None, max_length=4000)
    student_id: int | None = None


class AgentFastQAResponse(BaseModel):
    citations: list[Citation] = []
    refused: bool = False
    answer: str
    quick_followup: list[str] = []


Answer.model_rebuild()
ChatTurn.model_rebuild()
