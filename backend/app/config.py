"""Settings from environment (.env). Declarative; loaded once at startup. SPEC §2.

Models are configured per role with explicit name, family and version; code asks
for a role, never a model name. Prompt versions are pinned here; at startup each
(prompt, version) template hash is checked against the `prompts` table.
Thresholds are not configured here: they are calibrated per model and stored in
the `thresholds` table. The values below are provisional fallbacks only.
"""

from typing import Literal

from pydantic import BaseModel, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models import VerificationLevel

# Every prompt the code loads. Each must have a pinned version below.
PROMPT_NAMES = (
    "extract_concepts", "canonicalize", "group_topics", "propose_prereqs",
    "verify_prereqs", "answer", "verify_claims", "sufficiency", "gen_question",
    "blind_answer", "mark_keypoints", "pick_misconception", "describe_figure",
    "translate", "judge_relevance",
)


class ModelSpec(BaseModel):
    kind: Literal["llm", "vlm", "embedder", "reranker", "asr", "parser"]
    name: str        # served name at the endpoint, or package/model id
    family: str      # stated, never parsed from name
    version: str     # weights revision, quant tag or package version


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__", extra="forbid")

    database_url: str
    data_dir: str = "./data"

    # One OpenAI-compatible endpoint serves all LLM/VLM roles.
    llm_base_url: str
    llm_api_key: str = "unused"

    # Roles. Env: GEN__NAME, GEN__FAMILY, GEN__VERSION, GEN__KIND, ...
    gen: ModelSpec
    verify: ModelSpec
    vlm: ModelSpec
    judge: ModelSpec
    embed: ModelSpec
    rerank: ModelSpec
    asr: ModelSpec
    parser: ModelSpec

    # Env: PROMPT_VERSIONS='{"answer": 1, ...}'
    prompt_versions: dict[str, int] = dict.fromkeys(PROMPT_NAMES, 1)

    # Minimum level for a question to be served and for claim checks (SPEC §8, §10.1).
    verify_min_level: VerificationLevel = VerificationLevel.CROSS_MODEL

    # Outside knowledge: off = unsupported claims are dropped (SPEC §8).
    allow_outside_knowledge: bool = False

    # Thresholds: use provisional values only when no calibrated row exists and
    # this flag is on. Every use records the threshold row id (SPEC §2.3).
    allow_provisional_thresholds: bool = False
    provisional_thresholds: dict[str, float] = {
        "sufficiency": 0.35,         # reranker score
        "crosslink_cosine": 0.80,    # embedder cosine
        "dedup_stem_cosine": 0.92,   # embedder cosine
        "cluster_distance": 0.25,    # embedder cosine distance
        "tag_min_cosine": 0.60,      # embedder cosine
        "edge_confidence": 0.70,     # verifier-stated confidence
    }

    # Batching of verifier calls; verdicts stay per item (SPEC §6.2, §8).
    claim_verify_batch_size: int = 12
    edge_verify_batch_size: int = 10

    # Advisory taxonomy size ranges: out of range = warning, not a forced target.
    concept_count_range: tuple[int, int] = (30, 80)
    topic_count_range: tuple[int, int] = (5, 12)

    # Question bank (SPEC §10.1): servable questions wanted per concept x type x difficulty, and tries per question.
    bank_questions_per_cell: int = 2
    bank_max_tries: int = 3
    diagnostic_max_questions: int = 10

    # Learner-model constant set, stored in learner_params (SPEC §9).
    learner_params_version: int = 1

    # Media (SPEC §5.1-5.3). Figure extraction costs one VLM call per figure; turn it off to ingest text only.
    extract_figures: bool = True
    max_video_seconds: int = 4 * 3600
    conversion_timeout_seconds: int = 300

    # Durable jobs (SPEC §5.0).
    job_lease_seconds: int = 120
    job_heartbeat_seconds: int = 30
    job_max_attempts: int = 5
    job_backoff_base_seconds: int = 10
    job_backoff_max_seconds: int = 900
    job_poll_seconds: float = 1.0

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        missing = set(PROMPT_NAMES) - set(self.prompt_versions)
        if missing:
            raise ValueError(f"PROMPT_VERSIONS missing: {sorted(missing)}")
        same_model = (self.gen.name, self.gen.version) == (self.verify.name, self.verify.version)
        if self.verify_min_level >= VerificationLevel.CROSS_MODEL and same_model:
            raise ValueError("VERIFY is the same model as GEN but VERIFY_MIN_LEVEL requires cross_model")
        if self.verify_min_level >= VerificationLevel.CROSS_FAMILY and self.gen.family == self.verify.family:
            raise ValueError("VERIFY_MIN_LEVEL=3 requires GEN and VERIFY from different families")
        if not 0 < self.job_heartbeat_seconds * 2 <= self.job_lease_seconds:
            raise ValueError("JOB_HEARTBEAT_SECONDS must be at most half of JOB_LEASE_SECONDS")
        for lo, hi in (self.concept_count_range, self.topic_count_range):
            if not 0 < lo <= hi:
                raise ValueError("count ranges must satisfy 0 < lo <= hi")
        return self
