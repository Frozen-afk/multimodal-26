"""Settings from environment (.env). Declarative; loaded once at startup. SPEC §2.

Models are configured per role with explicit name, family and version; code asks
for a role, never a model name. Prompt versions are pinned here; at startup each
(prompt, version) template hash is checked against the `prompts` table.
Thresholds are not configured here: they are calibrated per model and stored in
the `thresholds` table. The values below are provisional fallbacks only.
"""

import secrets
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.devices import DEVICE
from app.models import VerificationLevel

# Every prompt the code loads. Each must have a pinned version below.
PROMPT_NAMES = (
    "extract_concepts", "canonicalize", "group_topics", "propose_prereqs",
    "verify_prereqs", "answer", "verify_claims", "sufficiency", "gen_question",
    "blind_answer", "mark_keypoints", "pick_misconception", "describe_figure",
    "translate", "judge_relevance", "classify_query", "tutor_answer", "verify_enrichment",
    "repair_lesson", "repair_equation", "interactive_visual", "verify_visual",
)
# Pinned version per prompt unless PROMPT_VERSIONS says otherwise. A template edit is a new file and a bump here.
DEFAULT_PROMPT_VERSIONS = {**dict.fromkeys(PROMPT_NAMES, 1), "tutor_answer": 5, "blind_answer": 2, "gen_question": 2,
                           "interactive_visual": 2, "verify_visual": 2}
# Where `node_modules/katex` lives: the frontend's own copy, so the server and the browser parse with one KaTeX.
DEFAULT_KATEX_DIR = str(Path(__file__).resolve().parents[2] / "frontend")


# faster-whisper accepts a size name, a local path or a Hugging Face repo id ("owner/name"); nothing else.
WHISPER_SIZES = frozenset({
    "tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v1", "large-v2", "large-v3",
    "large", "turbo", "large-v3-turbo", "distil-small.en", "distil-medium.en", "distil-large-v2", "distil-large-v3",
    "distil-large-v3.5"})

# The oldest template of a prompt the code still works with. An older pin (an .env copied before the template changed)
# is raised to this version at startup with a warning, instead of breaking practice: blind_answer v2 names the answer
# format (multiple-select needs it), gen_question v2 makes stems name their source instead of "the provided text",
# tutor_answer v5 gives brief and detailed answers their own rules, interactive_visual/verify_visual v2 add animations.
MIN_PROMPT_VERSIONS = {"blind_answer": 2, "gen_question": 2, "tutor_answer": 5, "interactive_visual": 2,
                       "verify_visual": 2}
PROVISIONAL_WARNING = ("ALLOW_PROVISIONAL_THRESHOLDS=true: uncalibrated provisional thresholds may be used. "
                       "Results are not validated until every threshold is calibrated.")


class ModelSpec(BaseModel):
    kind: Literal["llm", "vlm", "embedder", "reranker", "asr", "parser"]
    name: str        # served name at the endpoint, or package/model id
    family: str      # stated, never parsed from name
    version: str     # weights revision, quant tag or package version
    # Ollama native API only; unset = the LLM_* defaults.
    timeout_seconds: int | None = None
    num_ctx: int | None = None
    num_predict: int | None = None
    # Ollama only: this role's own endpoint instead of LLM_BASE_URL (e.g. a verifier's Ollama pinned to its own GPU).
    base_url: str | None = None
    # Device policy (app/devices.py): `cpu` or `cuda:N`, N = physical GPU (nvidia-smi index). Unset = library default.
    device: str | None = None
    # asr only: CTranslate2 compute type (int8, float32, float16, ...). Unset = the model's default for the device.
    compute_type: str | None = None

    @model_validator(mode="after")
    def _device(self) -> "ModelSpec":
        if self.device is not None and not DEVICE.fullmatch(self.device):
            raise ValueError(f"device {self.device!r} is not 'cpu' or 'cuda:N' (N = physical GPU index)")
        return self

    @model_validator(mode="after")
    def _asr_name(self) -> "ModelSpec":
        if self.kind == "asr" and self.name not in WHISPER_SIZES and "/" not in self.name:
            raise ValueError(f"ASR name {self.name!r} is not a faster-whisper size (e.g. large-v3), local path or "
                             "repo id (e.g. Systran/faster-whisper-large-v3)")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__", extra="forbid")

    database_url: str
    data_dir: str = "./data"

    # Auth. Leave JWT_SECRET_KEY unset only for local development: a random per-process secret is then used, so
    # sessions end on restart and multiple workers cannot share them.
    jwt_secret_key: str = ""
    jwt_access_token_expire_minutes: int = 30
    jwt_refresh_token_expire_days: int = 7
    # Media tokens open <img>/<video>/PDF URLs; the client keeps one for at least half its life so a playing video's URL
    # does not change under it.
    media_token_expire_hours: int = 24
    cookie_secure: bool = False   # unused since sessions became per tab (no cookies); kept so existing .env files load
    # Exact browser-facing hosts for the production web gateway (comma-separated). Launcher reads this from .env.
    web_allowed_hosts: str = ""
    login_max_failures: int = 10
    login_window_seconds: int = 900

    # One endpoint serves all LLM/VLM roles. `ollama`: native /api/chat (LLM_BASE_URL may keep its /v1 suffix, which is
    # used for the model list and embeddings). `openai`: any OpenAI-compatible server (vLLM, hosted).
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_base_url: str
    llm_api_key: str = "unused"
    # Per request. Ollama loads a model on demand, so the first call after an unload can take a while.
    llm_timeout_seconds: int = 300
    # Ollama context window and output cap in tokens; a role overrides them with GEN__NUM_CTX, GEN__NUM_PREDICT, ...
    llm_num_ctx: int = 8192
    llm_num_predict: int = 4096
    # Ollama request-level residency (for example "5m"). Unset preserves the server policy; tune after measuring VRAM.
    llm_keep_alive: str | None = None

    # Optional local image server; scripts/image_server.py exposes an OpenAI-compatible image endpoint.
    # Generated visuals are separate illustrations; they never become citations or retrieval evidence.
    image_base_url: str | None = None
    image_model: str | None = None
    image_timeout_seconds: int = 600
    image_steps: int = 40
    image_size: str = "1024x1024"

    # `auto`: strict JSON schema when the schema is in the supported subset (app/structured.py), else JSON mode +
    # Pydantic validation. `json`: always JSON mode (a provider without schema-constrained decoding).
    structured_output: Literal["auto", "json"] = "auto"

    # `endpoint`: embeddings from the same OpenAI-compatible endpoint (Ollama `bge-m3`). `local`: FlagEmbedding in-process.
    embed_backend: Literal["endpoint", "local"] = "endpoint"

    # Roles. Env: GEN__NAME, GEN__FAMILY, GEN__VERSION, GEN__KIND, ...
    gen: ModelSpec
    verify: ModelSpec
    vlm: ModelSpec
    judge: ModelSpec | None = None   # final evaluation only; the app never needs it
    embed: ModelSpec
    rerank: ModelSpec
    asr: ModelSpec
    parser: ModelSpec

    # Env: PROMPT_VERSIONS='{"answer": 1, ...}'
    prompt_versions: dict[str, int] = DEFAULT_PROMPT_VERSIONS

    # Minimum level for a question to be served and for claim checks (SPEC §8, §10.1).
    verify_min_level: VerificationLevel = VerificationLevel.CROSS_MODEL

    # Outside knowledge in strict answers: off = unsupported claims are dropped (SPEC §8).
    allow_outside_knowledge: bool = False

    # Normal tutoring (POST /chat): classify the question against the course and enrich course evidence with clearly
    # separated general knowledge (SPEC §8.1), each general-knowledge claim checked by the verifier before it is shown.
    # false = strict course-only chat. Evaluation and assessment never enrich.
    tutor_enrichment: bool = True

    # Typed math blocks of a tutor lesson are validated with KaTeX through `node` (app/mathcheck.py). If node or the
    # package is missing the formulas are sent unchecked and the browser validates them.
    katex_dir: str = DEFAULT_KATEX_DIR

    # Interactive visuals (SPEC §8.3): after a chat answer is shown, the client asks for one optional typed visual built
    # from its verified claims (one generator and one verifier call). false = never generated; the static image path
    # (IMAGE_*) is then offered as before.
    interactive_visuals: bool = True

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

    # Question bank (SPEC §10.1). The course is ready when the topic map is active; the bank never holds it back.
    # A low-priority starter fill then writes bank_starter_per_concept verified medium questions per concept (0 = no
    # starter fill) for the first bank_starter_concept_cap concepts (roots and prerequisites first, then syllabus
    # order; 0 = every concept). bank_background_expansion: a lower-priority job then fills the rest (other concepts,
    # other types, easy/hard) up to bank_questions_per_cell while the worker has nothing else queued.
    # bank_fill_mode "dense" makes the first job fill every concept x type x difficulty cell instead.
    # bank_refill_threshold: selection queues an urgent refill for a concept when the student has fewer unseen
    # verified questions on it than this (0 = never).
    # bank_warm_per_source is no longer read; it is kept so older .env files load.
    bank_fill_mode: Literal["starter", "dense"] = "starter"
    bank_starter_per_concept: int = Field(default=1, ge=0, le=5)
    bank_starter_concept_cap: int = Field(default=0, ge=0)
    bank_background_expansion: bool = True
    bank_refill_threshold: int = Field(default=1, ge=0, le=10)
    bank_warm_per_source: int = Field(default=2, ge=0, le=10)
    # Topics page (topics.py): after each map activation a lowest-priority job writes a verified summary per topic and
    # concept. false = no summaries are written (the page shows the map's definitions).
    topic_summaries: bool = True
    bank_questions_per_cell: int = 2
    bank_max_tries: int = 3
    diagnostic_max_questions: int = 10

    # Learner-model constant set, stored in learner_params (SPEC §9).
    learner_params_version: int = 1

    # Media (SPEC §5.1-5.3). Figure extraction costs one VLM call per figure; turn it off to ingest text only.
    extract_figures: bool = True
    max_video_seconds: int = 4 * 3600
    conversion_timeout_seconds: int = 300

    # Voice input for tutor chat (SPEC §10.7): limits of one recorded question, and whether the raw audio is deleted
    # once it is transcribed (the transcript and its provenance are kept either way).
    voice_max_seconds: int = 180
    voice_max_mb: int = 25
    voice_delete_audio: bool = True

    # Durable jobs (SPEC §5.0).
    job_lease_seconds: int = 120
    job_heartbeat_seconds: int = 30
    job_max_attempts: int = 5
    job_backoff_base_seconds: int = 10
    job_backoff_max_seconds: int = 900
    job_poll_seconds: float = 1.0

    def warnings(self) -> list[str]:
        """Conditions that make results untrustworthy: shown in /ready, the logs and evaluation provenance."""
        out = [PROVISIONAL_WARNING] if self.allow_provisional_thresholds else []
        if self._raised_prompts:
            pins = ", ".join(f"{n} {old} -> {new}" for n, (old, new) in sorted(self._raised_prompts.items()))
            out.append(f"PROMPT_VERSIONS pins prompts older than practice questions support; using {pins}. "
                       "Update PROMPT_VERSIONS in your .env to silence this.")
        if self.prompt_versions.get("blind_answer", 1) < 2:
            out.append("PROMPT_VERSIONS pins blind_answer below 2: multiple-correct (MCQ) questions cannot be verified "
                       "and quizzes will report them as not configured. Set \"blind_answer\": 2.")
        return out

    @property
    def ephemeral_jwt_secret(self) -> bool:
        """JWT_SECRET_KEY was unset: a random per-process secret signs tokens (development only)."""
        return self._ephemeral_jwt_secret

    _ephemeral_jwt_secret: bool = False
    _raised_prompts: dict = {}     # name -> (pinned, used) for pins below MIN_PROMPT_VERSIONS

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if not self.jwt_secret_key:
            self.jwt_secret_key, self._ephemeral_jwt_secret = secrets.token_urlsafe(64), True
        elif self.jwt_secret_key == "change-me-in-production-use-a-long-random-string" or len(self.jwt_secret_key) < 32:
            raise ValueError("JWT_SECRET_KEY must be a random string of at least 32 characters "
                             "(python -c 'import secrets; print(secrets.token_urlsafe(64))')")
        if min(self.jwt_access_token_expire_minutes, self.jwt_refresh_token_expire_days, self.media_token_expire_hours) < 1:
            raise ValueError("JWT token lifetimes must be positive")
        if bool(self.image_base_url) != bool(self.image_model):
            raise ValueError("IMAGE_BASE_URL and IMAGE_MODEL must be set together")
        if self.image_base_url:
            parsed = urlparse(self.image_base_url)
            if parsed.scheme not in ("http", "https") or parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise ValueError("IMAGE_BASE_URL must point to a local loopback image service")
            if not self.image_base_url.rstrip("/").endswith("/v1"):
                raise ValueError("IMAGE_BASE_URL must end in /v1")
        if not 1 <= self.image_steps <= 100:
            raise ValueError("IMAGE_STEPS must be between 1 and 100")
        if self.image_size not in ("1024x1024", "1024x768", "768x1024"):
            raise ValueError("IMAGE_SIZE must be 1024x1024, 1024x768 or 768x1024")
        missing = set(PROMPT_NAMES) - set(self.prompt_versions)
        if missing:
            raise ValueError(f"PROMPT_VERSIONS missing: {sorted(missing)}")
        low = {n: v for n, v in MIN_PROMPT_VERSIONS.items() if self.prompt_versions.get(n, v) < v}
        if low:
            self._raised_prompts = {n: (self.prompt_versions[n], v) for n, v in low.items()}
            self.prompt_versions = {**self.prompt_versions, **low}
        if self.tutor_enrichment and self.prompt_versions["tutor_answer"] < 4:
            raise ValueError("learner-aware brief/deep tutoring requires tutor_answer v4; "
                             "run python scripts/upgrade_tutor_config.py before restarting")
        same_model = (self.gen.name, self.gen.version) == (self.verify.name, self.verify.version)
        if self.verify_min_level >= VerificationLevel.CROSS_MODEL and same_model:
            raise ValueError("VERIFY is the same model as GEN but VERIFY_MIN_LEVEL requires cross_model")
        if self.verify_min_level >= VerificationLevel.CROSS_FAMILY and self.gen.family == self.verify.family:
            raise ValueError("VERIFY_MIN_LEVEL=3 requires GEN and VERIFY from different families")
        own = [r.upper() for r in ("gen", "verify", "vlm", "judge") if (sp := getattr(self, r)) and sp.base_url]
        if own and self.llm_provider != "ollama":
            raise ValueError(f"{own[0]}__BASE_URL needs LLM_PROVIDER=ollama; other providers use LLM_BASE_URL for every role")
        if self.voice_max_seconds < 1 or self.voice_max_mb < 1:
            raise ValueError("VOICE_MAX_SECONDS and VOICE_MAX_MB must be at least 1")
        if not 0 < self.job_heartbeat_seconds * 2 <= self.job_lease_seconds:
            raise ValueError("JOB_HEARTBEAT_SECONDS must be at most half of JOB_LEASE_SECONDS")
        for lo, hi in (self.concept_count_range, self.topic_count_range):
            if not 0 < lo <= hi:
                raise ValueError("count ranges must satisfy 0 < lo <= hi")
        return self
