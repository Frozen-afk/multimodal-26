"""Settings from environment (.env). Declarative; loaded once at startup. SPEC §2.

Models are configured per role with explicit name, family and version; code asks
for a role, never a model name. Prompt versions are pinned here; at startup each
(prompt, version) template hash is checked against the `prompts` table.
Thresholds are not configured here: they are calibrated per model and stored in
the `thresholds` table. The values below are provisional fallbacks only.
"""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.devices import DEVICE_PATTERN
from app.models import VerificationLevel

# Every prompt the code loads. Each must have a pinned version below.
PROMPT_NAMES = (
    "extract_concepts", "canonicalize", "group_topics", "propose_prereqs",
    "verify_prereqs", "answer", "verify_claims", "sufficiency", "gen_question",
    "blind_answer", "mark_keypoints", "pick_misconception", "describe_figure",
    "translate", "judge_relevance", "classify_query", "tutor_answer", "verify_enrichment",
    "repair_lesson", "repair_equation",
)
# Pinned version per prompt unless PROMPT_VERSIONS says otherwise. A template edit is a new file and a bump here.
DEFAULT_PROMPT_VERSIONS = {**dict.fromkeys(PROMPT_NAMES, 1), "tutor_answer": 3}
# Where `node_modules/katex` lives: the frontend's own copy, so the server and the browser parse with one KaTeX.
DEFAULT_KATEX_DIR = str(Path(__file__).resolve().parents[2] / "frontend")


# faster-whisper accepts a size name, a local path or a Hugging Face repo id ("owner/name"); nothing else.
WHISPER_SIZES = frozenset({
    "tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v1", "large-v2", "large-v3",
    "large", "turbo", "large-v3-turbo", "distil-small.en", "distil-medium.en", "distil-large-v2", "distil-large-v3",
    "distil-large-v3.5"})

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
    # Endpoint of this role (LLM/VLM roles, and the embedder with EMBED_BACKEND=endpoint); unset = LLM_BASE_URL.
    base_url: str | None = None
    # auto, cpu, cuda or cuda:N (app/devices.py). Ollama roles: where their service runs; `cpu` sends num_gpu=0.
    device: str = "auto"

    @model_validator(mode="after")
    def _asr_name(self) -> "ModelSpec":
        if self.kind == "asr" and self.name not in WHISPER_SIZES and "/" not in self.name:
            raise ValueError(f"ASR name {self.name!r} is not a faster-whisper size (e.g. large-v3), local path or "
                             "repo id (e.g. Systran/faster-whisper-large-v3)")
        if not DEVICE_PATTERN.fullmatch(self.device):
            raise ValueError(f"DEVICE {self.device!r} must be auto, cpu, cuda or cuda:N")
        return self


class Settings(BaseSettings):
    # APP_ENV_FILE selects the settings file (scripts/run_kaggle.sh uses its own under /kaggle/working); default ./.env.
    model_config = SettingsConfigDict(env_file=os.environ.get("APP_ENV_FILE", ".env"), env_nested_delimiter="__",
                                      extra="forbid")

    # local: one endpoint for every role, zero or one GPU. kaggle: two GPUs, the generator and VLM on a service pinned to
    # GPU 0 and the verifier on a service pinned to GPU 1 (checked in _check_kaggle; scripts/run_kaggle.sh starts them).
    deployment_profile: Literal["local", "kaggle"] = "local"
    # An in-process model whose configured GPU is not visible fails, unless this is true (then CPU, with a warning).
    allow_cpu_fallback: bool = False

    database_url: str
    data_dir: str = "./data"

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

    def base_url(self, role: str) -> str:
        spec = getattr(self, role)
        return (spec and spec.base_url) or self.llm_base_url

    def warnings(self) -> list[str]:
        """Conditions that make results untrustworthy: shown in /ready, the logs and evaluation provenance."""
        return [PROVISIONAL_WARNING] if self.allow_provisional_thresholds else []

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
        if self.deployment_profile == "kaggle":
            self._check_kaggle()
        else:
            for role in ("gen", "verify", "vlm", "judge"):
                spec = getattr(self, role)
                if spec and spec.device not in ("auto", "cpu"):
                    raise ValueError(f"{role.upper()}__DEVICE={spec.device}: an Ollama role is auto or cpu in the local "
                                     "profile; pinning a model to a GPU needs one service per GPU (DEPLOYMENT_PROFILE=kaggle)")
        return self

    def _check_kaggle(self) -> None:
        def url(role: str) -> str:
            return self.base_url(role).rstrip("/")
        for role in ("gen", "verify", "vlm"):
            if not getattr(self, role).base_url:
                raise ValueError(f"DEPLOYMENT_PROFILE=kaggle needs {role.upper()}__BASE_URL (one service per GPU)")
        if url("vlm") != url("gen"):
            raise ValueError("DEPLOYMENT_PROFILE=kaggle: VLM__BASE_URL must be the generator's service (GPU 0)")
        if url("verify") == url("gen"):
            raise ValueError("DEPLOYMENT_PROFILE=kaggle: VERIFY__BASE_URL must be a separate service from GEN__BASE_URL")
        want = {"gen": "cuda:0", "vlm": "cuda:0", "verify": "cuda:1"}
        for role, device in want.items():
            if getattr(self, role).device != device:
                raise ValueError(f"DEPLOYMENT_PROFILE=kaggle: {role.upper()}__DEVICE must be {device}")
        if self.gen.family == self.verify.family:
            raise ValueError("DEPLOYMENT_PROFILE=kaggle: GEN and VERIFY must be different model families")
        in_process = ["rerank", "asr"] + (["embed"] if self.embed_backend == "local" else [])
        for role in in_process:
            if getattr(self, role).device not in ("cpu", "cuda:0", "cuda:1"):
                raise ValueError(f"DEPLOYMENT_PROFILE=kaggle: {role.upper()}__DEVICE must be cpu, cuda:0 or cuda:1 "
                                 "(explicit, never auto)")
        gpus = {getattr(self, r).device for r in in_process} - {"cpu"}
        if len(gpus) > 1:
            raise ValueError(f"DEPLOYMENT_PROFILE=kaggle: the in-process models ({', '.join(in_process)}) share the "
                             f"API/worker process, which sees one GPU; they name {sorted(gpus)}")
        if self.embed_backend == "endpoint":
            service = {url("gen"): "cuda:0", url("verify"): "cuda:1"}.get(url("embed"))
            if service is None:
                raise ValueError("DEPLOYMENT_PROFILE=kaggle: EMBED__BASE_URL must be the GEN or the VERIFY service")
            if self.embed.device != service:
                raise ValueError(f"DEPLOYMENT_PROFILE=kaggle: EMBED__DEVICE must be {service}, the GPU of its service")
