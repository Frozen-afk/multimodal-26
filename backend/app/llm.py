"""Role-based model access with run recording. SPEC §2.1.

    complete(role, prompt_name, variables, schema) -> Completion   gen / verify / vlm / judge
    embed(texts) -> vectors                                         bge-m3, from the endpoint (Ollama) or in-process
    rerank(query, texts) -> scores                                  bge-reranker-v2-m3, in-process

Code names a role, never a model. Every call writes `model_runs` rows: one per LLM
call, one per embed/rerank batch. A completion whose (model, prompt, input hash)
matches an `ok` run returns the stored output unless `fresh=True`. Verifier calls
always set `fresh=True` so a check is never a replay; `resume=True` reuses only the same job's own run.
"""

import base64
import hashlib
import importlib.util
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import httpx
import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ValidationError

from app import devices, registry
from app.config import Settings
from app.ingest.media import Media
from app.mathcheck import KatexChecker, MathChecker
from app.structured import mode_for, response_format, with_schema_hint

log = logging.getLogger("llm")

EMBED_DIM = 1024          # content_units.embedding is vector(1024); another dimension needs a migration
EMBED_BATCH = 32
T = TypeVar("T", bound=BaseModel)
LLM_ROLES = ("gen", "verify", "vlm", "judge")


class LLMError(RuntimeError):
    """The endpoint or a local model failed; nothing usable came back."""


class InvalidOutput(LLMError):
    """The model answered, but not in the requested schema, even after one retry."""


class DegenerateOutput(InvalidOutput):
    """The endpoint aborted the generation because the model looped (Ollama: "token repeat limit reached"). The call is
    deterministic, so the same request loops again: callers fail closed as for any invalid output, no retry."""


@dataclass
class ChatReply:
    text: str
    tokens_in: int | None = None
    tokens_out: int | None = None


class ChatClient(Protocol):
    def chat(self, *, model: str, messages: list[dict], response_format: dict | None,
             temperature: float, seed: int) -> ChatReply: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


def openai_client(settings: Settings, base_url: str | None = None):
    from openai import OpenAI
    return OpenAI(base_url=base_url or settings.llm_base_url, api_key=settings.llm_api_key, max_retries=2,
                  timeout=settings.llm_timeout_seconds)


def installed_models(client) -> list[str]:
    """Names the endpoint has installed (Ollama: `ollama list`, with `:latest` on untagged ones). Loaded or not."""
    return [x.id for x in client.with_options(timeout=5, max_retries=0).models.list()]


def endpoint_model_status(client, name: str) -> str | None:
    """None when `name` is installed on the endpoint, else the reason it is not usable."""
    try:
        names = installed_models(client)
    except Exception as e:  # noqa: BLE001 - any failure to list means the endpoint is not usable
        return f"endpoint unreachable ({type(e).__name__})"
    if name in names or f"{name}:latest" in names:
        return None
    return f"model {name!r} is not installed on the endpoint (Ollama: ollama pull {name})"


class OpenAIChat:
    """OpenAI-compatible endpoint (vLLM or Ollama). `by_model`: clients of roles with their own BASE_URL."""

    def __init__(self, client, by_model: dict | None = None):
        self._client, self._by_model = client, by_model or {}

    def chat(self, *, model, messages, response_format, temperature, seed) -> ChatReply:
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature, "seed": seed}
        if response_format:
            kwargs["response_format"] = response_format
        r = self._by_model.get(model, self._client).chat.completions.create(**kwargs)
        usage = r.usage
        return ChatReply(r.choices[0].message.content or "",
                         usage.prompt_tokens if usage else None, usage.completion_tokens if usage else None)


def ollama_root(base_url: str) -> str:
    """Native API root: LLM_BASE_URL without the OpenAI-compatible `/v1` suffix."""
    return base_url.rstrip("/").removesuffix("/v1")


class OllamaChat:
    """Ollama's native `/api/chat` (the `/v1` endpoint ignores `/no_think`, so a reasoning model spends its output budget
    thinking and returns empty content). `stream=false`. A request with a response_format sets `think=false` and sends the
    schema through `format`. `/api/show` reports each model's capabilities once: a model that cannot do what the call needs
    fails here, and `think` is only sent to models that support it. A reply with no content (reasoning only, or nothing) is
    an error. Per-role endpoint, timeout, context and output limits come from the role's ModelSpec, found by model name;
    a role with DEVICE=cpu sends num_gpu=0. `http` (tests) serves every role."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self._s, self._http = settings, http
        self._specs = {sp.name: sp for sp in (getattr(settings, r) for r in LLM_ROLES) if sp}
        self._clients: dict[str, httpx.Client] = {}
        self._caps: dict[str, set[str] | None] = {}

    def _client(self, model: str) -> httpx.Client:
        if self._http is not None:
            return self._http
        spec = self._specs.get(model)
        root = ollama_root((spec and spec.base_url) or self._s.llm_base_url)
        if root not in self._clients:
            self._clients[root] = httpx.Client(base_url=root)
        return self._clients[root]

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        r = self._client(body["model"]).post(path, json=body, timeout=timeout)
        if r.status_code >= 400:
            try:
                detail = r.json().get("error", r.text)
            except ValueError:
                detail = r.text
            msg = f"Ollama {path} returned {r.status_code}: {str(detail)[:300]}"
            raise (DegenerateOutput if "token repeat limit" in str(detail) else LLMError)(msg)
        return r.json()

    def capabilities(self, model: str) -> set[str] | None:
        """`/api/show` capabilities (completion, vision, thinking, ...); None when this Ollama does not report them."""
        if model not in self._caps:
            caps = self._post("/api/show", {"model": model}, 30).get("capabilities")
            self._caps[model] = set(caps) if caps is not None else None
        return self._caps[model]

    def chat(self, *, model, messages, response_format, temperature, seed) -> ChatReply:
        spec, st = self._specs.get(model), self._s
        caps = self.capabilities(model)
        msgs = [_native_message(m) for m in messages]
        if caps is not None:
            if "completion" not in caps:
                raise LLMError(f"model {model!r} cannot chat (capabilities: {sorted(caps)})")
            if any("images" in m for m in msgs) and "vision" not in caps:
                raise LLMError(f"model {model!r} has no vision capability (capabilities: {sorted(caps)})")
        body: dict[str, Any] = {
            "model": model, "messages": msgs, "stream": False,
            "options": {"temperature": temperature, "seed": seed,
                        "num_ctx": (spec and spec.num_ctx) or st.llm_num_ctx,
                        "num_predict": (spec and spec.num_predict) or st.llm_num_predict}}
        if spec and spec.device == "cpu":
            body["options"]["num_gpu"] = 0
        if response_format:
            body["format"] = (response_format["json_schema"]["schema"] if response_format["type"] == "json_schema"
                              else "json")
            if caps is not None and "thinking" in caps:
                body["think"] = False
        r = self._post("/api/chat", body, (spec and spec.timeout_seconds) or st.llm_timeout_seconds)
        msg = r.get("message") or {}
        if not (msg.get("content") or "").strip():
            why = "reasoning only, no content" if (msg.get("thinking") or "").strip() else "empty content"
            raise LLMError(f"Ollama returned {why} from {model!r} (done_reason={r.get('done_reason')!r}, "
                           f"eval_count={r.get('eval_count')}): raise num_predict or disable thinking")
        return ChatReply(msg["content"], r.get("prompt_eval_count"), r.get("eval_count"))


def _native_message(m: dict) -> dict:
    """OpenAI message (text, or text + data-URL image parts) to Ollama's {content, images: [base64]}."""
    if isinstance(m["content"], str):
        return m
    parts = m["content"]
    return {"role": m["role"], "content": "".join(p["text"] for p in parts if p["type"] == "text"),
            "images": [p["image_url"]["url"].split(",", 1)[1] for p in parts if p["type"] == "image_url"]}


def make_chat(settings: Settings) -> ChatClient:
    if settings.llm_provider == "ollama":
        return OllamaChat(settings)
    specs = [sp for sp in (getattr(settings, r) for r in LLM_ROLES) if sp and sp.base_url]
    return OpenAIChat(openai_client(settings), {sp.name: openai_client(settings, sp.base_url) for sp in specs})


class EndpointEmbedder:
    """Embeddings from the OpenAI-compatible endpoint (Ollama: `ollama pull bge-m3`, 1024-d dense). Normalised here."""

    def __init__(self, client, name: str):
        self._client, self.name = client, name

    def status(self) -> str | None:
        return endpoint_model_status(self._client, self.name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for d in sorted(self._client.embeddings.create(model=self.name, input=texts).data, key=lambda d: d.index):
            n = math.sqrt(sum(x * x for x in d.embedding)) or 1.0
            out.append([float(x) / n for x in d.embedding])
        return out


class BgeM3Embedder:
    """BAAI/bge-m3 dense vectors (1024-d, normalised) in-process (EMBED_BACKEND=local), loaded on first use (EMBED__DEVICE)."""

    def __init__(self, name: str, device: str = "auto", allow_cpu_fallback: bool = False):
        self.name, self._model = name, None
        self._want, self._fallback, self.device = device, allow_cpu_fallback, None

    def status(self) -> str | None:
        return None if importlib.util.find_spec("FlagEmbedding") else "FlagEmbedding is not installed"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel
            self.device = devices.resolve(self._want, "embed", allow_cpu_fallback=self._fallback)
            self._model = BGEM3FlagModel(self.name, use_fp16=self.device != "cpu", devices=self.device)
        out = self._model.encode(texts, batch_size=EMBED_BATCH, max_length=512)["dense_vecs"]
        return [[float(x) for x in v] for v in out]


class BgeReranker:
    """BAAI/bge-reranker-v2-m3 cross-encoder on RERANK__DEVICE. Scores are sigmoid-normalised to 0..1."""

    def __init__(self, name: str, device: str = "auto", allow_cpu_fallback: bool = False):
        self.name, self._model = name, None
        self._want, self._fallback, self.device = device, allow_cpu_fallback, None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from FlagEmbedding import FlagReranker
            self.device = devices.resolve(self._want, "rerank", allow_cpu_fallback=self._fallback)
            self._model = FlagReranker(self.name, use_fp16=self.device != "cpu", devices=self.device)
        out = self._model.compute_score([[query, t] for t in texts], normalize=True)
        return [float(x) for x in (out if isinstance(out, list) else [out])]


@dataclass
class RunRecord:
    """A model call before it is written. Compute outside a transaction, record inside one."""
    role: str
    params: dict
    input_sha256: str
    output: Any = None
    status: str = "ok"
    error: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    latency_ms: int | None = None
    prompt_id: int | None = None


@dataclass
class Completion:
    output: Any               # BaseModel when a schema was given, else str
    run_id: int
    model_id: int
    reused: bool = False
    text: str = field(default="", repr=False)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def vec_literal(v: list[float]) -> str:
    """pgvector text form, passed as `%s::vector`."""
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


_VAR = re.compile(r"\{\{(\w+)\}\}")


def render(template: str, variables: dict[str, str]) -> list[dict]:
    """Fill {{name}} slots in one pass (values are never re-scanned). A `===USER===` line splits system and user."""
    def fill(text: str) -> str:
        def sub(m: re.Match) -> str:
            if m.group(1) not in variables:
                raise KeyError(f"prompt variable {m.group(1)!r} not supplied")
            return str(variables[m.group(1)])
        return _VAR.sub(sub, text)

    if "\n===USER===\n" in template:
        system, user = template.split("\n===USER===\n", 1)
        return [{"role": "system", "content": fill(system)}, {"role": "user", "content": fill(user)}]
    return [{"role": "user", "content": fill(template)}]


def attach_images(messages: list[dict], images: list[bytes]) -> list[dict]:
    """PNG bytes as data-URL parts of the last message (the OpenAI vision format; Ollama accepts it)."""
    parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode()}}
             for i in images]
    return [*messages[:-1], {"role": messages[-1]["role"],
                             "content": [{"type": "text", "text": messages[-1]["content"]}, *parts]}]


def make_embedder(settings: Settings, client=None) -> Embedder:
    if settings.embed_backend == "endpoint":
        return EndpointEmbedder(client or openai_client(settings, settings.embed.base_url), settings.embed.name)
    return BgeM3Embedder(settings.embed.name, settings.embed.device, settings.allow_cpu_fallback)


def make_reranker(settings: Settings) -> "BgeReranker":
    return BgeReranker(settings.rerank.name, settings.rerank.device, settings.allow_cpu_fallback)


def _escape(m: re.Match) -> str:
    c = m.group(1)
    valid = c in '"\\/bfnrt' or (c == "u" and re.match(r"[0-9a-fA-F]{4}", m.string[m.end():]))
    return m.group(0) if valid else "\\" + m.group(0)


# LaTeX commands whose first letter JSON would read as an escape: `\nabla` is a line break + "abla" after parsing,
# `\theta` a tab + "heta". Commands starting with any other letter are invalid JSON escapes and need no list.
_LATEX_ESCAPE_NAMES = """
    backslash bar because begin beta beth between bf big bigcap bigcirc bigcup bigg biggl biggr bigl bigoplus bigotimes
    bigr bigsqcup bigstar bigtriangledown bigtriangleup biguplus bigvee bigwedge binom blacksquare bmod boldsymbol bot
    bowtie boxed boxplus boxtimes breve bullet
    fbox flat forall frac frak frown
    nabla natural ncong ne nearrow neg neq newline nexists ngeq ni nleq nmid nolimits nonumber not notin nparallel nsim
    nsubseteq nsupseteq nu nwarrow
    rangle rbrace rbrack rceil rfloor rhd rho right rightarrow rightharpoondown rightharpoonup rightleftharpoons
    rightrightarrows rightsquigarrow rm rvert
    tag tan tanh tau tbinom text textbf textit textrm textstyle texttt tfrac therefore theta thickapprox thicksim tilde
    times to top triangle triangleleft triangleq triangleright tt"""
_LATEX_ESCAPES = frozenset(_LATEX_ESCAPE_NAMES.split())
# `$$...$$` / `$...$` inside one raw JSON string: never across an unescaped quote, backslash pairs taken whole. Inline
# math follows the pandoc rule (no space after the opening `$`, none before the closing one, no digit after it), so
# a price ("$5 today, $6 later") neither is math nor shifts the pairing of the formulas after it.
_RAW_MATH = re.compile(r'\$\$(?:\\.|[^$"\\])+?\$\$|\$(?=[^\s$])(?:\\.|[^$"\\])*?(?<=\S)\$(?!\d)')


# The value of a typed math field (`"latex": "..."`, `"symbol": "..."`): raw LaTeX with no `$` around it, so the whole
# string is math.
_RAW_LATEX_FIELD = re.compile(r'"(?:latex|symbol)"\s*:\s*"(?:\\.|[^"\\])*"')


def _latex_escapes(span: re.Match) -> str:
    def keep(m: re.Match) -> str:
        return "\\" + m.group(0) if m.group(1) in _LATEX_ESCAPES else m.group(0)
    return re.sub(r"\\(\\|[A-Za-z]+|.)", keep, span.group(0), flags=re.S)


def _json_text(text: str) -> str:
    """The JSON text of a reply, with LaTeX backslashes made safe before parsing. Nothing is repaired afterwards.
    Inside `$...$` and inside the string of a typed math field (`"latex"`, `"symbol"`) only: a single backslash
    followed by exactly a LaTeX command name that starts with b, f, n, r or t is doubled, so `\\nabla`, `\\neq`, `\\nu`, `\\theta`, `\\frac` keep their backslash; `\\n` before anything else stays a
    line break. Everywhere: a backslash that starts no JSON escape (`\\alpha`, `\\sum`) is doubled. Text outside math
    and JSON that is already correct (`\\\\nabla`) are left unchanged."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # reasoning models (qwen3) may print their thoughts
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    # ponytail: a real line break inside math directly followed by a word that spells a command ("$$a\nu = 1$$" meant
    # as newline + "u") is read as the command. Ask for line breaks as `\\\\` in the prompt if this is ever seen.
    t = _RAW_LATEX_FIELD.sub(_latex_escapes, _RAW_MATH.sub(_latex_escapes, m.group(1) if m else t))
    return re.sub(r"\\(.)", _escape, t, flags=re.S)


def structured_call(chat: ChatClient, *, model: str, messages: list[dict], schema: type[T], mode: str,
                    temperature: float = 0.0, seed: int = 0, label: str = "model", observe=None) -> tuple[T, ChatReply]:
    """One request, validated with Pydantic; one retry that shows the model its validation error. A reply still invalid
    raises InvalidOutput and a transport failure LLMError: callers fail closed. `mode` is `strict` (JSON schema sent
    as response_format) or `json` (JSON mode, schema in the prompt). `observe(attempt, status, reply, error,
    latency_ms, parsed)` is called after every attempt; status is error / invalid_output / ok."""
    if mode == "json":
        messages = with_schema_hint(messages, schema)
    fmt = response_format(schema, mode)
    convo, last_error = list(messages), ""
    for attempt in (1, 2):
        t0 = time.monotonic()
        try:
            reply = chat.chat(model=model, messages=convo, response_format=fmt, temperature=temperature, seed=seed)
        except DegenerateOutput as e:
            if observe:
                observe(attempt, "invalid_output", None, f"{type(e).__name__}: {e}", int((time.monotonic() - t0) * 1000),
                        None)
            raise InvalidOutput(f"{label}: {e}") from e
        except Exception as e:
            if observe:
                observe(attempt, "error", None, f"{type(e).__name__}: {e}", int((time.monotonic() - t0) * 1000), None)
            raise LLMError(f"{label} call failed: {type(e).__name__}: {e}") from e
        latency = int((time.monotonic() - t0) * 1000)
        try:
            parsed = schema.model_validate_json(_json_text(reply.text))
        except ValidationError as e:
            last_error = str(e)
            if observe:
                observe(attempt, "invalid_output", reply, last_error, latency, None)
            convo = [*messages, {"role": "assistant", "content": reply.text}, {
                "role": "user", "content": "Your reply did not match the required JSON schema:\n"
                                           f"{last_error[:1500]}\nReply again with valid JSON only."}]
            continue
        if observe:
            observe(attempt, "ok", reply, None, latency, parsed)
        return parsed, reply
    raise InvalidOutput(f"{label}: output invalid after retry: {last_error[:300]}")


class Models:
    def __init__(self, settings: Settings, pool: ConnectionPool, *, chat: ChatClient | None = None,
                 embedder: Embedder | None = None, reranker: Reranker | None = None, media: Media | None = None,
                 math: MathChecker | None = None):
        self.settings, self.pool = settings, pool
        self._chat, self._embedder, self._reranker, self._media = chat, embedder, reranker, media
        self.math: MathChecker = math or KatexChecker(settings.katex_dir)
        with pool.connection() as conn:
            self.registry = registry.sync(conn, settings)

    # --- backends (lazy, so importing or starting the API never loads a model) ---
    @property
    def chat_client(self) -> ChatClient:
        if self._chat is None:
            self._chat = make_chat(self.settings)
        return self._chat

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = make_embedder(self.settings)
        return self._embedder

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = make_reranker(self.settings)
        return self._reranker

    @property
    def media(self) -> Media:
        if self._media is None:
            self._media = Media.real(self.settings)
        return self._media

    def embedding_status(self) -> str | None:
        """None when embedding can work, else why not. Reads the endpoint's model list; loads nothing."""
        check = getattr(self.embedder, "status", None)
        return check() if check else None

    def model_id(self, role: str) -> int:
        return self.registry.model_ids["parser" if role == "parse" else role]

    def spec(self, role: str):
        return getattr(self.settings, role)

    # --- run recording ---
    def record(self, conn: psycopg.Connection, rec: RunRecord, job_id: int | None = None) -> int:
        return conn.execute(
            """INSERT INTO model_runs (model_id, role, prompt_id, params, input_sha256, output, status, error,
                                       tokens_in, tokens_out, latency_ms, job_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (self.model_id(rec.role), rec.role, rec.prompt_id, Jsonb(rec.params), rec.input_sha256,
             None if rec.output is None else Jsonb(rec.output), rec.status, rec.error,
             rec.tokens_in, rec.tokens_out, rec.latency_ms, job_id)).fetchone()["id"]

    def _record_now(self, rec: RunRecord, conn: psycopg.Connection | None, job_id: int | None) -> int:
        if conn is not None:
            return self.record(conn, rec, job_id)
        with self.pool.connection() as c:
            return self.record(c, rec, job_id)

    def find_run(self, conn: psycopg.Connection, role: str, input_sha256: str, prompt_id: int | None = None,
                 job_id: int | None = None) -> dict | None:
        """The latest `ok` run for this input; only one of `job_id` when given."""
        return conn.execute(
            """SELECT * FROM model_runs WHERE model_id = %s AND prompt_id IS NOT DISTINCT FROM %s
                      AND input_sha256 = %s AND status = 'ok' AND (%s::bigint IS NULL OR job_id = %s)
               ORDER BY id DESC LIMIT 1""",
            (self.model_id(role), prompt_id, input_sha256, job_id, job_id)).fetchone()

    # --- LLM ---
    def complete(self, role: str, prompt_name: str, variables: dict[str, str], schema: type[T] | None = None, *,
                 fresh: bool = False, resume: bool = False, job_id: int | None = None,
                 conn: psycopg.Connection | None = None, temperature: float = 0.0, seed: int = 0,
                 images: list[bytes] | None = None) -> Completion:
        """`resume=True` with `fresh=True`: an `ok` run of this same job is still reused, so a retried attempt keeps
        the checks it already made and never replays another job's."""
        if role not in LLM_ROLES:
            raise ValueError(f"{role!r} is not an LLM role")
        if self.spec(role) is None:
            raise LLMError(f"the {role} role is not configured ({role.upper()}__NAME ...)")
        prompt_id, template = self.registry.prompts[prompt_name]
        messages = render(template, variables)
        model_id = self.model_id(role)
        mode = mode_for(schema, self.settings.structured_output) if schema else None
        params = {"temperature": temperature, "seed": seed, "schema": schema.__name__ if schema else None,
                  "prompt": prompt_name}
        if mode:
            params["mode"] = mode
        if images:   # the run is keyed by the image hashes, so a retried job reuses the stored description
            params["images"] = [hashlib.sha256(i).hexdigest() for i in images]
        input_sha = sha256_json({"messages": messages, "params": params})
        label = f"{role} (model {self.spec(role).name}, prompt {prompt_name} v{self.settings.prompt_versions[prompt_name]})"

        if not fresh or (resume and job_id is not None):
            def lookup(c: psycopg.Connection) -> dict | None:
                return self.find_run(c, role, input_sha, prompt_id, job_id if fresh else None)
            if conn is not None:
                hit = lookup(conn)
            else:
                with self.pool.connection() as c:
                    hit = lookup(c)
            if hit is not None:
                try:
                    out = schema.model_validate(hit["output"]) if schema else hit["output"]["text"]
                    return Completion(out, hit["id"], model_id, reused=True)
                except (ValidationError, KeyError, TypeError):
                    pass  # stored output no longer fits the schema: call the model again

        if images:
            messages = attach_images(messages, images)
        if schema is None:
            t0 = time.monotonic()
            try:
                reply = self.chat_client.chat(model=self.spec(role).name, messages=messages, response_format=None,
                                              temperature=temperature, seed=seed)
            except Exception as e:
                self._record_now(RunRecord(role, {**params, "attempt": 1}, input_sha, status="error",
                                           error=f"{type(e).__name__}: {e}", prompt_id=prompt_id,
                                           latency_ms=int((time.monotonic() - t0) * 1000)), conn, job_id)
                raise LLMError(f"{label} call failed: {type(e).__name__}: {e}") from e
            run_id = self._record_now(RunRecord(
                role, {**params, "attempt": 1}, input_sha, output={"text": reply.text}, tokens_in=reply.tokens_in,
                tokens_out=reply.tokens_out, latency_ms=int((time.monotonic() - t0) * 1000), prompt_id=prompt_id),
                conn, job_id)
            return Completion(reply.text, run_id, model_id, text=reply.text)

        run_ids: list[int] = []

        def observe(attempt, status, reply, error, latency_ms, parsed):
            rec = RunRecord(role, {**params, "attempt": attempt}, input_sha, status=status, prompt_id=prompt_id,
                            latency_ms=latency_ms, error=None if error is None else error[:2000])
            if reply is not None:
                rec.tokens_in, rec.tokens_out = reply.tokens_in, reply.tokens_out
                rec.output = {"text": reply.text[:4000]} if status == "invalid_output" else parsed.model_dump(mode="json")
            run_ids.append(self._record_now(rec, conn, job_id))

        parsed, reply = structured_call(self.chat_client, model=self.spec(role).name, messages=messages, schema=schema,
                                        mode=mode, temperature=temperature, seed=seed, label=label, observe=observe)
        return Completion(parsed, run_ids[-1], model_id, text=reply.text)

    # --- embeddings and reranking ---
    def embed_batches(self, texts: list[str]) -> tuple[list[list[float]], list[RunRecord]]:
        """Embed in batches of 32. No database access: record the returned RunRecords afterwards."""
        vectors: list[list[float]] = []
        recs: list[RunRecord] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i:i + EMBED_BATCH]
            t0 = time.monotonic()
            try:
                out = self.embedder.embed(batch)
            except Exception as e:
                raise LLMError(f"embed failed: {type(e).__name__}: {e}") from e
            if len(out) != len(batch) or any(len(v) != EMBED_DIM for v in out):
                raise LLMError(f"embedder must return {len(batch)} vectors of {EMBED_DIM} dimensions")
            vectors.extend(out)
            recs.append(RunRecord("embed", {"batch_size": len(batch), "dim": EMBED_DIM}, sha256_json(batch),
                                  output={"n": len(batch)}, latency_ms=int((time.monotonic() - t0) * 1000)))
        return vectors, recs

    def embed(self, texts: list[str], *, conn: psycopg.Connection | None = None,
              job_id: int | None = None) -> list[list[float]]:
        vectors, recs = self.embed_batches(texts)
        for rec in recs:
            self._record_now(rec, conn, job_id)
        return vectors

    def rerank(self, query: str, texts: list[str], *, conn: psycopg.Connection | None = None,
               job_id: int | None = None) -> tuple[list[float], int | None]:
        if not texts:
            return [], None
        t0 = time.monotonic()
        try:
            scores = self.reranker.score(query, texts)
        except Exception as e:
            raise LLMError(f"rerank failed: {type(e).__name__}: {e}") from e
        if len(scores) != len(texts):
            raise LLMError("reranker returned the wrong number of scores")
        run_id = self._record_now(
            RunRecord("rerank", {"n": len(texts)}, sha256_json([query, texts]), output={"scores": scores},
                      latency_ms=int((time.monotonic() - t0) * 1000)), conn, job_id)
        return scores, run_id
