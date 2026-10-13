"""Ollama native /api/chat: structured output through `format`, thinking off, capabilities from /api/show, reasoning-only
replies as provider errors, per-role limits, timeout recovery and model-run reuse across retries. No server: httpx mock."""

import base64
import json

import httpx
import pytest
from app.llm import DegenerateOutput, LLMError, Models, OllamaChat, OpenAIChat, make_chat, ollama_root
from app.models import SufficiencyCheck

VARS = {"question": "q", "passages": "[U1] p"}
OK = {"message": {"role": "assistant", "content": '{"sufficient": true}'}, "prompt_eval_count": 3, "eval_count": 4}


class Server:
    """Fake Ollama: `caps` per model, queued /api/chat replies (dict, or an exception to raise)."""

    def __init__(self, caps=("completion", "thinking"), replies=()):
        self.caps, self.replies, self.chats, self.shows = caps, list(replies), [], []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/show":
            self.shows.append(body["model"])
            caps = self.caps[body["model"]] if isinstance(self.caps, dict) else self.caps
            return httpx.Response(200, json={"capabilities": list(caps)})
        self.chats.append(body | {"_timeout": request.extensions["timeout"]["read"]})
        r = self.replies.pop(0) if self.replies else OK
        if isinstance(r, Exception):
            raise r
        return httpx.Response(200, json=r)


@pytest.fixture
def ollama(stack):
    def make(server: Server, **settings):
        for k, v in settings.items():
            setattr(stack.settings, k, v)
        chat = OllamaChat(stack.settings, httpx.Client(base_url="http://x", transport=httpx.MockTransport(server)))
        return Models(stack.settings, stack.pool, chat=chat)
    return make


def runs(conn):
    return [r["status"] for r in conn.execute("SELECT status FROM model_runs WHERE role = 'verify' ORDER BY id").fetchall()]


def test_native_structured_call(ollama):
    srv = Server()
    out = ollama(srv).complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert out.output.sufficient is True
    (req,) = srv.chats
    assert req["stream"] is False and req["think"] is False
    assert req["format"]["type"] == "object" and "sufficient" in req["format"]["properties"]   # schema, not "json"
    assert req["options"]["num_ctx"] == 8192 and req["options"]["num_predict"] == 4096 and "response_format" not in req
    assert req["messages"][-1]["role"] == "user"


def test_ollama_reply_keeps_provider_timings(make_settings):
    reply = {**OK, "total_duration": 2_000_000_000, "load_duration": 400_000_000,
             "prompt_eval_duration": 300_000_000, "eval_duration": 1_200_000_000, "done_reason": "stop"}
    srv = Server(replies=[reply])
    chat = OllamaChat(make_settings(), httpx.Client(base_url="http://x", transport=httpx.MockTransport(srv)))
    got = chat.chat(model="gemma", messages=[{"role": "user", "content": "hello"}],
                    response_format=None, temperature=0, seed=0)
    assert got.timing == {key: reply[key] for key in (
        "total_duration", "load_duration", "prompt_eval_duration", "eval_duration", "done_reason")}


def test_optional_keep_alive_does_not_change_default_request(make_settings):
    srv = Server()
    settings = make_settings()
    chat = OllamaChat(settings, httpx.Client(base_url="http://x", transport=httpx.MockTransport(srv)))
    chat.chat(model="gemma", messages=[{"role": "user", "content": "hello"}],
              response_format=None, temperature=0, seed=0)
    assert "keep_alive" not in srv.chats[-1]
    settings.llm_keep_alive = "5m"
    chat.chat(model="gemma", messages=[{"role": "user", "content": "hello"}],
              response_format=None, temperature=0, seed=0)
    assert srv.chats[-1]["keep_alive"] == "5m"


def test_provider_timings_are_recorded_without_changing_reuse_key(ollama, conn):
    srv = Server(replies=[{**OK, "load_duration": 700_000_000, "total_duration": 1_000_000_000,
                           "done_reason": "stop"}])
    models = ollama(srv)
    first = models.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    again = models.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    row = conn.execute("SELECT params, input_sha256 FROM model_runs WHERE id = %s", (first.run_id,)).fetchone()
    assert row["params"]["timing"]["load_duration"] == 700_000_000
    assert row["params"]["timing"]["done_reason"] == "stop"
    assert again.reused and again.run_id == first.run_id and len(srv.chats) == 1


def test_json_mode_sends_format_json(ollama, stack):
    stack.settings.structured_output = "json"
    srv = Server()
    ollama(srv).complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert srv.chats[0]["format"] == "json" and srv.chats[0]["think"] is False


def test_plain_call_has_no_format_or_think(ollama):
    srv = Server(replies=[{"message": {"content": "hi"}}])
    assert ollama(srv).complete("verify", "sufficiency", VARS).output == "hi"
    assert "format" not in srv.chats[0] and "think" not in srv.chats[0]


def test_think_only_sent_to_models_with_the_capability(ollama):
    srv = Server(caps=("completion",))
    ollama(srv).complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert "think" not in srv.chats[0] and "format" in srv.chats[0]


def test_capabilities_are_fetched_once_per_model(ollama):
    srv = Server()
    m = ollama(srv)
    m.complete("verify", "sufficiency", VARS, SufficiencyCheck, fresh=True)
    m.complete("verify", "sufficiency", VARS, SufficiencyCheck, fresh=True)
    assert srv.shows == ["gemma"] and len(srv.chats) == 2


def test_model_without_completion_is_rejected_and_recorded(ollama, conn):
    srv = Server(caps=("embedding",))
    with pytest.raises(LLMError, match="cannot chat"):
        ollama(srv).complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert srv.chats == [] and runs(conn) == ["error"]


def test_images_need_vision(ollama):
    srv = Server(caps=("completion",))
    with pytest.raises(LLMError, match="no vision capability"):
        ollama(srv).complete("vlm", "describe_figure", {"context": "c"}, images=[b"\x89PNG"])
    assert srv.chats == []
    srv = Server(caps=("completion", "vision"), replies=[{"message": {"content": "a chart"}}])
    assert ollama(srv).complete("vlm", "describe_figure", {"context": "c"}, images=[b"\x89PNG"]).output == "a chart"
    assert srv.chats[0]["messages"][-1]["images"] == [base64.b64encode(b"\x89PNG").decode()]
    assert isinstance(srv.chats[0]["messages"][-1]["content"], str)


@pytest.mark.parametrize("message, why", [
    ({"content": "", "thinking": "let me think..."}, "reasoning only"),
    ({"content": "  "}, "empty content"),
    ({}, "empty content")])
def test_reasoning_only_or_empty_reply_is_a_provider_error(ollama, conn, message, why):
    srv = Server(replies=[{"message": message, "done_reason": "length", "eval_count": 4096}])
    with pytest.raises(LLMError, match=why):
        ollama(srv).complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert len(srv.chats) == 1 and runs(conn) == ["error"]   # a provider error is not a validation retry


def test_http_error_carries_ollama_message(ollama):
    class Bad(Server):
        def __call__(self, request):
            return httpx.Response(400, json={"error": "does not support thinking"})
    with pytest.raises(LLMError, match="does not support thinking"):
        ollama(Bad()).complete("verify", "sufficiency", VARS, SufficiencyCheck)


def test_token_repeat_abort_is_invalid_output_naming_role_model_and_prompt(ollama, conn):
    """Observed in production: gemma3:4b on verify_prereqs, `500 prediction aborted, token repeat limit reached`.
    The model looped, so it is an invalid output (callers fail closed), not a transport error that kills the job."""
    class Looping(Server):
        def __call__(self, request):
            if request.url.path == "/api/chat":
                self.chats.append(json.loads(request.content))
                return httpx.Response(500, json={"error": "prediction aborted, token repeat limit reached"})
            return super().__call__(request)
    srv = Looping()
    with pytest.raises(DegenerateOutput, match=r"verify \(model gemma, prompt sufficiency v1\).*token repeat limit"):
        ollama(srv).complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert len(srv.chats) == 1 and runs(conn) == ["invalid_output"]       # deterministic: not resent


def test_per_role_limits(ollama, stack):
    stack.settings.verify = stack.settings.verify.model_copy(update={"timeout_seconds": 11, "num_ctx": 2048, "num_predict": 99})
    srv = Server()
    m = ollama(srv, llm_timeout_seconds=300)
    m.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    m.complete("gen", "sufficiency", VARS, SufficiencyCheck)
    v, g = srv.chats
    assert (v["_timeout"], v["options"]["num_ctx"], v["options"]["num_predict"]) == (11, 2048, 99)
    assert (g["_timeout"], g["options"]["num_ctx"], g["options"]["num_predict"]) == (300, 8192, 4096)


def test_timeout_is_an_error_run_and_the_next_call_recovers(ollama, conn):
    srv = Server(replies=[httpx.ReadTimeout("slow"), OK])
    m = ollama(srv)
    with pytest.raises(LLMError, match="ReadTimeout"):
        m.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert m.complete("verify", "sufficiency", VARS, SufficiencyCheck).output.sufficient is True
    assert runs(conn) == ["error", "ok"]


def test_retry_reuses_completed_runs(ollama, conn):
    """A job that times out on its second call is retried: the first call is replayed from model_runs, not repeated."""
    srv = Server(replies=[OK, httpx.ReadTimeout("slow"), OK])
    m = ollama(srv)
    other = {"question": "z", "passages": "[U1] p"}

    def job():
        a = m.complete("verify", "sufficiency", VARS, SufficiencyCheck)
        b = m.complete("verify", "sufficiency", other, SufficiencyCheck)
        return a, b

    with pytest.raises(LLMError):
        job()
    a, b = job()
    assert a.reused and not b.reused
    assert len(srv.chats) == 3 and runs(conn) == ["ok", "error", "ok"]


def test_provider_selection(stack):
    assert isinstance(make_chat(stack.settings), OllamaChat)
    stack.settings.llm_provider = "openai"
    assert isinstance(make_chat(stack.settings), OpenAIChat)
    assert ollama_root("http://h:11434/v1/") == ollama_root("http://h:11434") == "http://h:11434"
