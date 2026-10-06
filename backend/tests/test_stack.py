"""The Ollama test stack: ASR name, optional judge, provisional-threshold warning, bge-m3 readiness, endpoint embedder,
and the real-stack smoke command (run here against the deterministic fakes and a fake endpoint)."""

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import FakeChat, FakeEmbedder, FakeReranker
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import smoke
from app.config import PROVISIONAL_WARNING
from app.ingest.media import Transcript, Word
from app.llm import EMBED_DIM, EndpointEmbedder, LLMError, Models, make_embedder
from app.main import create_app

ROOT = Path(__file__).resolve().parents[2]


def spec(kind, name, family, version="1"):
    return {"kind": kind, "name": name, "family": family, "version": version}


# --- configuration -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["large-v3", "base.en", "turbo", "Systran/faster-whisper-large-v3", "/models/whisper"])
def test_valid_whisper_names(make_settings, name):
    assert make_settings(asr=spec("asr", name, "whisper")).asr.name == name


@pytest.mark.parametrize("name", ["faster-whisper-large-v3", "whisper", "large-v4"])
def test_invalid_whisper_names_fail_at_startup(make_settings, name):
    with pytest.raises(ValidationError, match="not a faster-whisper size"):
        make_settings(asr=spec("asr", name, "whisper"))


def test_example_env_is_the_ollama_stack():
    """.env.example parses into Settings and names exactly the intended stack, with explicit family and version."""
    from pydantic_settings import SettingsConfigDict

    from app.config import Settings

    class Example(Settings):
        model_config = SettingsConfigDict(env_file=ROOT / ".env.example", env_nested_delimiter="__", extra="forbid")

    s = Example()
    got = {r: (getattr(s, r).name, getattr(s, r).family, bool(getattr(s, r).version)) for r in
           ("gen", "verify", "vlm", "embed", "rerank", "asr")}
    assert got == {"gen": ("qwen3:4b", "qwen", True), "verify": ("gemma3:4b", "gemma", True),
                   "vlm": ("qwen2.5vl:7b", "qwen", True), "embed": ("bge-m3", "bge", True),
                   "rerank": ("BAAI/bge-reranker-v2-m3", "bge", True), "asr": ("large-v3", "whisper", True)}
    assert s.judge is None and s.allow_provisional_thresholds is False and s.llm_base_url.startswith("http://localhost:11434")
    assert s.embed_backend == "endpoint" and s.structured_output == "auto" and s.warnings() == []


def test_provisional_thresholds_default_off_and_warn_when_on(make_settings):
    assert make_settings().allow_provisional_thresholds is False and make_settings().warnings() == []
    assert make_settings(allow_provisional_thresholds=True).warnings() == [PROVISIONAL_WARNING]


def test_judge_is_optional(stack, make_settings, conn):
    s = make_settings(judge=None)
    assert s.judge is None
    models = Models(s, stack.pool, chat=stack.chat)
    assert "judge" not in models.registry.model_ids
    with pytest.raises(LLMError, match="judge role is not configured"):
        models.complete("judge", "judge_relevance", {"items": "x"})


# --- readiness: embedding --------------------------------------------------------------------------------------------

class FakeEndpoint:
    """Stands in for the OpenAI client of an Ollama endpoint."""

    def __init__(self, names=(), down=False, vector=(3.0, 4.0)):
        self.names, self.down, self.vector = list(names), down, vector
        self.models = SimpleNamespace(list=self._list)
        self.embeddings = SimpleNamespace(create=self._create)

    def with_options(self, **_kw):
        return self

    def _list(self):
        if self.down:
            raise ConnectionError("refused")
        return [SimpleNamespace(id=n) for n in self.names]

    def _create(self, model, input):
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=list(self.vector)) for i in reversed(range(len(input)))])


def test_endpoint_embedder_normalises_and_keeps_order():
    e = EndpointEmbedder(FakeEndpoint(["bge-m3:latest"]), "bge-m3")
    assert e.embed(["a", "b"]) == [[0.6, 0.8], [0.6, 0.8]]


def test_embedder_status_reports_missing_unreachable_and_ok():
    assert EndpointEmbedder(FakeEndpoint(["bge-m3:latest"]), "bge-m3").status() is None
    assert EndpointEmbedder(FakeEndpoint(["bge-m3"]), "bge-m3").status() is None
    assert "ollama pull bge-m3" in EndpointEmbedder(FakeEndpoint(["qwen3:4b"]), "bge-m3").status()
    assert "unreachable" in EndpointEmbedder(FakeEndpoint(down=True), "bge-m3").status()


def test_embed_backend_selects_the_embedder(make_settings):
    assert isinstance(make_embedder(make_settings(), FakeEndpoint()), EndpointEmbedder)
    assert make_embedder(make_settings(embed_backend="local")).__class__.__name__ == "BgeM3Embedder"


def ready_client(dsn, make_settings, embedder, **over):
    s = make_settings(database_url=dsn, **over)
    return TestClient(create_app(s, lambda st, pool: Models(st, pool, chat=FakeChat(), embedder=embedder, reranker=FakeReranker())))


def test_ready_reports_components_and_no_warnings(dsn, make_settings):
    with ready_client(dsn, make_settings, FakeEmbedder()) as client:
        r = client.get("/ready")
        assert r.status_code == 200 and r.json() == {"status": "ready", "warnings": [],
                                                      "components": {"database": "ok", "embedding": "ok"}}


def test_ready_503_when_bge_m3_is_not_installed(dsn, make_settings):
    emb = EndpointEmbedder(FakeEndpoint(["qwen3:4b", "gemma3:4b"]), "bge-m3")
    with ready_client(dsn, make_settings, emb) as client:
        r = client.get("/ready")
        body = r.json()
        assert r.status_code == 503 and body["status"] == "unavailable"
        assert "ollama pull bge-m3" in body["detail"] and body["components"]["database"] == "ok"
        assert body["components"]["embedding"].startswith("unavailable: model 'bge-m3'")
        assert client.get("/health").status_code == 200


def test_ready_shows_and_logs_the_provisional_warning(dsn, make_settings, caplog):
    with caplog.at_level(logging.WARNING, logger="api"), \
            ready_client(dsn, make_settings, FakeEmbedder(), allow_provisional_thresholds=True) as client:
        assert client.get("/ready").json()["warnings"] == [PROVISIONAL_WARNING]
    assert PROVISIONAL_WARNING in caplog.text


def test_readiness_check_loads_nothing_and_needs_no_other_model(make_settings):
    """Only the model list is read: no generation, no embedding call, and no other role has to be installed."""
    ep = FakeEndpoint(["bge-m3:latest"])
    ep.embeddings = SimpleNamespace(create=lambda **_: pytest.fail("readiness must not run the model"))
    assert EndpointEmbedder(ep, "bge-m3").status() is None


def test_provenance_carries_the_warning_and_a_missing_judge(stack, conn, make_settings):
    sys.path.insert(0, str(ROOT / "eval"))
    import common
    for allow, judge in ((True, None), (False, spec("llm", "llama", "llama"))):
        s = make_settings(allow_provisional_thresholds=allow, judge=judge)
        prov = common.provenance(conn, s, provider="real", seeds={})
        assert prov["warnings"] == s.warnings() and prov["allow_provisional_thresholds"] is allow
        assert (prov["judge"] is None) == (judge is None) and ("judge" in prov["models"]) == (judge is not None)
        st = common.status(prov)
        assert st["warnings"] == s.warnings() and ("WARNING" in common.banner(st)) == allow


# --- smoke command ---------------------------------------------------------------------------------------------------

class Speech:
    def transcribe(self, path):
        return Transcript([Word(0.0, 0.5, "hello"), Word(0.5, 1.0, "world")], "en")


def backends(names=("qwen3:4b", "gemma3:4b", "qwen2.5vl:7b", "bge-m3:latest"), **over):
    b = smoke.Backends(lambda _url: list(names), FakeChat(), FakeEmbedder(), FakeReranker(), Speech())
    for k, v in over.items():
        setattr(b, k, v)
    return b


@pytest.fixture
def audio(tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(b"RIFF")
    return p


@pytest.fixture(autouse=True)
def packages_present(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n in ("FlagEmbedding", "faster_whisper") else real(n, *a))


def by_name(results):
    return {c.name: c for c in results}


def stack_settings(make_settings, **over):
    base = {"gen": spec("llm", "qwen3:4b", "qwen"), "verify": spec("llm", "gemma3:4b", "gemma"),
            "vlm": spec("vlm", "qwen2.5vl:7b", "qwen"), "embed": spec("embedder", "bge-m3", "bge"), "judge": None}
    return make_settings(**{**base, **over})


def test_smoke_passes_all_checks_with_the_fakes(make_settings, audio):
    results = smoke.run_checks(stack_settings(make_settings), backends(), audio)
    assert [c.name for c in results] == ["ollama", "models", "generator", "verifier", "vision", "embedding", "reranker", "asr"]
    assert all(c.ok for c in results), [c for c in results if not c.ok]
    r = by_name(results)
    assert "judge not configured" in r["models"].detail and "mode=strict" in r["generator"].detail
    assert "mode=json" in r["vision"].detail and f"{EMBED_DIM} dimensions" in r["embedding"].detail


def test_smoke_runs_the_real_prompts_with_the_real_schemas(make_settings, audio):
    b = backends()
    smoke.run_checks(stack_settings(make_settings), b, audio)
    assert [(c["model"], c["schema"]) for c in b.chat.calls] == [
        ("qwen3:4b", "UnitConcepts"), ("gemma3:4b", "SufficiencyCheck"), ("qwen2.5vl:7b", "FigureDescription")]
    assert len(b.chat.images) == 1 and b.chat.images[0].startswith(b"\x89PNG")


def test_smoke_reports_bge_m3_missing_instead_of_failing_later(make_settings, audio):
    s = stack_settings(make_settings)
    emb = EndpointEmbedder(FakeEndpoint(["qwen3:4b", "gemma3:4b", "qwen2.5vl:7b"]), "bge-m3")
    r = by_name(smoke.run_checks(s, backends(("qwen3:4b", "gemma3:4b", "qwen2.5vl:7b"), embedder=emb), audio))
    assert not r["models"].ok and "EMBED=bge-m3 at http://localhost:1/v1 (ollama pull bge-m3)" in r["models"].detail
    assert not r["embedding"].ok and "ollama pull bge-m3" in r["embedding"].detail
    assert r["generator"].ok and r["asr"].ok       # the other checks still run


def test_smoke_flags_wrong_embedding_dimension(make_settings, audio):
    bad = SimpleNamespace(embed=lambda t: [[0.0] * 768 for _ in t])
    r = by_name(smoke.run_checks(stack_settings(make_settings), backends(embedder=bad), audio))
    assert not r["embedding"].ok and "768 dimensions, expected 1024" in r["embedding"].detail


def test_smoke_requires_a_verifier_of_another_family(make_settings, audio):
    s = stack_settings(make_settings, verify=spec("llm", "qwen3:8b", "qwen"), verify_min_level=2)
    r = by_name(smoke.run_checks(s, backends(("qwen3:4b", "qwen3:8b", "qwen2.5vl:7b", "bge-m3")), audio))
    assert not r["verifier"].ok and "not a separate model family" in r["verifier"].detail


def test_smoke_asr_needs_an_audio_sample_and_reports_endpoint_outage(make_settings, tmp_path):
    def down(_url):
        raise ConnectionError("refused")
    r = by_name(smoke.run_checks(stack_settings(make_settings), backends(installed=down), None))
    assert not r["ollama"].ok and "endpoint unreachable" in r["models"].detail
    assert not r["asr"].ok and "pass --audio" in r["asr"].detail
    assert not smoke.run_checks(stack_settings(make_settings), backends(), tmp_path / "missing.wav")[-1].ok


def test_smoke_reranker_must_rank_the_relevant_passage_first(make_settings, audio):
    flat = SimpleNamespace(score=lambda q, texts: [0.5 for _ in texts])
    r = by_name(smoke.run_checks(stack_settings(make_settings), backends(reranker=flat), audio))
    assert not r["reranker"].ok and "irrelevant" in r["reranker"].detail


def test_smoke_cli_exit_code_and_json(make_settings, audio, monkeypatch, capsys):
    s = stack_settings(make_settings, allow_provisional_thresholds=True)
    monkeypatch.setattr(smoke, "Settings", lambda: s)
    monkeypatch.setattr(smoke, "real_backends", lambda _s: backends())
    assert smoke.main(["--audio", str(audio)]) == 0
    out = capsys.readouterr().out
    assert "WARNING" in out and "smoke passed" in out and "no quality, calibration or evaluation claim" in out
    monkeypatch.setattr(smoke, "real_backends", lambda _s: backends(("qwen3:4b",)))
    assert smoke.main(["--audio", str(audio), "--json"]) == 1
    assert {c["name"]: c["ok"] for c in json.loads(capsys.readouterr().out)}["models"] is False
