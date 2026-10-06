"""Device policy (app/devices.py): physical vs process-visible devices, per-role endpoints, explicit devices for the
in-process models, and the smoke checks that prove where each role ran. No GPU here: nvidia-smi and Ollama are a rig."""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fakes import FakeChat, FakeEmbedder, FakeReranker
from pydantic import ValidationError
from pydantic_settings import SettingsConfigDict

from app import devices, smoke
from app.config import Settings
from app.ingest.media import Transcript, WhisperTranscriber, Word
from app.llm import BgeM3Embedder, BgeReranker, OllamaChat

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30


def spec(kind, name, family, **more):
    return {"kind": kind, "name": name, "family": family, "version": "1", **more}


# --- physical and process-visible devices ---------------------------------------------------------------------------

@pytest.mark.parametrize("device,visible,expected", [
    ("cpu", "", "cpu"), ("cpu", "0,1", "cpu"),
    ("cuda:1", None, "cuda:1"),          # no restriction: CUDA numbers are the physical numbers
    ("cuda:1", "1", "cuda:0"),           # pinned to physical GPU 1: the process calls it cuda:0
    ("cuda:1", "0,1", "cuda:1"), ("cuda:0", "1, 0", "cuda:1")])
def test_physical_device_is_translated_to_the_process_visible_one(device, visible, expected):
    env = {} if visible is None else {"CUDA_VISIBLE_DEVICES": visible}
    assert devices.visible_device(device, env) == expected


@pytest.mark.parametrize("visible", ["", "0"])
def test_a_hidden_gpu_is_an_error_not_a_fallback(visible):
    with pytest.raises(devices.DeviceError, match="physical GPU 1 is not visible"):
        devices.visible_device("cuda:1", {"CUDA_VISIBLE_DEVICES": visible})


@pytest.mark.parametrize("device", ["cuda", "gpu", "cuda:x", "CPU", "auto"])
def test_device_must_be_cpu_or_a_numbered_gpu(make_settings, device):
    with pytest.raises(ValidationError, match="not 'cpu' or 'cuda:N'"):
        make_settings(rerank=spec("reranker", "bge-rr", "bge", device=device))


def test_no_device_is_the_default_and_the_local_example_sets_none(make_settings):
    class Example(Settings):
        model_config = SettingsConfigDict(env_file=ROOT / ".env.example", env_nested_delimiter="__", extra="forbid")

    for s in (make_settings(), Example()):
        for role in devices.ROLES:
            if sp := getattr(s, role):
                assert (sp.device, sp.base_url, sp.compute_type) == (None, None, None)
    assert Example().embed_backend == "endpoint"


def test_kaggle_example_is_the_strict_policy():
    class Kaggle(Settings):
        model_config = SettingsConfigDict(env_file=ROOT / "config/kaggle.env.example", env_nested_delimiter="__",
                                          extra="forbid")

    s = Kaggle()
    assert {r: getattr(s, r).device for r in ("gen", "vlm", "verify", "embed", "rerank", "asr", "parser")} == {
        "gen": "cuda:0", "vlm": "cuda:0", "verify": "cuda:1", "embed": "cpu", "rerank": "cpu", "asr": "cpu",
        "parser": "cpu"}
    assert s.embed_backend == "local" and s.embed.name == "BAAI/bge-m3"          # not the GPU endpoint's bge-m3
    assert s.verify.base_url == "http://127.0.0.1:11435/v1" != s.llm_base_url   # the verifier's own Ollama
    assert s.gen.base_url is None and s.vlm.base_url is None                     # generator and vision share GPU 0's
    assert (s.asr.name, s.asr.compute_type) == ("large-v3", "int8")


def test_describe_names_physical_and_visible_devices(make_settings, monkeypatch):
    s = make_settings(gen=spec("llm", "qwen", "qwen", device="cuda:0"),
                      verify=spec("llm", "gemma", "gemma", device="cuda:1", base_url="http://h:11435/v1"),
                      rerank=spec("reranker", "bge-rr", "bge", device="cpu"), embed_backend="local")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    text = "\n".join(devices.describe(s))
    assert "CUDA_VISIBLE_DEVICES='' (no GPU visible)" in text
    assert "verify gemma: endpoint http://h:11435/v1, physical cuda:1" in text
    assert "rerank bge-rr: in-process, physical cpu, visible here as cpu" in text
    assert "embed  bge-m3: in-process, not assigned (library default)" in text
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert "physical GPU 1 = cuda:0" in devices.describe(s)[0]
    with pytest.raises(devices.DeviceError):   # an in-process model on a GPU this process cannot see: startup fails
        devices.describe(make_settings(rerank=spec("reranker", "bge-rr", "bge", device="cuda:0")))


# --- a role's own endpoint --------------------------------------------------------------------------------------------

def test_a_role_with_its_own_base_url_is_called_there(make_settings):
    seen = []

    def server(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.url.port, request.url.path, json.loads(request.content)["model"]))
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    s = make_settings(llm_base_url="http://gpu0:11434/v1", verify=spec("llm", "gemma", "gemma", base_url="http://gpu1:11435/v1"))
    chat = OllamaChat(s, httpx.Client(base_url="http://gpu0:11434", transport=httpx.MockTransport(server)))
    for model in ("qwen", "gemma"):
        chat.chat(model=model, messages=[{"role": "user", "content": "hi"}], response_format=None, temperature=0, seed=0)
    assert seen == [("gpu0", 11434, "/api/show", "qwen"), ("gpu0", 11434, "/api/chat", "qwen"),
                    ("gpu1", 11435, "/api/show", "gemma"), ("gpu1", 11435, "/api/chat", "gemma")]


def test_a_role_endpoint_needs_the_ollama_provider(make_settings):
    with pytest.raises(ValidationError, match="VERIFY__BASE_URL needs LLM_PROVIDER=ollama"):
        make_settings(llm_provider="openai", verify=spec("llm", "gemma", "gemma", base_url="http://h/v1"))


# --- in-process models are loaded on exactly their device -----------------------------------------------------------

@pytest.fixture
def libs(monkeypatch):
    """Stand-ins for FlagEmbedding and faster-whisper that record how each model was constructed."""
    made = {}

    def recorder(key, **methods):
        def init(self, name, **kw):
            made[key] = kw
        return type(key, (), {"__init__": init, **methods})

    flag = types.ModuleType("FlagEmbedding")
    flag.BGEM3FlagModel = recorder("embed", encode=lambda self, texts, **kw: {"dense_vecs": [[0.0] for _ in texts]})
    flag.FlagReranker = recorder("rerank", compute_score=lambda self, pairs, **kw: [0.5 for _ in pairs])
    whisper = types.ModuleType("faster_whisper")
    whisper.WhisperModel = recorder("asr", transcribe=lambda self, path, **kw: ([], SimpleNamespace(language="en")))
    monkeypatch.setitem(sys.modules, "FlagEmbedding", flag)
    monkeypatch.setitem(sys.modules, "faster_whisper", whisper)
    monkeypatch.setattr("app.llm._has_cuda", lambda: True)
    return made


def load(device, compute_type=None):
    BgeM3Embedder("m", device).embed(["a"])
    BgeReranker("m", device).score("q", ["a"])
    WhisperTranscriber("m", device, compute_type).transcribe(Path("a.wav"))


def test_cpu_policy_loads_every_in_process_model_on_the_cpu_even_when_a_gpu_is_visible(libs, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    load("cpu", "int8")
    assert libs == {"embed": {"use_fp16": False, "devices": "cpu"}, "rerank": {"use_fp16": False, "devices": "cpu"},
                    "asr": {"device": "cpu", "compute_type": "int8"}}


def test_gpu_policy_uses_the_process_visible_index(libs, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    load("cuda:1")
    assert libs == {"embed": {"use_fp16": True, "devices": "cuda:0"}, "rerank": {"use_fp16": True, "devices": "cuda:0"},
                    "asr": {"device": "cuda", "device_index": 0}}
    with pytest.raises(devices.DeviceError):
        BgeReranker("m", "cuda:0").score("q", ["a"])


def test_without_a_device_the_local_profile_loads_as_before(libs):
    load(None)
    assert libs == {"embed": {"use_fp16": True}, "rerank": {"use_fp16": True}, "asr": {}}


# --- violations ---------------------------------------------------------------------------------------------------------

FULL = {"size": 4 * GIB, "size_vram": 4 * GIB}


@pytest.mark.parametrize("device,before,after,loaded,expected", [
    ("cuda:0", {0: 10, 1: 10}, {0: 4106, 1: 10}, FULL, None),
    ("cuda:0", {0: 6000, 1: 10}, {0: 4106, 1: 10}, FULL, None),                    # the vision model's memory was still draining
    ("cuda:1", {0: 10, 1: 10}, {0: 4106, 1: 10}, FULL, "physical GPU 1 holds 10 MiB"),
    ("cuda:1", {0: 10, 1: 10}, {0: 4106, 1: 10}, FULL, "unexpected allocation on physical GPU 0: +4096 MiB"),
    ("cuda:0", {0: 10, 1: 10}, {0: 2058, 1: 10}, {"size": 4 * GIB, "size_vram": 2 * GIB}, "fell back to the CPU"),
    ("cuda:0", {0: 10, 1: 10}, {0: 10, 1: 10}, {"size": 4 * GIB, "size_vram": 0}, "fell back to the CPU"),
    ("cuda:2", {0: 10, 1: 10}, {0: 10, 1: 10}, FULL, "physical GPU 2 does not exist"),
    ("cuda:0", {}, {}, FULL, "nvidia-smi is not available"),
    ("cpu", {0: 10, 1: 10}, {0: 10, 1: 2300}, None, "unexpected allocation on physical GPU 1: +2290 MiB"),
    ("cpu", {0: 10, 1: 10}, {0: 60, 1: 10}, None, None),                           # nvidia-smi jitter
    ("cpu", {0: 10, 1: 10}, {0: 10, 1: 10}, {"size": GIB, "size_vram": GIB}, "holds 1024 MiB of it in VRAM"),
    ("cpu", {}, {}, None, None),                                                   # no GPU exists: nothing to misuse
    ("cuda:0", {0: 10}, {0: 10}, None, "nothing was allocated on physical GPU 0"),  # in-process model, silent CPU fallback
    ("cuda:0", {0: 10}, {0: 1500}, None, None)])
def test_violations(device, before, after, loaded, expected):
    bad = devices.violations(device, before, after, loaded)
    assert (bad == []) if expected is None else any(expected in b for b in bad), bad


# --- smoke: each role checked on its own ------------------------------------------------------------------------------

MODEL_MIB = 4096


class Rig:
    """Two GPUs, an Ollama per endpoint and nvidia-smi. `place` is where a model really lands: a physical GPU, or None
    for the CPU. It stands in for the chat client, the Ollama probe and gpu_used."""

    def __init__(self, place):
        self.place, self.used, self.resident, self.log = place, {0: 10, 1: 10}, {}, []
        self.chat = FakeChat()
        real = self.chat.chat

        def chat(*, model, **kw):
            self.resident[model] = self.place[model]
            if self.place[model] is not None:
                self.used[self.place[model]] += MODEL_MIB
            self.log.append(("chat", model, dict(self.used)))
            return real(model=model, **kw)
        self.chat.chat = chat

    def gpu_used(self):
        return dict(self.used)

    def _endpoint(self, spec):
        return {m for m in self.resident if (m == "gemma") == bool(spec.base_url)}   # only the verifier has its own

    def unload_all(self, spec):
        for m in self._endpoint(spec):
            if (gpu := self.resident.pop(m)) is not None:
                self.used[gpu] -= MODEL_MIB

    def loaded(self, spec):
        if spec.name not in self.resident:
            return None
        return {"name": spec.name, "size": MODEL_MIB << 20,
                "size_vram": 0 if self.resident[spec.name] is None else MODEL_MIB << 20}


class Speech:
    def transcribe(self, path):
        return Transcript([Word(0.0, 0.5, "hello")], "en")


@pytest.fixture
def policy(make_settings, tmp_path, monkeypatch):
    """The Kaggle policy, a rig with every model where the policy wants it, and run() -> {check name: Check}."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    s = make_settings(gen=spec("llm", "qwen", "qwen", device="cuda:0"), vlm=spec("vlm", "qwen-vl", "qwen", device="cuda:0"),
                      verify=spec("llm", "gemma", "gemma", device="cuda:1", base_url="http://127.0.0.1:11435/v1"),
                      embed=spec("embedder", "BAAI/bge-m3", "bge", device="cpu"), embed_backend="local",
                      rerank=spec("reranker", "bge-rr", "bge", device="cpu"),
                      asr=spec("asr", "large-v3", "whisper", device="cpu"), judge=None)
    rig = Rig({"qwen": 0, "qwen-vl": 0, "gemma": 1})
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    b = smoke.Backends(lambda: ["qwen", "gemma", "qwen-vl"], rig.chat, FakeEmbedder(), FakeReranker(), Speech(),
                       rig.gpu_used, rig)
    monkeypatch.setattr("importlib.util.find_spec", lambda n, *a: object())
    return SimpleNamespace(settings=s, rig=rig, b=b,
                           run=lambda **kw: {c.name: c for c in smoke.run_checks(s, b, audio, **kw)})


def test_smoke_proves_every_role_on_its_device(policy):
    r = policy.run()
    assert all(c.ok for c in r.values()), [c for c in r.values() if not c.ok]
    assert {n: r[n].device for n in ("generator", "vision", "verifier", "embedding", "reranker", "asr")} == {
        "generator": "cuda:0", "vision": "cuda:0", "verifier": "cuda:1", "embedding": "cpu", "reranker": "cpu", "asr": "cpu"}
    assert "[ran on physical cuda:1]" in r["verifier"].detail and "[ran on physical cpu]" in r["asr"].detail
    assert r["ollama"].device is None and r["generator"].gpu == {"before": {0: 10, 1: 10}, "after": {0: 4106, 1: 10}}
    assert r["verifier"].gpu["after"] == {0: 4106, 1: 4106}
    # the vision model replaced the generator on GPU 0: the two were never resident together, the verifier stayed on GPU 1
    assert policy.rig.log[-1] == ("chat", "qwen-vl", {0: 4106, 1: 4106}) and policy.rig.resident == {"gemma": 1, "qwen-vl": 0}


def test_smoke_fails_the_verifier_on_the_generators_gpu(policy):
    policy.rig.place["gemma"] = 0
    r = policy.run()
    assert not r["verifier"].ok and "device policy cuda:1 violated" in r["verifier"].detail
    assert "unexpected allocation on physical GPU 0" in r["verifier"].detail
    assert all(c.ok for n, c in r.items() if n != "verifier")   # roles are judged independently


def test_smoke_fails_a_gpu_model_that_fell_back_to_the_cpu(policy):
    policy.rig.place["qwen"] = None
    r = policy.run()
    assert not r["generator"].ok and "fell back to the CPU" in r["generator"].detail and r["vision"].ok


def test_smoke_fails_a_cpu_role_that_allocated_on_a_gpu(policy):
    def on_gpu(query, texts):
        policy.rig.used[1] += 2300
        return [0.9, 0.1]
    policy.b.reranker = SimpleNamespace(score=on_gpu)
    r = policy.run()
    assert not r["reranker"].ok and "unexpected allocation on physical GPU 1: +2300 MiB" in r["reranker"].detail
    assert r["embedding"].ok and r["asr"].ok


def test_smoke_cannot_pass_a_gpu_role_without_nvidia_smi_or_without_ollama(policy):
    policy.b.gpu_used = dict
    r = policy.run()
    assert not r["generator"].ok and "nvidia-smi is not available" in r["generator"].detail and r["reranker"].ok
    policy.b.ollama = None
    assert "cannot be proven on a non-Ollama endpoint" in policy.run()["verifier"].detail


def test_smoke_only_runs_the_named_checks_and_reports_each_as_it_finishes(policy):
    seen = []
    assert list(policy.run(only={"verifier", "asr"}, on_check=seen.append)) == ["verifier", "asr"] == [c.name for c in seen]
    assert [m for _, m, _ in policy.rig.log] == ["gemma"]
    with pytest.raises(SystemExit):
        smoke.main(["--only", "nope"])
