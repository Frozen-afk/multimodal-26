"""Deployment profiles: local (zero or one GPU, one endpoint) and kaggle (two GPUs, one service per GPU). SPEC §2.4.

No GPU, model or Ollama here: GPU counts, nvidia-smi output and HTTP replies are mocked; the launcher's process handling
runs real (tiny) child processes."""

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from app import devices
from app.config import Settings
from app.llm import OllamaChat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import kaggle_stack as ks  # noqa: E402

GPUS2 = "0, Tesla T4, 15360, 15000\n1, Tesla T4, 15360, 14800\n"


def model(kind, name, family, **kw):
    return {"kind": kind, "name": name, "family": family, "version": "1", **kw}


def kaggle(**over):
    gpu0, gpu1 = "http://127.0.0.1:11434/v1", "http://127.0.0.1:11435/v1"
    base = {"deployment_profile": "kaggle",
            "gen": model("llm", "qwen", "qwen", base_url=gpu0, device="cuda:0"),
            "vlm": model("vlm", "qwen-vl", "qwen", base_url=gpu0, device="cuda:0"),
            "verify": model("llm", "gemma", "gemma", base_url=gpu1, device="cuda:1"),
            "embed": model("embedder", "bge-m3", "bge", base_url=gpu1, device="cuda:1"),
            "rerank": model("reranker", "bge-rr", "bge", device="cuda:1"),
            "asr": model("asr", "large-v3", "whisper", device="cuda:1")}
    return {**base, **over}


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(ks, "WORK", tmp_path / "work")
    return tmp_path / "work"


# --- local profile -----------------------------------------------------------------------------------------------------

def test_local_needs_no_per_role_service_and_routes_every_role_to_one_endpoint(make_settings):
    s = make_settings()
    assert s.deployment_profile == "local" and not any(getattr(s, r).base_url for r in ("gen", "verify", "vlm", "embed"))
    chat = OllamaChat(s)
    roots = {str(chat._client(getattr(s, r).name).base_url) for r in ("gen", "verify", "vlm")}
    assert roots == {"http://localhost:1"}
    assert {s.base_url(r) for r in ("gen", "verify", "vlm", "embed")} == {s.llm_base_url}


@pytest.mark.parametrize(("count", "want"), [(0, "cpu"), (1, "cuda:0")])
def test_local_auto_runs_with_zero_or_one_gpu(count, want, caplog):
    with caplog.at_level(logging.WARNING, "devices"):
        assert devices.resolve("auto", "rerank", allow_cpu_fallback=False, count=count, visible=None) == want
    assert ("running on the CPU" in caplog.text) == (count == 0)   # never silent


def test_local_role_endpoint_and_cpu_placement_are_configurable(make_settings):
    s = make_settings(verify=model("llm", "gemma", "gemma", base_url="http://other:9/v1", device="cpu"))
    seen = []

    def server(request):
        body = json.loads(request.content)
        seen.append((str(request.url), body))
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    chat = OllamaChat(s)
    for root in ("http://localhost:1", "http://other:9"):
        chat._clients[root] = httpx.Client(base_url=root, transport=httpx.MockTransport(server))
    chat.chat(model="gemma", messages=[{"role": "user", "content": "x"}], response_format=None, temperature=0, seed=0)
    chat.chat(model="qwen", messages=[{"role": "user", "content": "x"}], response_format=None, temperature=0, seed=0)
    calls = [(url, b["options"].get("num_gpu")) for url, b in seen if url.endswith("/api/chat")]
    assert calls == [("http://other:9/api/chat", 0), ("http://localhost:1/api/chat", None)]


def test_local_rejects_pinning_an_ollama_role_to_a_gpu(make_settings):
    with pytest.raises(ValidationError, match="needs one service per GPU"):
        make_settings(gen=model("llm", "qwen", "qwen", device="cuda:0"))
    with pytest.raises(ValidationError, match="must be auto, cpu, cuda or cuda:N"):
        make_settings(rerank=model("reranker", "bge-rr", "bge", device="gpu"))


def test_run_local_refuses_a_kaggle_file_and_a_missing_file(tmp_path):
    k = tmp_path / "k.env"
    k.write_text("DEPLOYMENT_PROFILE=kaggle\n")
    for env_file, msg in ((k, "is a kaggle profile"), (tmp_path / "none.env", "cp config/local.env.example")):
        p = subprocess.run(["bash", str(ROOT / "scripts/run_local.sh")], capture_output=True, text=True,
                           env={**os.environ, "APP_ENV_FILE": str(env_file)})
        assert p.returncode == 1 and msg in p.stderr


# --- kaggle profile: settings ------------------------------------------------------------------------------------------

def test_kaggle_settings_accept_the_two_gpu_layout(make_settings):
    s = make_settings(**kaggle())
    assert (s.gen.device, s.vlm.device, s.verify.device) == ("cuda:0", "cuda:0", "cuda:1")
    assert s.base_url("gen") == s.base_url("vlm") != s.base_url("verify")


@pytest.mark.parametrize(("over", "msg"), [
    ({"verify": model("llm", "gemma", "gemma", device="cuda:1")}, "needs VERIFY__BASE_URL"),
    ({"vlm": model("vlm", "qwen-vl", "qwen", base_url="http://127.0.0.1:11435/v1", device="cuda:0")},
     "VLM__BASE_URL must be the generator's service"),
    ({"verify": model("llm", "gemma", "gemma", base_url="http://127.0.0.1:11434/v1", device="cuda:1")},
     "separate service"),
    ({"gen": model("llm", "qwen", "qwen", base_url="http://127.0.0.1:11434/v1", device="cuda:1")},
     "GEN__DEVICE must be cuda:0"),
    ({"verify": model("llm", "gemma", "gemma", base_url="http://127.0.0.1:11435/v1", device="cuda:0")},
     "VERIFY__DEVICE must be cuda:1"),
    ({"verify": model("llm", "qwen-big", "qwen", base_url="http://127.0.0.1:11435/v1", device="cuda:1")},
     "different model families"),
    ({"asr": model("asr", "large-v3", "whisper", device="auto")}, "explicit, never auto"),
    ({"asr": model("asr", "large-v3", "whisper", device="cuda:0")}, "sees one GPU"),
    ({"embed": model("embedder", "bge-m3", "bge", base_url="http://127.0.0.1:11435/v1", device="cuda:0")},
     "EMBED__DEVICE must be cuda:1"),
])
def test_kaggle_settings_refuse_a_wrong_layout(make_settings, over, msg):
    with pytest.raises(ValidationError, match=msg):
        make_settings(**kaggle(**over))


def test_example_files_are_valid_and_local_matches_the_root_example():
    assert (ROOT / "config/local.env.example").read_text() == (ROOT / ".env.example").read_text()
    local = Settings(_env_file=ROOT / "config/local.env.example")
    k = Settings(_env_file=ROOT / "config/kaggle.env.example")
    assert local.deployment_profile == "local" and k.deployment_profile == "kaggle"
    assert k.gen.family != k.verify.family and not k.allow_cpu_fallback and not local.allow_cpu_fallback
    # Everything except the deployment keys is the same application configuration.
    a, b = ks.read_env(ROOT / ".env.example"), ks.read_env(ROOT / "config/kaggle.env.example")
    deploy = {"DATABASE_URL", "DATA_DIR", "LLM_BASE_URL", "LLM_TIMEOUT_SECONDS", "DEPLOYMENT_PROFILE"}
    assert {k_: v for k_, v in a.items() if k_ not in deploy} == {
        k_: v for k_, v in b.items() if k_ not in deploy and "__BASE_URL" not in k_ and "__DEVICE" not in k_}


def test_app_env_file_selects_the_settings_file_and_ignores_dot_env(tmp_path):
    (tmp_path / ".env").write_text((ROOT / "config/local.env.example").read_text())
    kfile = tmp_path / "kaggle.env"
    kfile.write_text((ROOT / "config/kaggle.env.example").read_text())
    code = "from app.config import Settings; s = Settings(); print(s.deployment_profile, s.data_dir)"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("APP_", "DEPLOYMENT_"))}
    out = [subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True,
                          env={**env, **extra}).stdout.split() for extra in ({}, {"APP_ENV_FILE": str(kfile)})]
    assert out == [["local", "./data"], ["kaggle", "/kaggle/working/study-companion/data"]]


# --- devices: fallback follows the configuration, never silent ---------------------------------------------------------

def test_explicit_gpu_maps_through_cuda_visible_devices():
    assert devices.resolve("cuda:1", "asr", allow_cpu_fallback=False, count=1, visible="1") == "cuda:0"
    assert devices.resolve("cuda:1", "asr", allow_cpu_fallback=False, count=2, visible=None) == "cuda:1"
    assert devices.resolve("cuda", "asr", allow_cpu_fallback=False, count=1, visible="0") == "cuda:0"
    assert devices.resolve("cpu", "asr", allow_cpu_fallback=False, count=2, visible="0,1") == "cpu"


def test_missing_gpu_fails_unless_fallback_is_allowed_and_then_warns(caplog):
    with pytest.raises(devices.DeviceError, match="ALLOW_CPU_FALLBACK=true"):
        devices.resolve("cuda:1", "rerank", allow_cpu_fallback=False, count=1, visible="0")
    with pytest.raises(devices.DeviceError, match="sees 0 CUDA GPU"):
        devices.resolve("cuda", "asr", allow_cpu_fallback=False, count=0, visible="")
    with caplog.at_level(logging.WARNING, "devices"):
        assert devices.resolve("cuda:1", "rerank", allow_cpu_fallback=True, count=1, visible="0") == "cpu"
    assert "ALLOW_CPU_FALLBACK=true: running on the CPU" in caplog.text


def test_in_process_models_load_on_the_resolved_device(monkeypatch):
    import types

    from app.ingest.media import WhisperTranscriber
    from app.llm import BgeReranker
    made = {}
    monkeypatch.setitem(sys.modules, "FlagEmbedding", types.SimpleNamespace(
        FlagReranker=lambda name, **kw: made.setdefault("rerank", kw) and types.SimpleNamespace(
            compute_score=lambda pairs, normalize: [0.9])))
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(
        WhisperModel=lambda name, **kw: made.setdefault("asr", kw) and types.SimpleNamespace(
            transcribe=lambda p, word_timestamps: ([], None))))
    monkeypatch.setattr(devices, "cuda_count", lambda: 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    r = BgeReranker("bge-rr", "cuda:1")
    r.score("q", ["t"])
    WhisperTranscriber("large-v3", "cuda:1").transcribe(Path("x.wav"))
    assert made["rerank"] == {"use_fp16": True, "devices": "cuda:0"} and r.device == "cuda:0"
    assert made["asr"] == {"device": "cuda", "device_index": 0}
    monkeypatch.setattr(devices, "cuda_count", lambda: 0)
    with pytest.raises(Exception, match="ALLOW_CPU_FALLBACK"):
        BgeReranker("bge-rr", "cuda:1").score("q", ["t"])


# --- kaggle launcher ---------------------------------------------------------------------------------------------------

def example_cfg():
    return ks.read_env(ROOT / "config/kaggle.env.example")


def test_launcher_refuses_fewer_than_two_gpus():
    for text in ("", "0, Tesla P100-PCIE-16GB, 16384, 16000\n"):
        with pytest.raises(ks.LaunchError, match=r"needs two visible CUDA GPUs.*GPU T4 x2.*run_local\.sh"):
            ks.check_gpus(ks.parse_gpus(text), set())
    ks.check_gpus(ks.parse_gpus(GPUS2), set())


def test_launcher_checks_the_free_vram_of_each_gpu_separately():
    low = "0, Tesla T4, 15360, 15000\n1, Tesla T4, 15360, 2048\n"
    with pytest.raises(ks.LaunchError, match=r"GPU 1 .* 2.0 GiB free; ollama-verify needs 4"):
        ks.check_gpus(ks.parse_gpus(low), set())
    ks.check_gpus(ks.parse_gpus(low), {"ollama-verify"})   # restart: its own models hold that memory


def test_run_fails_on_one_gpu_before_installing_or_starting_anything(work, monkeypatch):
    done = []
    monkeypatch.setattr(ks, "detect_gpus", lambda: ks.parse_gpus("0, Tesla T4, 15360, 15000\n"))
    for step in ("install", "validate_settings", "start_postgres", "start", "prepare_models", "smoke"):
        monkeypatch.setattr(ks, step, lambda *a, _s=step, **k: done.append(_s))
    assert ks.main(["run"]) == 1 and done == []


def test_plan_pins_generator_and_vlm_to_gpu0_and_verifier_to_gpu1():
    cfg = example_cfg()
    p = ks.plan(cfg)
    assert (p["ollama-gen"]["gpu"], p["ollama-verify"]["gpu"]) == ("0", "1")
    assert {r: ks.role_service(cfg, r) for r in ("gen", "vlm", "verify", "embed")} == {
        "gen": "ollama-gen", "vlm": "ollama-gen", "verify": "ollama-verify", "embed": "ollama-verify"}
    with pytest.raises(ks.LaunchError, match="GEN__DEVICE must be cuda:0"):
        ks.plan({**cfg, "GEN__DEVICE": "cuda:1", "VERIFY__DEVICE": "cuda:0"})
    with pytest.raises(ks.LaunchError, match="DEPLOYMENT_PROFILE='local'"):
        ks.plan(ks.read_env(ROOT / "config/local.env.example"))


def test_each_process_sees_only_its_assigned_gpu():
    p = ks.plan(example_cfg())
    envs = {name: ks.service_env(name, p) for name in ks.SERVICES}
    assert {n: e["CUDA_VISIBLE_DEVICES"] for n, e in envs.items()} == {
        "ollama-gen": "0", "ollama-verify": "1", "api": "1", "worker": "1", "frontend": ""}
    assert all(e["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" for e in envs.values())
    assert envs["ollama-gen"]["OLLAMA_HOST"] == "127.0.0.1:11434" and envs["ollama-gen"]["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert envs["ollama-verify"]["OLLAMA_HOST"] == "127.0.0.1:11435"
    assert envs["api"]["APP_ENV_FILE"] == str(ks.env_file())
    cpu = ks.plan({**example_cfg(), "RERANK__DEVICE": "cpu", "ASR__DEVICE": "cpu"})
    assert ks.service_env("worker", cpu)["CUDA_VISIBLE_DEVICES"] == ""


def test_started_process_really_gets_only_its_gpu(work):
    p = ks.plan(example_cfg())
    code = "import os; print('CVD=' + os.environ['CUDA_VISIBLE_DEVICES'])"
    for name in ("ollama-gen", "ollama-verify"):
        ks.start(name, [sys.executable, "-c", code], cwd=work.parent, env=ks.service_env(name, p))
    for name, gpu in (("ollama-gen", "0"), ("ollama-verify", "1")):
        for _ in range(100):
            if f"CVD={gpu}" in ks.tail(name):
                break
            time.sleep(0.05)
        assert f"CVD={gpu}\n" in ks.tail(name)
    assert ks.load_state()["ollama-gen"]["gpu"] == "0" and ks.load_state()["ollama-verify"]["gpu"] == "1"


def test_kaggle_config_lives_under_work_and_is_never_overwritten(work):
    dot_env = ROOT / ".env"
    before = dot_env.read_bytes() if dot_env.exists() else None
    cfg = ks.load_config()
    assert ks.env_file() == work / "kaggle.env" and cfg["DEPLOYMENT_PROFILE"] == "kaggle"
    ks.env_file().write_text(ks.env_file().read_text() + "ASR__DEVICE=cpu\n")
    assert ks.load_config()["ASR__DEVICE"] == "cpu"   # the user's edit survives a restart
    assert (dot_env.read_bytes() if dot_env.exists() else None) == before


def test_model_placement_on_cpu_fails_unless_allowed(monkeypatch):
    p = ks.plan(example_cfg())
    settings = {"gen": {"name": "qwen3:4b"}, "vlm": {"name": "qwen2.5vl:7b"}, "verify": {"name": "gemma3:4b"},
                "embed": {"name": "bge-m3"}, "embed_backend": "endpoint", "allow_cpu_fallback": False}
    calls = []

    def fake(vram):
        def http_json(url, body=None, timeout=10):
            calls.append(url)
            if url.endswith("/api/tags"):
                return {"models": [{"name": f"{m}:latest"} for m in ("qwen3:4b", "qwen2.5vl:7b", "gemma3:4b", "bge-m3")]}
            if url.endswith("/api/embed"):
                return {"embeddings": [[0.0] * 1024]}
            if url.endswith("/api/ps"):
                return {"models": [{"name": f"{s['name']}:latest", "size": 100, "size_vram": vram}
                                   for s in settings.values() if isinstance(s, dict)]}
            return {}
        return http_json

    monkeypatch.setattr(ks, "http_json", fake(100))
    ks.prepare_models(example_cfg(), settings, p)
    assert [c.rsplit(":", 1)[1] for c in calls if c.endswith("/api/generate")] == [
        "11434/api/generate", "11434/api/generate", "11435/api/generate"]
    for vram in (0, 60):
        monkeypatch.setattr(ks, "http_json", fake(vram))
        with pytest.raises(ks.LaunchError, match=r"on the CPU.*ALLOW_CPU_FALLBACK=true"):
            ks.prepare_models(example_cfg(), settings, p)
    ks.prepare_models(example_cfg(), {**settings, "allow_cpu_fallback": True}, p)   # explicit: warns, continues


def test_start_is_restart_safe_and_status_and_stop_follow_the_processes(work, capsys):
    env = ks.base_env("")
    pid = ks.start("worker", [sys.executable, "-c", "import time; time.sleep(60)"], cwd=work.parent, env=env)
    assert ks.start("worker", ["false"], cwd=work.parent, env=env) == pid      # running: not started twice
    assert ks.pid_of("worker") == pid and (work / "run/worker.pid").exists() and (work / "logs/worker.log").exists()
    assert ks.main(["status"]) == 1       # the other services are stopped
    out = capsys.readouterr().out
    assert f"worker         running  pid {pid}" in out and "api            STOPPED" in out
    assert ks.main(["stop", "--no-backup"]) == 0
    assert ks.pid_of("worker") is None and not (work / "run/worker.pid").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert "worker: stopped" in capsys.readouterr().out
    assert ks.main(["stop"]) == 0          # idempotent


def test_a_reused_pid_is_not_mistaken_for_the_service(work):
    (work / "run").mkdir(parents=True)
    (work / "run/api.pid").write_text(f"{os.getpid()} 1")    # this live process, another start time
    assert ks.pid_of("api") is None


def test_run_starts_everything_in_order_with_health_checks(work, monkeypatch):
    order = []
    work.mkdir()
    text = (ROOT / "config/kaggle.env.example").read_text()
    (work / "kaggle.env").write_text(text.replace("DATA_DIR=/kaggle/working/study-companion/data", f"DATA_DIR={work}/data"))
    monkeypatch.setattr(ks, "detect_gpus", lambda: ks.parse_gpus(GPUS2))
    monkeypatch.setattr(ks, "install", lambda: order.append("install"))
    monkeypatch.setattr(ks, "validate_settings", lambda: order.append("settings") or {
        r: {"name": r} for r in ("gen", "vlm", "verify", "embed")} | {"embed_backend": "endpoint",
                                                                       "allow_cpu_fallback": False})
    monkeypatch.setattr(ks, "start_postgres", lambda cfg: order.append("postgres"))
    monkeypatch.setattr(ks, "prepare_models", lambda *a: order.append("models"))
    monkeypatch.setattr(ks, "start", lambda name, cmd, **kw: order.append(
        (name, kw["env"]["CUDA_VISIBLE_DEVICES"], kw.get("health"))) or 1)
    monkeypatch.setattr(ks, "http", lambda url, body=None, timeout=10: (200, "{}"))
    monkeypatch.setattr(ks, "wait_http", lambda url, name, timeout=180: order.append(("wait", url)))
    monkeypatch.setattr(ks, "pid_of", lambda name: 1)
    monkeypatch.setattr(ks, "build_frontend", lambda: order.append("build"))
    monkeypatch.setattr(ks, "smoke", lambda p: order.append("smoke"))
    monkeypatch.setattr(ks.time, "sleep", lambda s: None)
    assert ks.main(["run"]) == 0
    assert order == [
        "install", "settings", "postgres",
        ("ollama-gen", "0", "http://127.0.0.1:11434/api/version"),
        ("ollama-verify", "1", "http://127.0.0.1:11435/api/version"),
        "models",
        ("api", "1", "http://127.0.0.1:8000/health"),
        ("worker", "1", None),
        "build",
        ("frontend", "", "http://127.0.0.1:4173/"),
        ("wait", "http://127.0.0.1:4173/api/health"),
        "smoke"]
