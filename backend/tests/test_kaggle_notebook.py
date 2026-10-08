"""kaggle/StudyCompanion.ipynb runtime configuration: kaggle.env sync, the .env symlink, the exported environment, the
checksum restart and the agreement check. Cell 1 is executed for real against a temporary /kaggle/working; the API and
worker are stand-in processes that load the app's real Settings from the .env symlink, as the real ones do."""

import ast
import json
import os
import re
import shutil
import sys
import types
from pathlib import Path

import pytest

from app.config import PROVISIONAL_WARNING, Settings

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = json.loads((ROOT / "kaggle/StudyCompanion.ipynb").read_text())
KEY = "ALLOW_PROVISIONAL_THRESHOLDS"
# Stand-in API/worker: the real Settings from cwd/.env plus the environment, warnings logged like app.worker does.
SERVICE = ("import logging, time\n"
           "logging.basicConfig(level=logging.INFO)\n"
           "from app.config import Settings\n"
           "for w in Settings().warnings():\n"
           "    logging.warning(w)\n"
           "time.sleep(300)\n")


def cell(cid):
    return "".join(next(c for c in NOTEBOOK["cells"] if c["id"] == cid)["source"])


class Resp:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


@pytest.fixture
def nb(tmp_path, monkeypatch):
    """Cell 1's namespace, with /kaggle/working under tmp_path and a fake `requests` serving /ready."""
    monkeypatch.setenv("SC_KAGGLE_WORKING", str(tmp_path / "working"))
    monkeypatch.setenv("SC_KAGGLE_CACHE", str(tmp_path / "cache"))
    saved = dict(os.environ)
    (tmp_path / "working/repo/config").mkdir(parents=True)
    shutil.copy(ROOT / "config/kaggle.env.example", tmp_path / "working/repo/config/kaggle.env.example")
    ready = {"status": 200, "body": {"status": "ready", "warnings": [PROVISIONAL_WARNING]}}
    fake = types.ModuleType("requests")
    fake.RequestException = OSError
    fake.get = lambda url, **kw: Resp(ready["status"], ready["body"])
    monkeypatch.setitem(sys.modules, "requests", fake)
    ns = {"__name__": "notebook"}
    exec(compile(cell("c02"), "cell-1", "exec"), ns)
    ns["VPY"] = Path(sys.executable)   # settings_keys() asks the app's Settings in this interpreter
    ns["service_spec"] = lambda name: ([sys.executable, "-c", SERVICE], ns["REPO"], ns["app_env"](), None)
    ns["ready"] = ready
    yield ns
    for name in ns["ENV_SERVICES"]:
        ns["stop"](name)
    os.environ.clear()
    os.environ.update(saved)


def text(ns):
    return ns["RUNTIME_ENV"].read_text()


def backups(ns):
    return sorted(ns["WORK"].glob("kaggle.env.bak-*"))


def test_cell_1_creates_the_runtime_env_with_the_override(nb):
    env = nb["parse_env"](text(nb))
    assert env[KEY] == "true" and os.environ[KEY] == "true"
    assert nb["RUNTIME_ENV"] == nb["WORKING"] / "study-companion/kaggle.env"


def test_stale_false_env_is_repaired_and_custom_settings_kept(nb):
    stale = (ROOT / "config/kaggle.env.example").read_text()
    stale = stale.replace(f"{KEY}=true", f"{KEY}=false").replace("LLM_NUM_CTX=8192", "LLM_NUM_CTX=16384")
    stale = stale.replace("DATABASE_URL=postgresql://tutor:tutor@127.0.0.1", "DATABASE_URL=postgresql://old@10.0.0.9")
    stale = re.sub(r"(?m)^JOB_POLL_SECONDS=.*\n", "", stale) + "DEPLOYMENT_PROFILE=kaggle\nGEN__NUM_CTX=12288\n"
    nb["RUNTIME_ENV"].write_text(stale)

    values = nb["sync_runtime_env"]()
    assert values[KEY] == "true" and os.environ[KEY] == "true"
    assert values["LLM_NUM_CTX"] == "16384" and values["GEN__NUM_CTX"] == "12288"   # user overrides kept
    assert values["DATABASE_URL"] == "postgresql://tutor:tutor@127.0.0.1:5432/tutor"   # required: from the template
    assert values["JOB_POLL_SECONDS"] == "1.0"                                        # missing: added
    assert "DEPLOYMENT_PROFILE" not in values and "DEPLOYMENT_PROFILE" not in os.environ
    assert "# disabled by the notebook, not a setting of this code version: DEPLOYMENT_PROFILE=kaggle" in text(nb)
    assert [b.read_text() for b in backups(nb)] == [stale]
    assert Settings(_env_file=nb["REPO"] / ".env").allow_provisional_thresholds is True

    before = text(nb)
    nb["sync_runtime_env"]()   # idempotent
    assert text(nb) == before and len(backups(nb)) == 1


def test_override_to_true_wins_over_a_user_edit_and_follows_the_notebook_setting(nb):
    nb["RUNTIME_ENV"].write_text(text(nb).replace(f"{KEY}=true", f"{KEY}=false"))
    assert nb["sync_runtime_env"]()[KEY] == "true"
    nb["KAGGLE_DEV_OVERRIDES"] = {KEY: "false"}   # cell 1 edited: calibrated thresholds required
    assert nb["sync_runtime_env"]()[KEY] == "false" and os.environ[KEY] == "false"
    nb["KAGGLE_DEV_OVERRIDES"] = {KEY: "true"}
    assert nb["sync_runtime_env"]()[KEY] == "true" and os.environ[KEY] == "true"


def test_removed_key_is_unexported(nb):
    nb["RUNTIME_ENV"].write_text(text(nb) + "GEN__NUM_CTX=12288\n")
    nb["sync_runtime_env"]()
    assert os.environ["GEN__NUM_CTX"] == "12288"
    nb["RUNTIME_ENV"].write_text(text(nb).replace("GEN__NUM_CTX=12288\n", ""))
    nb["sync_runtime_env"]()
    assert "GEN__NUM_CTX" not in os.environ


def test_dotenv_is_a_symlink_to_the_runtime_env(nb):
    dot = nb["REPO"] / ".env"
    assert dot.is_symlink() and dot.resolve() == nb["RUNTIME_ENV"].resolve()
    dot.unlink()
    dot.write_text("OLD=1\n")   # a .env written by an older notebook
    nb["sync_runtime_env"]()
    assert dot.is_symlink() and dot.resolve() == nb["RUNTIME_ENV"].resolve()
    assert [b.read_text() for b in nb["REPO"].glob(".env.bak-*")] == ["OLD=1\n"]
    dot.unlink()
    dot.symlink_to(nb["REPO"] / "elsewhere.env")
    nb["sync_runtime_env"]()
    assert dot.resolve() == nb["RUNTIME_ENV"].resolve()


def test_restart_after_checksum_change(nb):
    pids = {n: nb["start"](n) for n in ("api", "worker")}
    assert nb["stale_services"]() == []
    nb["RUNTIME_ENV"].write_text(text(nb).replace("LLM_NUM_CTX=8192", "LLM_NUM_CTX=4096"))
    nb["sync_runtime_env"]()
    assert nb["stale_services"]() == ["api", "worker"]
    assert nb["restart_stale"]() == ["api", "worker"]
    for n in ("api", "worker"):
        pid = nb["pid_of"](n)
        assert pid and pid != pids[n]
        env = nb["proc_env"](pid)
        assert env[nb["CHECKSUM_VAR"]] == os.environ[nb["CHECKSUM_VAR"]] and env["LLM_NUM_CTX"] == "4096"
    assert nb["stale_services"]() == [] and nb["restart_stale"]() == []


def test_api_and_worker_environments_agree_with_the_file_and_ready(nb):
    for n in ("api", "worker"):
        nb["start"](n)
    nb["verify_runtime"]()   # file, kernel, api, worker, worker log and /ready: all true

    nb["KAGGLE_DEV_OVERRIDES"] = {KEY: "false"}
    nb["sync_runtime_env"]()   # file changed, services not restarted
    with pytest.raises(nb["SetupError"]) as e:
        nb["verify_runtime"](worker_log_wait=0)
    assert "api was started with an older kaggle.env" in str(e.value)
    assert f"worker has {KEY}='true', the file says 'false'" in str(e.value)

    nb["restart_stale"]()
    with pytest.raises(nb["SetupError"], match="/ready shows the provisional warning"):
        nb["verify_runtime"]()   # the fake /ready still reports the old mode
    nb["ready"]["body"] = {"status": "ready", "warnings": []}
    nb["verify_runtime"]()


def test_ready_without_the_warning_or_not_ready_fails(nb):
    for n in ("api", "worker"):
        nb["start"](n)
    nb["ready"]["body"] = {"status": "ready", "warnings": []}
    with pytest.raises(nb["SetupError"], match="/ready does not show the provisional warning"):
        nb["verify_runtime"]()
    nb["ready"].update(status=503, body={"status": "unavailable", "detail": "embedding: x", "warnings": []})
    with pytest.raises(nb["SetupError"], match="/ready is not ready"):
        nb["verify_runtime"]()


def test_redaction(nb):
    assert nb["redact"]("LLM_API_KEY", "sk-1") == "***"
    assert nb["redact"]("DATABASE_URL", "postgresql://tutor:pw@h/db") == "postgresql://tutor:***@h/db"
    assert nb["redact"]("GEN__NAME", "qwen3:4b") == "qwen3:4b"


def test_local_and_production_defaults_stay_false():
    parse = {}
    exec(compile(ast.Module([n for n in ast.parse(cell("c02")).body if isinstance(n, ast.FunctionDef)
                             and n.name in ("parse_env", "_env_key")], []), "cell-1", "exec"), parse)
    assert parse["parse_env"]((ROOT / ".env.example").read_text())[KEY] == "false"
    assert Settings.model_fields["allow_provisional_thresholds"].default is False
    assert f"{KEY}=true" not in (ROOT / "docker-compose.yml").read_text()
    assert parse["parse_env"]((ROOT / "config/kaggle.env.example").read_text())[KEY] == "true"   # Kaggle dev only


def test_notebook_structure():
    headings = [re.match(r"## (\d+)\. \[(REQUIRED|OPTIONAL)", "".join(c["source"]))
                for c in NOTEBOOK["cells"] if c["cell_type"] == "markdown"]
    assert [int(m.group(1)) for m in headings if m] == list(range(1, 27))
    for c in NOTEBOOK["cells"]:
        source = "".join(c["source"])
        if c["cell_type"] == "code":
            ast.parse(source)
            assert not c["outputs"] and c["execution_count"] is None
        assert "run_kaggle" not in source and "kaggle_stack" not in source
    assert [cell(c).splitlines()[0] for c in ("c45", "c47", "c49", "c51", "c53")] == [
        "# 22. [OPTIONAL] Show the runtime configuration", "# 23. [OPTIONAL] Apply or repair the Kaggle development override",
        "# 24. [OPTIONAL] Restart the API and worker after an env change", "# 25. [OPTIONAL] Check process environments and /ready",
        "# 26. [OPTIONAL] Diagnostics"]


# --- device policy -----------------------------------------------------------------------------------------------------

def test_every_process_gets_an_explicit_device(nb):
    assert nb["app_env"]()["CUDA_VISIBLE_DEVICES"] == ""                       # API, worker, smoke, eval: CPU only
    gen, verify = nb["ollama_env"]("ollama"), nb["ollama_env"]("ollama-verify")
    assert (gen["CUDA_VISIBLE_DEVICES"], gen["OLLAMA_HOST"]) == ("0", "127.0.0.1:11434")
    assert (verify["CUDA_VISIBLE_DEVICES"], verify["OLLAMA_HOST"]) == ("1", "127.0.0.1:11435")
    for env in (gen, verify, nb["app_env"]()):
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"                        # CUDA numbers = nvidia-smi numbers
    assert gen["OLLAMA_MAX_LOADED_MODELS"] == "1" and gen["OLLAMA_MODELS"] == verify["OLLAMA_MODELS"]
    assert nb["SERVICES"][:2] == ("ollama", "ollama-verify")
    assert "physical GPU 1 is cuda:0 inside the process" in nb["process_devices"]("1")
    assert "CPU only" in nb["process_devices"]("") and "every GPU visible" in nb["process_devices"](None)


def test_runtime_env_carries_the_policy_and_an_older_file_is_repaired(nb):
    old = text(nb).replace("EMBED_BACKEND=local", "EMBED_BACKEND=endpoint").replace("EMBED__NAME=BAAI/bge-m3", "EMBED__NAME=bge-m3")
    old = re.sub(r"(?m)^(\w+__DEVICE|VERIFY__BASE_URL|ASR__COMPUTE_TYPE)=.*\n", "", old).replace("ASR__NAME=large-v3", "ASR__NAME=small")
    old += "RERANK__DEVICE=cuda:1\nASR__DEVICE=cuda:1\nPARSER__DEVICE=cuda:0\n"   # the layout that ran out of memory
    nb["RUNTIME_ENV"].write_text(old)
    nb["save_state"](models={"gen": {"name": "qwen3:4b", "family": "qwen", "version": "v"},
                             "embed": {"name": "bge-m3", "family": "bge", "version": "f16"}})   # an earlier state file
    nb["sync_runtime_env"]()
    s = Settings(_env_file=nb["REPO"] / ".env")
    assert (s.gen.device, s.vlm.device, s.verify.device) == ("cuda:0", "cuda:0", "cuda:1")
    assert s.verify.base_url == "http://127.0.0.1:11435/v1" and s.gen.version == "v"
    assert (s.embed_backend, s.embed.name, s.embed.device) == ("local", "BAAI/bge-m3", "cpu")
    assert (s.rerank.device, s.parser.device, s.asr.device) == ("cpu", "cpu", "cpu")
    assert (s.asr.name, s.asr.compute_type) == ("large-v3", "int8")

    nb["ASR_MODEL"], nb["ASR_COMPUTE_TYPE"] = "small", "float32"   # cell 1 edited: a faster development model
    nb["sync_runtime_env"]()
    s = Settings(_env_file=nb["REPO"] / ".env")
    assert (s.asr.name, s.asr.version, s.asr.compute_type, s.asr.device) == ("small", "small", "float32", "cpu")


def test_running_services_must_hold_their_assigned_devices(nb):
    for n in ("api", "worker"):
        nb["start"](n)
    assert nb["proc_env"](nb["pid_of"]("worker"))["CUDA_VISIBLE_DEVICES"] == ""
    nb["verify_devices"]()
    nb["stop"]("worker")
    nb["app_env"] = lambda: {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}   # a worker that can see the verifier's GPU
    nb["start"]("worker")
    with pytest.raises(nb["SetupError"], match="worker has CUDA_VISIBLE_DEVICES='1', the policy says ''"):
        nb["verify_devices"]()


def test_no_cell_gives_an_app_process_a_gpu_or_requires_whisper_on_one():
    code = "\n".join("".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code")
    assert "app_env(cuda" not in code and "device='cuda'" not in code and "OLLAMA_GPU_OVERHEAD\"]" not in code
    assert cell("c22").rstrip().endswith('smoke("generator", "vision", "verifier")')
    assert 'smoke("embedding", "reranker", "asr")' in cell("c24") and "smoke()" in cell("c30")
    assert "verify_devices()" in cell("c28") and "verify_devices()" in cell("c51")
