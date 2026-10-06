#!/usr/bin/env python3
"""Kaggle two-GPU launcher: start, check and stop the whole stack from this repository, without Docker or the notebook.

    scripts/run_kaggle.sh       python3 scripts/kaggle_stack.py run
    scripts/status_kaggle.sh    python3 scripts/kaggle_stack.py status
    scripts/stop_kaggle.sh      python3 scripts/kaggle_stack.py stop [--no-backup]

Everything that must survive lives under KAGGLE_WORK (default /kaggle/working/study-companion): kaggle.env (the settings,
copied once from config/kaggle.env.example and never overwritten), data/, pgdata/, logs/<service>.log,
run/<service>.pid, run/state.json and backups/. The repository's own .env is never read or written. Re-downloadable
files (venv, Node, Ollama models, Hugging Face cache) go to KAGGLE_CACHE, outside /kaggle/working (20 GB output limit).
Standard library only: this runs before the venv exists.

Processes and the only GPU each one sees (CUDA_VISIBLE_DEVICES; the two GPUs never share a process or a model):
    postgres        none
    ollama-gen      GPU 0   generator + VLM, loaded one after another (OLLAMA_MAX_LOADED_MODELS=1)
    ollama-verify   GPU 1   verifier (+ bge-m3 with EMBED_BACKEND=endpoint)
    api, worker     the GPU named by RERANK/ASR(/EMBED)__DEVICE, or none when they are all cpu
    frontend        none    (vite preview of the production build, /api proxied to the API)
Every step is idempotent: a running service is kept, a stopped one is started. A failure stops with what to do.
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("KAGGLE_WORK", "/kaggle/working/study-companion"))
CACHE = Path(os.environ.get("KAGGLE_CACHE") or ("/kaggle/tmp/study-companion-cache" if Path("/kaggle/tmp").is_dir()
                                                 else "/tmp/study-companion-cache"))
API_PORT = int(os.environ.get("API_PORT", "8000"))
FRONTEND_PORT = int(os.environ.get("FRONTEND_PORT", "4173"))
PG_OS_USER = "pgsc"   # PostgreSQL refuses to run as root
SERVICES = ("ollama-gen", "ollama-verify", "api", "worker", "frontend")   # start order; postgres runs under pg_ctl
OLLAMA_SERVICE = {"gen": "ollama-gen", "vlm": "ollama-gen", "verify": "ollama-verify"}


class LaunchError(RuntimeError):
    """A step failed; the message says what to do."""


def fail(msg: str):
    raise LaunchError(msg)


def say(msg: str) -> None:
    print(msg, flush=True)


# --- paths and state ---------------------------------------------------------------------------------------------------

def env_file() -> Path:
    return WORK / "kaggle.env"


def log_path(name: str) -> Path:
    return WORK / "logs" / f"{name}.log"


def pid_path(name: str) -> Path:
    return WORK / "run" / f"{name}.pid"


def venv_python() -> Path:
    return CACHE / "venv" / "bin" / "python"


def load_state() -> dict:
    p = WORK / "run" / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(**kw) -> None:
    p = WORK / "run" / "state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**load_state(), **kw}, indent=2))
    tmp.replace(p)


def sh(cmd, *, check=True, **kw) -> subprocess.CompletedProcess:
    """Run a command (argument list, never a shell unless `cmd` is a string), capture its output."""
    args = ["bash", "-c", cmd] if isinstance(cmd, str) else [str(c) for c in cmd]
    p = subprocess.run(args, capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, **kw)
    if check and p.returncode != 0:
        fail(f"command failed (exit {p.returncode}): {' '.join(args)[:300]}\n{(p.stdout + p.stderr)[-3000:]}")
    return p


# --- configuration -----------------------------------------------------------------------------------------------------

def read_env(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def load_config() -> dict[str, str]:
    """kaggle.env under WORK: created from config/kaggle.env.example when missing, never overwritten."""
    if not env_file().exists():
        env_file().parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / "config" / "kaggle.env.example", env_file())
        say(f"created {env_file()} from config/kaggle.env.example (edit it to change models or devices)")
    return read_env(env_file())


def _gpu(device: str | None, what: str) -> str:
    m = re.fullmatch(r"cuda:(\d+)", device or "")
    if not m:
        fail(f"{what} is {device!r} in {env_file()}; the kaggle profile needs cuda:N there")
    return m.group(1)


def plan(cfg: dict[str, str]) -> dict[str, dict]:
    """Port and GPU (CUDA_VISIBLE_DEVICES value, "" = none) of every process. The full check is the app's Settings."""
    if cfg.get("DEPLOYMENT_PROFILE") != "kaggle":
        fail(f"{env_file()} has DEPLOYMENT_PROFILE={cfg.get('DEPLOYMENT_PROFILE')!r}; the Kaggle launcher needs "
             "'kaggle' (start from config/kaggle.env.example). For one GPU or none use scripts/run_local.sh")
    urls = {}
    for role in ("gen", "verify"):
        url = cfg.get(f"{role.upper()}__BASE_URL")
        if not url or not urlsplit(url).port:
            fail(f"{role.upper()}__BASE_URL in {env_file()} must be http://127.0.0.1:<port>/v1 (one service per GPU)")
        urls[role] = url
    gen_gpu, verify_gpu = _gpu(cfg.get("GEN__DEVICE"), "GEN__DEVICE"), _gpu(cfg.get("VERIFY__DEVICE"), "VERIFY__DEVICE")
    if (gen_gpu, verify_gpu) != ("0", "1"):
        fail(f"GEN__DEVICE must be cuda:0 and VERIFY__DEVICE cuda:1 (got cuda:{gen_gpu}, cuda:{verify_gpu})")
    if urlsplit(urls["gen"]).port == urlsplit(urls["verify"]).port:
        fail("GEN__BASE_URL and VERIFY__BASE_URL use the same port: each GPU needs its own service")
    in_process = ["RERANK", "ASR"] + (["EMBED"] if cfg.get("EMBED_BACKEND") == "local" else [])
    app = sorted({cfg.get(f"{r}__DEVICE", "auto") for r in in_process} - {"cpu"})
    if len(app) > 1:
        fail(f"{', '.join(r + '__DEVICE' for r in in_process)} name several devices {app}: the API and worker see one GPU")
    app_gpu = _gpu(app[0], "the in-process device") if app else ""
    return {"postgres": {"gpu": ""},
            "ollama-gen": {"gpu": gen_gpu, "port": urlsplit(urls["gen"]).port, "url": ollama_root(urls["gen"])},
            "ollama-verify": {"gpu": verify_gpu, "port": urlsplit(urls["verify"]).port,
                              "url": ollama_root(urls["verify"])},
            "api": {"gpu": app_gpu, "port": API_PORT}, "worker": {"gpu": app_gpu},
            "frontend": {"gpu": "", "port": FRONTEND_PORT}}


def ollama_root(url: str) -> str:
    return url.rstrip("/").removesuffix("/v1")


def role_service(cfg: dict[str, str], role: str) -> str:
    """The Ollama service (ollama-gen / ollama-verify) a role's BASE_URL points at."""
    url = ollama_root(cfg.get(f"{role.upper()}__BASE_URL") or cfg["LLM_BASE_URL"])
    for svc in ("ollama-gen", "ollama-verify"):
        if url == ollama_root(cfg[f"{'GEN' if svc == 'ollama-gen' else 'VERIFY'}__BASE_URL"]):
            return svc
    fail(f"{role.upper()}__BASE_URL={url} is neither the GEN nor the VERIFY service")


# --- GPUs --------------------------------------------------------------------------------------------------------------

def parse_gpus(text: str) -> list[dict]:
    gpus = []
    for line in text.strip().splitlines():
        i, name, total, free = (x.strip() for x in line.split(","))
        gpus.append({"index": int(i), "name": name, "total_gib": round(int(total) / 1024, 1),
                     "free_gib": round(int(free) / 1024, 1)})
    return gpus


def detect_gpus() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    p = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
           check=False)
    return parse_gpus(p.stdout) if p.returncode == 0 else []


def check_gpus(gpus: list[dict], running: set[str]) -> None:
    """Two CUDA GPUs, each with enough free memory of its own (the two are never added up)."""
    if len(gpus) < 2:
        fail(f"the kaggle profile needs two visible CUDA GPUs, found {len(gpus)}"
             + (f" ({', '.join(g['name'] for g in gpus)})" if gpus else "")
             + ". Set Session options > Accelerator to 'GPU T4 x2' and restart the session, or run the local profile "
               "(scripts/run_local.sh) on one GPU or none.")
    for idx, svc in ((0, "ollama-gen"), (1, "ollama-verify")):
        if svc in running:
            continue   # its own models hold that memory
        key = f"MIN_FREE_GIB_GPU{idx}"
        need = float(os.environ.get(key, 6 if idx == 0 else 4))
        if gpus[idx]["free_gib"] < need:
            fail(f"GPU {idx} ({gpus[idx]['name']}) has {gpus[idx]['free_gib']} GiB free; {svc} needs {need} GiB "
                 f"({key}). Another process holds it: check nvidia-smi, or lower {key} for smaller models.")


# --- processes ---------------------------------------------------------------------------------------------------------

def _proc(pid: int) -> tuple[str, str] | None:
    """(state, start time) of a process, from /proc."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None
    return fields[0], fields[19]


def pid_of(name: str) -> int | None:
    """PID of a running service. A dead, zombie or reused PID (another start time) counts as stopped."""
    try:
        pid_s, started = pid_path(name).read_text().split()
        pid = int(pid_s)
    except (FileNotFoundError, ValueError):
        return None
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)   # reap our own exited child
    info = _proc(pid)
    return pid if info and info[0] not in ("Z", "X") and info[1] == started else None


def tail(name: str, n: int = 40) -> str:
    p = log_path(name)
    return "".join(p.read_text(errors="replace").splitlines(keepends=True)[-n:]) if p.exists() else "(no log)"


def http(url: str, body: dict | None = None, timeout: float = 10) -> tuple[int, str]:
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def http_json(url: str, body: dict | None = None, timeout: float = 10) -> dict:
    code, text = http(url, body, timeout)
    if code != 200:
        fail(f"{url} returned HTTP {code}: {text[:500]}")
    return json.loads(text)


def wait_http(url: str, name: str | None, timeout: float = 180) -> str:
    t0, last = time.monotonic(), None
    while time.monotonic() - t0 < timeout:
        if name and not pid_of(name):
            fail(f"{name} exited while starting. Last lines of {log_path(name)}:\n{tail(name)}")
        try:
            code, text = http(url)
            if code == 200:
                return text
            last = f"HTTP {code}: {text[:300]}"
        except (OSError, urllib.error.URLError) as e:
            last = type(e).__name__
        time.sleep(2)
    fail(f"{url} not healthy after {timeout:.0f}s ({last})." + (f" Last lines of {log_path(name)}:\n{tail(name)}"
                                                                 if name else ""))


def start(name: str, cmd: list, *, cwd: Path, env: dict, health: str | None = None, timeout: float = 180) -> int:
    """Start a service in its own session (it survives a kernel restart), unless it already runs."""
    if pid := pid_of(name):
        say(f"{name}: already running (pid {pid})")
    else:
        for d in (log_path(name).parent, pid_path(name).parent):
            d.mkdir(parents=True, exist_ok=True)
        with open(log_path(name), "ab") as log:
            log.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode())
            log.flush()
            p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        pid = p.pid
        pid_path(name).write_text(f"{pid} {_proc(pid)[1]}")
        save_state(**{name: {"pid": pid, "gpu": env.get("CUDA_VISIBLE_DEVICES"), "health": health}})
        say(f"{name}: started pid {pid}, GPU {env.get('CUDA_VISIBLE_DEVICES') or 'none'}, log {log_path(name)}")
    if health:
        wait_http(health, name, timeout)
    return pid


def stop(name: str, timeout: float = 40) -> None:
    pid = pid_of(name)
    if not pid:
        pid_path(name).unlink(missing_ok=True)
        say(f"{name}: not running")
        return
    os.killpg(pid, signal.SIGTERM)   # the worker stops after its step; an unfinished lease expires and is retried
    t0 = time.monotonic()
    while pid_of(name) and time.monotonic() - t0 < timeout:
        time.sleep(0.5)
    if pid_of(name):
        os.killpg(pid, signal.SIGKILL)
        time.sleep(0.5)
    pid_path(name).unlink(missing_ok=True)
    say(f"{name}: stopped")


def base_env(gpu: str) -> dict[str, str]:
    """This process environment with only `gpu` visible ("" hides every GPU), CUDA indexes in nvidia-smi order."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PATH"] = f"{CACHE / 'venv/bin'}:{CACHE / 'node/bin'}:" + env.get("PATH", "")
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def service_env(name: str, p: dict) -> dict[str, str]:
    env = base_env(p[name]["gpu"])
    if name.startswith("ollama-"):
        role = name.removeprefix("ollama-").upper()
        env.update(OLLAMA_HOST=f"127.0.0.1:{p[name]['port']}", OLLAMA_MODELS=str(CACHE / "ollama-models"),
                   OLLAMA_MAX_LOADED_MODELS=os.environ.get(f"{role}_MAX_LOADED_MODELS", "1" if role == "GEN" else "2"),
                   OLLAMA_NUM_PARALLEL="1", OLLAMA_KEEP_ALIVE="30m")
    elif name in ("api", "worker"):
        libs = sorted(str(x) for x in (CACHE / "venv").glob("lib/python3.11/site-packages/nvidia/*/lib"))
        env.update(APP_ENV_FILE=str(env_file()), VIRTUAL_ENV=str(CACHE / "venv"), HF_HOME=str(CACHE / "hf"),
                   PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                   LD_LIBRARY_PATH=":".join([*libs, env.get("LD_LIBRARY_PATH", "")]).strip(":"))
    elif name == "frontend":
        env["API_URL"] = f"http://127.0.0.1:{API_PORT}"   # vite.config.ts proxies /api here (also in preview)
    return env


# --- steps of `run` ----------------------------------------------------------------------------------------------------

def install() -> None:
    """System tools, the locked venv, Node 24 + npm ci, Ollama. Each part is skipped when already in place."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tools = {"ffmpeg": "ffmpeg", "ffprobe": "ffmpeg", "soffice": "libreoffice-impress", "espeak-ng": "espeak-ng",
             "zstd": "zstd", "runuser": "util-linux"}
    if want := sorted({pkg for tool, pkg in tools.items() if not shutil.which(tool)}):
        say(f"installing system packages: {want}")
        root = [] if os.geteuid() == 0 else ["sudo", "-n"]
        sh([*root, "apt-get", "update", "-qq"])
        sh([*root, "env", "DEBIAN_FRONTEND=noninteractive", "apt-get", "install", "-y", "-qq",
            "--no-install-recommends", *want])
    lock = REPO / "backend" / "requirements.lock"
    marker = CACHE / "venv" / ".lock-mtime"
    if not (venv_python().exists() and marker.exists() and marker.read_text() == str(lock.stat().st_mtime_ns)):
        say("installing the locked Python 3.11 venv (5-15 min the first time)")
        uv_env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(CACHE / "python"), "UV_CACHE_DIR": str(CACHE / "uv"),
                  "UV_LINK_MODE": "copy"}
        sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "uv"])
        uv = [sys.executable, "-m", "uv"]
        if not venv_python().exists():
            sh([*uv, "venv", "--python", "3.11", CACHE / "venv"], env=uv_env)
        sh([*uv, "pip", "install", "--python", venv_python(), "--require-hashes", "-r", lock], env=uv_env)
        sh([*uv, "pip", "install", "--python", venv_python(), "--no-deps", "-e", REPO / "backend"], env=uv_env)
        marker.write_text(str(lock.stat().st_mtime_ns))
    node = CACHE / "node" / "bin" / "node"
    if not node.exists():
        say("installing Node 24")
        index = json.loads(urllib.request.urlopen("https://nodejs.org/dist/index.json", timeout=60).read())
        v = next(r["version"] for r in index if r["version"].startswith("v24.") and "linux-x64" in r["files"])
        sh(f"curl -fsSL https://nodejs.org/dist/{v}/node-{v}-linux-x64.tar.xz | tar -xJ -C {CACHE} "
           f"&& mv {CACHE}/node-{v}-linux-x64 {CACHE}/node")
    front = REPO / "frontend"
    marker = front / "node_modules" / ".lock-mtime"
    if not (marker.exists() and marker.read_text() == str((front / "package-lock.json").stat().st_mtime_ns)):
        say("npm ci")
        sh([CACHE / "node/bin/npm", "ci", "--no-audit", "--no-fund"], cwd=front, env=base_env(""))
        marker.write_text(str((front / "package-lock.json").stat().st_mtime_ns))
    if not shutil.which("ollama"):
        say("installing Ollama")
        sh("curl -fsSL https://ollama.com/install.sh | sh")
        if not shutil.which("ollama"):
            fail("the Ollama installer finished but `ollama` is not on PATH")


def validate_settings() -> dict:
    """The app's own Settings on kaggle.env: profile, per-role services and devices, families, prompts."""
    code = ("import json; from app.config import Settings; s = Settings(); "
            "print(json.dumps({r: getattr(s, r).model_dump() for r in ('gen','verify','vlm','embed','rerank','asr')} "
            "| {'allow_cpu_fallback': s.allow_cpu_fallback, 'embed_backend': s.embed_backend}))")
    p = sh([venv_python(), "-c", code], check=False, cwd=REPO, env={**base_env(""), "APP_ENV_FILE": str(env_file())})
    if p.returncode != 0:
        fail(f"{env_file()} is not a valid kaggle configuration:\n{p.stderr[-2500:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def pg_bin(tool: str) -> Path:
    path = next(iter((CACHE / "venv").glob(f"lib/python3.11/site-packages/pgserver/pginstall/bin/{tool}")), None)
    if path is None:
        fail(f"PostgreSQL tool {tool} not found: it comes from the locked `pgserver` wheel (run without SKIP_INSTALL)")
    return path


def as_pg(cmd: list) -> list:
    return ["runuser", "-u", PG_OS_USER, "--", *cmd] if os.geteuid() == 0 else cmd


def pg_port(cfg: dict) -> int:
    return urlsplit(cfg["DATABASE_URL"]).port or 5432


def pg_running(cfg: dict) -> bool:
    try:
        tool = pg_bin("pg_isready")
    except LaunchError:
        return False
    return sh([tool, "-h", "127.0.0.1", "-p", pg_port(cfg)], check=False).returncode == 0


def start_postgres(cfg: dict) -> None:
    """Temporary PostgreSQL 16 + pgvector (pgserver wheel) in WORK/pgdata; then the repository's migrations."""
    u = urlsplit(cfg["DATABASE_URL"])
    if u.hostname not in ("127.0.0.1", "localhost"):
        fail(f"DATABASE_URL host is {u.hostname}: the launcher runs its own PostgreSQL on 127.0.0.1")
    pgdata, port = WORK / "pgdata", pg_port(cfg)
    if not pg_running(cfg):
        if os.geteuid() == 0 and sh(["id", "-u", PG_OS_USER], check=False).returncode != 0:
            sh(["useradd", "--system", "--no-create-home", "--shell", "/bin/bash", PG_OS_USER])
        if not (pgdata / "PG_VERSION").exists():
            pgdata.mkdir(parents=True, exist_ok=True)
            if os.geteuid() == 0:
                sh(["chown", PG_OS_USER, pgdata])
            pgdata.chmod(0o700)
            sh(as_pg([pg_bin("initdb"), "-D", pgdata, "-U", "postgres", "--auth=trust", "-E", "UTF8", "--locale=C"]))
        log_path("postgres").parent.mkdir(parents=True, exist_ok=True)
        log_path("postgres").touch()
        if os.geteuid() == 0:
            sh(["chown", "-R", PG_OS_USER, pgdata, log_path("postgres")])
        sh(as_pg([pg_bin("pg_ctl"), "-D", pgdata, "-l", log_path("postgres"), "-w", "-t", "120",
                  "-o", f"-c listen_addresses=127.0.0.1 -p {port} -c unix_socket_directories=''", "start"]))   # TCP only
    else:
        say("postgres: already running")

    def psql(sql: str, db: str = "postgres") -> str:
        return sh([pg_bin("psql"), "-h", "127.0.0.1", "-p", port, "-U", "postgres", "-d", db, "-v", "ON_ERROR_STOP=1",
                   "-At", "-c", sql]).stdout.strip()

    user, password, db = u.username or "tutor", u.password or "tutor", u.path.lstrip("/") or "tutor"
    psql(f"DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{user}') THEN "
         f"CREATE ROLE {user} LOGIN PASSWORD '{password}' CREATEDB; END IF; END $$;")
    if psql(f"SELECT 1 FROM pg_database WHERE datname = '{db}'") != "1":
        sh([pg_bin("createdb"), "-h", "127.0.0.1", "-p", port, "-U", "postgres", "-O", user, db])
    psql("CREATE EXTENSION IF NOT EXISTS vector", db)
    p = sh([venv_python(), "-c", f"from app import db; print(db.migrate({cfg['DATABASE_URL']!r}) or 'none')"],
           cwd=REPO, env={**base_env(""), "APP_ENV_FILE": str(env_file())})
    say(f"postgres: 127.0.0.1:{port}, data {pgdata}, migrations applied now: {p.stdout.strip()}")


def prepare_models(cfg: dict, settings: dict, p: dict) -> None:
    """Pull each Ollama model on its service, load it once and check that it sits in that service's GPU memory."""
    roles = ["gen", "vlm", "verify"] + (["embed"] if settings["embed_backend"] == "endpoint" else [])
    for role in roles:
        svc, name = role_service(cfg, role), settings[role]["name"]
        url = p[svc]["url"]
        tags = [m["name"] for m in http_json(f"{url}/api/tags")["models"]]
        if name not in tags and f"{name}:latest" not in tags:
            say(f"{svc}: pulling {name} ...")
            http_json(f"{url}/api/pull", {"model": name, "stream": False}, timeout=7200)
        if role == "embed":
            out = http_json(f"{url}/api/embed", {"model": name, "input": ["gradient descent"]}, timeout=900)
            if len(out["embeddings"][0]) != 1024:
                fail(f"{name} returned {len(out['embeddings'][0])} dimensions, expected 1024")
        else:
            http_json(f"{url}/api/generate", {"model": name, "prompt": "Reply with OK.", "stream": False,
                                              "options": {"num_predict": 4}}, timeout=900)
        loaded = {m["name"]: m for m in http_json(f"{url}/api/ps")["models"]}
        m = loaded.get(name) or loaded.get(f"{name}:latest") or {}
        vram, size = m.get("size_vram", 0), m.get("size", 0)
        say(f"{role:6} {name} on {svc} (GPU {p[svc]['gpu']}): {vram / 2**30:.1f} of {size / 2**30:.1f} GiB in VRAM")
        if not size or vram < size:
            msg = (f"Ollama ({svc}, GPU {p[svc]['gpu']}) put {'part of ' if vram else ''}{name} on the CPU. "
                   f"Check {log_path(svc)} (driver/CUDA support, free VRAM: nvidia-smi) or choose a smaller model.")
            if not settings["allow_cpu_fallback"]:
                fail(msg + " ALLOW_CPU_FALLBACK=true in kaggle.env accepts this.")
            say(f"WARNING: {msg} Accepted because ALLOW_CPU_FALLBACK=true.")


def build_frontend() -> None:
    front = REPO / "frontend"
    dist = front / "dist" / "index.html"
    newest = max(f.stat().st_mtime for f in [*front.joinpath("src").rglob("*"), front / "index.html",
                                              front / "package-lock.json", front / "vite.config.ts"])
    if not dist.exists() or dist.stat().st_mtime < newest:
        say("frontend: npm run build")
        sh([CACHE / "node/bin/npm", "run", "build"], cwd=front, env=base_env(""))


def smoke(p: dict) -> None:
    """`python -m app.smoke` against the running services, with the GPU of the API process."""
    wav = WORK / "samples" / "smoke_speech.wav"
    if not wav.exists():
        wav.parent.mkdir(parents=True, exist_ok=True)
        sh(["espeak-ng", "-s", "140", "-w", wav, "Gradient descent is an iterative optimisation algorithm. It "
            "updates the parameters in the direction of the negative gradient of the loss function."])
    r = sh([venv_python(), "-m", "app.smoke", "--audio", wav, "--json"], check=False, cwd=REPO,
           env=service_env("api", p))
    try:
        checks = json.loads(r.stdout)
    except json.JSONDecodeError:
        fail(f"app.smoke printed no JSON (exit {r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
    out = WORK / "logs" / f"smoke-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(checks, indent=2))
    for c in checks:
        say(f"  [{'ok' if c['ok'] else 'FAIL':4}] {c['name']:10} {c['detail']}")
    if r.returncode != 0 or not all(c["ok"] for c in checks):
        fail(f"real-stack smoke FAILED (record {out}); fix the failing checks above")


def cmd_run(_args) -> int:
    cfg = load_config()
    p = plan(cfg)
    gpus = detect_gpus()
    check_gpus(gpus, {s for s in ("ollama-gen", "ollama-verify") if pid_of(s)})
    for g in gpus:
        say(f"GPU {g['index']}: {g['name']}, {g['free_gib']} of {g['total_gib']} GiB free")
    save_state(gpus=gpus, plan=p)
    if os.environ.get("SKIP_INSTALL") != "1":
        install()
    settings = validate_settings()
    for d in (Path(cfg["DATA_DIR"]), WORK / "backups"):
        d.mkdir(parents=True, exist_ok=True)
    start_postgres(cfg)
    for svc in ("ollama-gen", "ollama-verify"):
        start(svc, [shutil.which("ollama") or "ollama", "serve"], cwd=WORK, env=service_env(svc, p),
              health=f"{p[svc]['url']}/api/version")
    prepare_models(cfg, settings, p)
    api = f"http://127.0.0.1:{API_PORT}"
    start("api", [venv_python(), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", API_PORT],
          cwd=REPO, env=service_env("api", p), health=f"{api}/health")
    code, text = http(f"{api}/ready", timeout=30)
    if code != 200:
        fail(f"{api}/ready returned {code}: {text[:800]}\nLast lines of {log_path('api')}:\n{tail('api')}")
    start("worker", [venv_python(), "-m", "app.worker"], cwd=REPO, env=service_env("worker", p))
    time.sleep(10)
    if not pid_of("worker"):
        fail(f"the worker exited. Last lines of {log_path('worker')}:\n{tail('worker')}")
    build_frontend()
    front = f"http://127.0.0.1:{FRONTEND_PORT}"
    start("frontend", [CACHE / "node/bin/npm", "run", "preview", "--", "--host", "127.0.0.1", "--port", FRONTEND_PORT,
                       "--strictPort"], cwd=REPO / "frontend", env=service_env("frontend", p), health=f"{front}/")
    wait_http(f"{front}/api/health", "frontend", 60)
    if os.environ.get("SKIP_SMOKE") != "1":
        smoke(p)
    say("\nStudy Companion is running (kaggle profile)")
    say(f"  frontend          {front}   (production build; /api proxied to the API)")
    say(f"  API               {api}   (/health, /ready, /docs)")
    say(f"  generator + VLM   {p['ollama-gen']['url']}   GPU 0: {settings['gen']['name']}, {settings['vlm']['name']}")
    say(f"  verifier          {p['ollama-verify']['url']}   GPU 1: {settings['verify']['name']}")
    say(f"  reranker / ASR    in the API and worker, GPU {p['api']['gpu'] or 'none (cpu)'}")
    say(f"  postgres          127.0.0.1:{pg_port(cfg)}   data {WORK / 'pgdata'}")
    say(f"  settings {env_file()} | logs {WORK / 'logs'} | pids {WORK / 'run'} | backups {WORK / 'backups'}")
    say("  status: scripts/status_kaggle.sh   stop: scripts/stop_kaggle.sh")
    return 0


def cmd_status(_args) -> int:
    cfg = read_env(env_file()) if env_file().exists() else {}
    state, ok = load_state(), True
    if cfg:
        up = pg_running(cfg)
        ok &= up
        say(f"{'postgres':14} {'running' if up else 'STOPPED':8} 127.0.0.1:{pg_port(cfg)}")
    for name in SERVICES:
        pid, info = pid_of(name), state.get(name, {})
        health = "-"
        if pid and info.get("health"):
            try:
                health = "healthy" if http(info["health"], timeout=5)[0] == 200 else "UNHEALTHY"
            except (OSError, urllib.error.URLError):
                health = "UNREACHABLE"
        ok &= bool(pid) and health in ("-", "healthy")
        say(f"{name:14} {'running' if pid else 'STOPPED':8} pid {pid or '-':<8} GPU {info.get('gpu') or 'none':5} "
            f"{health:11} {info.get('health') or ''}")
    for svc in ("ollama-gen", "ollama-verify"):
        url = state.get("plan", {}).get(svc, {}).get("url")
        if url and pid_of(svc):
            try:
                models = http_json(f"{url}/api/ps", timeout=5)["models"]
                say(f"{svc} loaded: " + (", ".join(f"{m['name']} ({m.get('size_vram', 0) / 2**30:.1f} GiB VRAM)"
                                                    for m in models) or "none"))
            except (LaunchError, OSError, urllib.error.URLError) as e:
                say(f"{svc} loaded: unknown ({e})")
    for g in detect_gpus():
        say(f"GPU {g['index']}: {g['name']}, {g['free_gib']} of {g['total_gib']} GiB free")
    say(f"logs {WORK / 'logs'}")
    return 0 if ok else 1


def cmd_stop(args) -> int:
    for name in reversed(SERVICES):
        stop(name)
    cfg = read_env(env_file()) if env_file().exists() else {}
    if cfg and pg_running(cfg):
        u = urlsplit(cfg["DATABASE_URL"])
        if not args.no_backup:
            dump = WORK / "backups" / f"{u.path.lstrip('/') or 'tutor'}-{time.strftime('%Y%m%d-%H%M%S')}.dump"
            dump.parent.mkdir(parents=True, exist_ok=True)
            sh([pg_bin("pg_dump"), "-h", "127.0.0.1", "-p", pg_port(cfg), "-U", "postgres", "-Fc", "-f", dump,
                u.path.lstrip("/") or "tutor"])
            say(f"backup: {dump}")
        sh(as_pg([pg_bin("pg_ctl"), "-D", WORK / "pgdata", "-m", "fast", "-w", "stop"]))
        say("postgres: stopped")
    else:
        say("postgres: not running")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    sub.add_parser("status")
    sub.add_parser("stop").add_argument("--no-backup", action="store_true", help="skip the pg_dump before stopping")
    args = ap.parse_args(argv)
    try:
        return {"run": cmd_run, "status": cmd_status, "stop": cmd_stop}[args.cmd](args)
    except LaunchError as e:
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
