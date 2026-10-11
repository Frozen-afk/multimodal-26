"""Run the app in a home directory on the GPU host, without Docker or sudo.

The existing PostgreSQL/pgserver, Ollama and optional image server stay separate.
Only this checkout's API, two workers and built frontend are started or stopped.
Run with the installed backend Python: python scripts/home_gpu.py restart
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
DATA = ROOT / "data"
RUNTIME = Path(os.environ.get("MULTIMODAL_RUNTIME", str(Path.home() / ".local/share/multimodal-runtime")))
API_PORT = 18080
WEB_PORT = 15173
SERVICES = ("api", "bulk-worker", "voice-worker", "web")


def classify(argv: list[str], cwd: Path) -> str | None:
    """Only processes of this checkout, identified by their actual argv and working directory."""
    if cwd == ROOT:
        if "scripts.web_server:app" in argv and ("uvicorn" in argv or any(a.endswith("/uvicorn") for a in argv)):
            return "web"
        if "app.main:app" in argv and ("uvicorn" in argv or any(a.endswith("/uvicorn") for a in argv)):
            return "api"
        if "-m" in argv and "app.worker" in argv:
            return "voice-worker" if "voice" in argv and "--queue" in argv else "bulk-worker"
    if cwd == FRONTEND and any(a.endswith(("/vite/bin/vite.js", "/.bin/vite", "/vite.js")) for a in argv):
        return "web"
    return None


def owned_processes() -> dict[int, str]:
    found = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            argv = [a.decode(errors="replace") for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
            cwd = (proc / "cwd").resolve()
            if kind := classify(argv, cwd):
                found[int(proc.name)] = kind
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return found


def stop() -> None:
    found = owned_processes()
    for pid, kind in found.items():
        print(f"Stopping {kind} ({pid})", flush=True)
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and owned_processes():
        time.sleep(0.25)
    for pid, kind in owned_processes().items():
        print(f"Finishing {kind} ({pid})", flush=True)
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    if owned_processes():
        raise RuntimeError("an app process is still running; stopped before touching another service")
    for kind in SERVICES:
        (DATA / f"{kind}.pid").unlink(missing_ok=True)


def _port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def unmanaged_ports() -> list[int]:
    """Refuse a restart before stopping anything if a port belongs to an unknown process."""
    roles = set(owned_processes().values())
    return [port for port, role in ((API_PORT, "api"), (WEB_PORT, "web"))
            if _port_open(port) and role not in roles]


def _http_ok(url: str) -> bool:
    try:
        with urlopen(url, timeout=2) as response:
            return response.status == 200
    except (OSError, URLError):
        return False


def _wait(url: str, process: subprocess.Popen, seconds: int = 40) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{url} did not start (exit {process.returncode}); inspect data/*.log")
        if _http_ok(url):
            return
        time.sleep(0.5)
    raise RuntimeError(f"{url} did not become ready; inspect data/*.log")


def _spawn(kind: str, argv: list[str], *, cwd: Path = ROOT, env: dict[str, str]) -> subprocess.Popen:
    with (DATA / f"{kind}.log").open("ab") as log:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (DATA / f"{kind}.pid").write_text(f"{proc.pid}\n")
    print(f"Started {kind} ({proc.pid})", flush=True)
    return proc


def start(*, build: bool = True) -> None:
    if sys.platform != "linux":
        raise RuntimeError("home_gpu.py runs on the Linux GPU machine")
    python = RUNTIME / "bin/python"
    node = RUNTIME / "bin/node"
    npm = RUNTIME / "bin/npm"
    vite = FRONTEND / "node_modules/vite/bin/vite.js"
    for path in (python, node, npm, vite, ROOT / ".env"):
        if not path.exists():
            raise RuntimeError(f"missing {path}; install the home runtime/frontend or create .env first")
    # Read only the public host allowlist here; backend auth settings are loaded by Settings in its own process.
    # This keeps the host setting persistent across shell sessions without exporting credentials to the web server.
    host_lines = [line.split("=", 1)[1].strip().strip("\"'") for line in (ROOT / ".env").read_text().splitlines()
                  if line.startswith("WEB_ALLOWED_HOSTS=")]
    env = {**os.environ, **({"WEB_ALLOWED_HOSTS": host_lines[-1]} if host_lines else {}),
           "PATH": f"{RUNTIME / 'bin'}:{os.environ.get('PATH', '')}",
           "API_URL": f"http://127.0.0.1:{API_PORT}"}
    if build:
        print("Building frontend…", flush=True)
        subprocess.run([str(npm), "run", "build"], cwd=FRONTEND, env=env, check=True)
    if not (FRONTEND / "dist/index.html").is_file():
        raise RuntimeError("frontend/dist/index.html is missing; build the frontend first")
    if owned_processes() or _port_open(API_PORT) or _port_open(WEB_PORT):
        raise RuntimeError("app services or ports are already in use; run 'restart' to replace this checkout's services")
    DATA.mkdir(exist_ok=True)
    if not _http_ok("http://127.0.0.1:11434/api/tags"):
        raise RuntimeError("Ollama is not answering on 127.0.0.1:11434; start it before the app")
    api = _spawn("api", [str(python), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                         "--port", str(API_PORT)], env=env)
    try:
        _wait(f"http://127.0.0.1:{API_PORT}/ready", api)
        _spawn("bulk-worker", [str(python), "-m", "app.worker", "--queue", "bulk"], env=env)
        _spawn("voice-worker", [str(python), "-m", "app.worker", "--queue", "voice"], env=env)
        web = _spawn("web", [str(python), "-m", "uvicorn", "scripts.web_server:app", "--host", "127.0.0.1",
                             "--port", str(WEB_PORT), "--no-proxy-headers"], env=env)
        _wait(f"http://127.0.0.1:{WEB_PORT}/api/ready", web)
    except Exception:
        stop()
        raise
    print(f"App ready at http://127.0.0.1:{WEB_PORT} (API proxy included)")


def status() -> None:
    found = owned_processes()
    for kind in SERVICES:
        pids = [str(pid) for pid, role in found.items() if role == kind]
        print(f"{kind:13} {', '.join(pids) if pids else 'stopped'}")
    for label, url in (("Ollama", "http://127.0.0.1:11434/api/tags"),
                       ("API", f"http://127.0.0.1:{API_PORT}/ready"),
                       ("web + proxy", f"http://127.0.0.1:{WEB_PORT}/api/ready"),
                       ("image (optional)", "http://127.0.0.1:8091/health")):
        print(f"{label:16} {'ok' if _http_ok(url) else 'unavailable'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "stop", "restart", "status"))
    args = parser.parse_args()
    if args.command == "status":
        status()
    elif args.command == "stop":
        stop()
    elif args.command == "restart":
        # A failed build must not interrupt the running app.
        from app.config import Settings
        Settings()  # reject invalid settings before stopping the running services
        start_prereq = RUNTIME / "bin/npm"
        if not start_prereq.exists():
            raise RuntimeError(f"missing {start_prereq}")
        env = {**os.environ, "PATH": f"{RUNTIME / 'bin'}:{os.environ.get('PATH', '')}"}
        subprocess.run([str(start_prereq), "run", "build"], cwd=FRONTEND, env=env, check=True)
        if ports := unmanaged_ports():
            raise RuntimeError(f"ports {ports} are used by processes outside this app checkout; stopped nothing")
        stop()
        start(build=False)
    else:
        start()


if __name__ == "__main__":
    main()
