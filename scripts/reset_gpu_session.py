"""Reset only this checkout's home-directory PostgreSQL data and course uploads.

Run from the repository root with the installed backend Python. Ollama, its
downloaded models, PostgreSQL binaries/cluster, and service logs are retained.
"""

from __future__ import annotations

import os
import shutil
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICES = (
    ("api.pid", "app.main:app"),
    ("worker.pid", "app.worker"),
    ("worker-2.pid", "app.worker"),
)


def _command(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return ""


def _belongs_to_checkout(pid: int, marker: str) -> bool:
    if marker not in _command(pid):
        return False
    try:
        return Path(f"/proc/{pid}/cwd").resolve() == ROOT
    except (FileNotFoundError, ProcessLookupError):
        return False


def _stop_app_services(data: Path) -> None:
    targets: list[tuple[Path, int, str]] = []
    for filename, marker in SERVICES:
        pidfile = data / filename
        if not pidfile.exists():
            continue
        pid = int(pidfile.read_text().strip())
        command = _command(pid)
        if command and not _belongs_to_checkout(pid, marker):
            raise RuntimeError(f"{pidfile} points to a different process ({pid}); stopped nothing")
        targets.append((pidfile, pid, marker))

    for _, pid, marker in targets:
        if _belongs_to_checkout(pid, marker):
            print(f"Stopping this app's {marker} process {pid}", flush=True)
            os.kill(pid, signal.SIGTERM)

    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and any(_belongs_to_checkout(pid, marker) for _, pid, marker in targets):
        time.sleep(0.25)
    for _, pid, marker in targets:
        if _belongs_to_checkout(pid, marker):
            print(f"Finishing this app's {marker} process {pid}", flush=True)
            os.kill(pid, signal.SIGKILL)
    for pidfile, _, _ in targets:
        pidfile.unlink()

    # A worker launched by hand has no PID file. Never reset underneath it.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
        except FileNotFoundError:
            continue
        pid = int(proc.name)
        if any(_belongs_to_checkout(pid, marker) for marker in ("app.worker", "app.main:app")):
            raise RuntimeError(f"App process {pid} is still running; database was not reset")


def _upload_directories(data: Path) -> list[Path]:
    """Uploads are stored under numeric course directories; .tmp holds incomplete uploads."""
    return sorted((p for p in data.iterdir() if p.is_dir() and (p.name.isdecimal() or p.name == ".tmp")),
                  key=lambda p: p.name)


def main() -> None:
    if sys.platform != "linux" or Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run this on the Linux GPU machine from the repository root")

    data = ROOT / "data"
    if data.is_symlink() or not (data / "postgres" / "PG_VERSION").is_file():
        raise RuntimeError("Expected this checkout's existing data/postgres cluster; stopped nothing")

    import pgserver
    import psycopg
    from app import db
    from app.config import Settings

    settings = Settings()
    if Path(settings.data_dir).resolve() != data:
        raise RuntimeError("DATA_DIR does not point to this checkout's data directory; stopped nothing")
    database_url = pgserver.get_server(data / "postgres", cleanup_mode=None).get_uri("postgres")
    if settings.database_url != database_url:
        raise RuntimeError("DATABASE_URL is not this checkout's pgserver database; stopped nothing")

    _stop_app_services(data)
    with psycopg.connect(database_url, autocommit=True) as conn:
        deadline = time.monotonic() + 5
        while True:
            others = conn.execute(
                "SELECT pid FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
            ).fetchall()
            if not others or time.monotonic() >= deadline:
                break
            time.sleep(0.25)
        if others:
            raise RuntimeError(f"Other database sessions remain ({len(others)}); database was not reset")
        with conn.transaction():
            conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
            conn.execute("CREATE SCHEMA public")

    migrated = db.migrate(database_url)
    with psycopg.connect(database_url) as conn:
        assert conn.execute("SELECT count(*) FROM courses").fetchone()[0] == 0
        vector = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
    removed = _upload_directories(data)
    for path in removed:
        shutil.rmtree(path)
    print(f"Fresh app database: {len(migrated)} migrations, pgvector {vector}, 0 courses")
    print(f"Removed {len(removed)} course-upload directories; Ollama models and PostgreSQL cluster retained")
    print("API and workers are stopped. Restart them before refreshing the browser.")


if __name__ == "__main__":
    main()
