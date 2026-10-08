"""psycopg connection pool, transaction helpers and migration runner. Raw SQL, no ORM. SPEC §3.1.

migrate(): under pg_advisory_lock, apply migrations/NNNN_*.sql in order, one
transaction each, recording sha256 in schema_migrations; fail if an applied
file changed. schema.sql is a reference snapshot and is never applied.
"""

import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
# Session-level advisory lock key shared by every API and worker process.
MIGRATION_LOCK_KEY = 0x7475_746F_0001  # arbitrary constant, "tuto" + 1
_FILE_RE = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")

_pool: ConnectionPool | None = None


class MigrationError(RuntimeError):
    """Migration files and schema_migrations disagree, or a file is malformed."""


# --- Pool and transactions ---------------------------------------------------

def open_pool(dsn: str, *, min_size: int = 1, max_size: int = 10) -> ConnectionPool:
    """Create the process-wide pool. Rows are dicts. Idempotent per process."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            dsn, min_size=min_size, max_size=max_size,
            kwargs={"row_factory": dict_row}, open=False)
        _pool.open(wait=True, timeout=30)
    return _pool


def get_pool() -> ConnectionPool:
    if _pool is None:
        raise RuntimeError("database pool is not open; call open_pool() first")
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def transaction(pool: ConnectionPool | None = None) -> Iterator[psycopg.Connection]:
    """One connection, one transaction: commit on success, roll back on any exception."""
    with (pool or get_pool()).connection() as conn:
        yield conn


# --- Migrations --------------------------------------------------------------

@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sha256: str
    sql: str


def load_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Read NNNN_name.sql files in numeric order. Rejects bad names and duplicate numbers."""
    found: dict[int, Migration] = {}
    for path in sorted(directory.glob("*.sql")):
        m = _FILE_RE.match(path.name)
        if not m:
            raise MigrationError(f"bad migration file name {path.name!r}; expected NNNN_name.sql")
        version = int(m.group(1))
        if version in found:
            raise MigrationError(f"duplicate migration number {version:04d}")
        data = path.read_bytes()
        found[version] = Migration(version, m.group(2), hashlib.sha256(data).hexdigest(), data.decode())
    return [found[v] for v in sorted(found)]


def _applied(conn: psycopg.Connection) -> dict[int, dict]:
    return {r["version"]: r for r in conn.execute(
        "SELECT version, name, sha256 FROM schema_migrations ORDER BY version")}


def check_applied(applied: dict[int, dict], available: list[Migration]) -> None:
    """Fail if an applied migration was edited, removed, or a new one sorts before an applied one."""
    by_version = {m.version: m for m in available}
    for version, row in applied.items():
        m = by_version.get(version)
        if m is None:
            raise MigrationError(f"applied migration {version:04d}_{row['name']} is missing from disk")
        if m.sha256 != row["sha256"] or m.name != row["name"]:
            raise MigrationError(
                f"applied migration {version:04d}_{row['name']} was modified "
                f"(sha256 {row['sha256'][:12]} recorded, {m.sha256[:12]} on disk); add a new migration instead")
    if applied:
        newest = max(applied)
        late = [m for m in available if m.version < newest and m.version not in applied]
        if late:
            raise MigrationError(f"migration {late[0].version:04d}_{late[0].name} sorts before applied {newest:04d}")


def migrate(dsn: str, directory: Path = MIGRATIONS_DIR) -> list[int]:
    """Apply pending migrations. Returns the versions applied by this call.

    Uses its own connection (autocommit) so the advisory lock spans all files
    while each file still runs in its own transaction.
    """
    available = load_migrations(directory)
    with psycopg.connect(dsn, autocommit=True, row_factory=dict_row) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS schema_migrations (
                       version    int PRIMARY KEY,
                       name       text NOT NULL,
                       sha256     text NOT NULL,
                       applied_at timestamptz NOT NULL DEFAULT now())""")
            applied = _applied(conn)
            check_applied(applied, available)
            done = []
            for m in available:
                if m.version in applied:
                    continue
                with conn.transaction():
                    conn.execute(m.sql)  # no params: simple protocol, multiple statements allowed
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, sha256) VALUES (%s, %s, %s)",
                        (m.version, m.name, m.sha256))
                done.append(m.version)
            return done
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))


def migrations_current(conn: psycopg.Connection, directory: Path = MIGRATIONS_DIR) -> bool:
    """Read-only check for readiness: every file applied and checksums intact."""
    if not conn.execute("SELECT to_regclass('schema_migrations') IS NOT NULL AS ok").fetchone()["ok"]:
        return False
    available = load_migrations(directory)
    applied = _applied(conn)
    try:
        check_applied(applied, available)
    except MigrationError:
        return False
    return {m.version for m in available} == set(applied)
