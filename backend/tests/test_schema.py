"""schema_check.sql and the schema.sql snapshot, against a freshly migrated database."""

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import psycopg
import pytest

BACKEND = Path(__file__).parent.parent
SNAPSHOT = BACKEND / "app" / "schema.sql"


def test_schema_check_sql_passes(dsn):
    with psycopg.connect(dsn, autocommit=True) as c:
        cur = c.execute((Path(__file__).parent / "schema_check.sql").read_text())
        last = None
        while True:
            if cur.description:
                last = cur.fetchall()
            if not cur.nextset():
                break
    assert last == [("schema_check passed",)]


def _pg_dump_cmd(dsn: str, *args: str) -> list[str]:
    """PG_DUMP overrides the executable, e.g. 'podman exec tutor-test-pg pg_dump -U tutor'; then the
    database is passed by name (the command connects on its own)."""
    override = os.environ.get("PG_DUMP")
    if override:
        return shlex.split(override) + list(args) + [psycopg.conninfo.conninfo_to_dict(dsn)["dbname"]]
    exe = shutil.which("pg_dump")
    if not exe:
        pytest.fail("pg_dump not found; install PostgreSQL client tools or set PG_DUMP (see docs/development.md)")
    return [exe, *args, dsn]


def _normalize(text: str) -> str:
    """Same reduction as the snapshot header: drop '--' comments and SET lines, collapse blank lines."""
    lines = [ln.rstrip() for ln in text.splitlines()
             if not ln.startswith(("--", "\\restrict", "\\unrestrict"))  # pg_dump >= 16.10 adds a random \restrict token
             and not re.match(r"^(SET|SELECT pg_catalog\.set_config)\b", ln)]
    return re.sub(r"\n{2,}", "\n\n", "\n".join(lines)).strip() + "\n"


def fresh_dump(dsn: str) -> str:
    def run(*a):
        return subprocess.run(_pg_dump_cmd(dsn, *a), check=True, capture_output=True, text=True).stdout

    schema = run("--schema-only", "--no-owner", "--no-privileges")
    data = run("--data-only", "--inserts", "-t", "course_state_transitions")
    return _normalize(schema + "\n" + data)


def test_schema_snapshot_matches_fresh_dump(dsn):
    assert _normalize(SNAPSHOT.read_text()) == fresh_dump(dsn), (
        "backend/app/schema.sql is stale; regenerate it (header of schema.sql, docs/development.md)")
