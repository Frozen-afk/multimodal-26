# Development

Foundation (slice 1A): database, migrations, course lifecycle, durable job queue, worker, health endpoints.
Design source: `SPEC.md` §3 (data model), §5.0 (jobs).

## Setup

```bash
docker compose up -d db                      # Postgres 16 + pgvector on :5432
cp .env.example .env                         # then edit model names if needed
cd backend
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'                      # full stack; for S1A alone: psycopg[binary,pool] fastapi pydantic-settings pytest httpx
```

Run (each applies pending migrations on startup, under an advisory lock):

```bash
uvicorn app.main:app --reload                # API
python -m app.worker                         # job worker; run several to scale
```

- `GET /health`: process is up. No database access. Use for liveness.
- `GET /ready`: 200 only if the database answers and every migration file is applied with a matching checksum; otherwise 503. Use for readiness.

## Tests

The tests use a real PostgreSQL (transactions, triggers, `SKIP LOCKED`, advisory locks, leases). They need a server with the `vector` extension. Each test gets its own database cloned from a migrated template, so the server user needs `CREATEDB`.

```bash
cd backend
TEST_DATABASE_URL=postgresql://tutor:tutor@localhost:5432/tutor pytest      # default value; any database on the server
```

Without a reachable server the run aborts with exit code 2; tests are never skipped.

The snapshot test (`tests/test_schema.py`) runs `pg_dump`. If the client tools are not installed locally, point `PG_DUMP` at a command that has them; the database is passed by name:

```bash
PG_DUMP="docker compose exec -T db pg_dump -U tutor" pytest
```

`tests/schema_check.sql` also runs inside pytest (`test_schema_check_sql_passes`); run it by hand with `psql -v ON_ERROR_STOP=1 -f backend/tests/schema_check.sql` on an empty migrated database.

## Migrations (`app/db.py`)

- Files `app/migrations/NNNN_name.sql`, forward-only, each applied in its own transaction and recorded in `schema_migrations(version, name, sha256, applied_at)`.
- `pg_advisory_lock` serialises concurrent API and worker startups.
- Startup fails if an applied file was edited or removed, or a new file sorts before an applied one. Fix with a new file, never an edit.
- After adding a migration, regenerate `app/schema.sql` (command in its header). A test fails when it differs from a fresh dump.

## Course lifecycle (`app/courses.py`)

`courses.state` changes only by inserting a `course_events` row (`courses.transition`). A trigger locks the course and rejects a stale `from_state` (`StaleTransition`) or an illegal pair (`IllegalTransition`). Pass `from_state` for compare-and-set when you decided on stale data. Direct `UPDATE courses SET state` is rejected by the database.

## Job queue (`app/jobs.py`) and worker (`app/worker.py`)

- `jobs.enqueue(conn, ...)` runs in the caller's transaction (transactional enqueue). `dedupe_key` allows one queued/running job per key; a second enqueue returns the existing job.
- `jobs.claim` uses `FOR UPDATE SKIP LOCKED`, sets a lease (`JOB_LEASE_SECONDS`) and logs a `job_attempts` row.
- The worker heartbeats every `JOB_HEARTBEAT_SECONDS`. Every handler write goes through `ctx.transaction()` (`jobs.fenced`), which row-locks the job and checks `lease_token`. A worker that lost its lease gets `LeaseLost` and commits nothing.
- Reaper (every 30 s in each worker) requeues expired leases; jobs out of attempts become `dead`.
- Failure: back to `queued` with `min(cap, base*2^(n-1)) * U(0.5, 1)` delay; at `max_attempts` the job is `dead`. A dead job fails the course (first-build stage of the same state) or returns an `updating` course to `ready` and marks the building taxonomy version `failed`.
- `jobs.retry(conn, id)` re-queues a dead job with a fresh attempt budget and keeps its checkpoint. A failed course resumes at the job's stage.

Register a handler:

```python
from app.worker import handler, JobContext

@handler("ingest_source")
def ingest_source(ctx: JobContext) -> None:
    start = (ctx.job["checkpoint"] or {}).get("next_page", 1)
    ...
    with ctx.transaction() as conn:          # fenced
        ...                                   # writes + jobs.enqueue(conn, next_step, ...)
        ctx.finish(conn)                      # succeed atomically with them
```

If the handler returns without calling `ctx.finish`, the worker marks the job succeeded. Handlers must be safe to re-run from the start or from `ctx.job["checkpoint"]`. Call `ctx.check_lease()` between long steps. A worker claims only kinds it has handlers for.
