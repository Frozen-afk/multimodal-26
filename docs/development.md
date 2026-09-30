# Development

Slice 1: foundation (database, migrations, lifecycle, durable jobs, worker), model/prompt registry, PDF ingestion, hybrid
retrieval, grounded chat with claim verification, the Slice 1 API and the React frontend. Slice 2 adds the versioned concept taxonomy,
prerequisite graph, tagging, migration/activation, graph expansion in retrieval, the taxonomy/graph API and the course map.
No quizzes, learner updates, figures, video or evaluation yet.
Design source: `SPEC.md` §2, §3, §5, §6, §7, §8, §11.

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

## Slice 1 pipeline

```
POST /courses/{id}/sources -> sources row + ingest_source job (one transaction; course created|failed -> ingesting)
worker: parse (pymupdf | docling) -> page-bounded chunks -> embed (batches of 32) -> upsert units + checkpoint
        (one fenced transaction per >=32 chunks) -> last commit: retire leftovers, source ready, job succeeded
POST /chat -> retrieval.search (FTS + vector + RRF + rerank + sufficiency) -> grounding.answer -> Answer
```

- **Models** (`app/llm.py`, `app/registry.py`): `Models.complete(role, prompt, variables, schema)` renders the pinned prompt, asks for
  JSON-schema output, validates, retries once, and writes `model_runs`. Verifier calls pass `fresh=True`. Embedding and rerank run
  in-process (bge-m3, bge-reranker-v2-m3; install `FlagEmbedding`), lazily on first use. Startup syncs `model_configs` and `prompts`
  and fails on a family change or an edited template.
- **Uploads** (`app/sources.py`): `.pdf` only for now, magic-byte check, 200 MB cap enforced while streaming, parse-open check,
  generated storage path, sha256 duplicate detection per course.
- **Ingestion** (`app/ingest/`): coordinates are PDF points, origin top-left. Killing the worker mid-ingest is safe: after the lease
  expires the reaper requeues the job, and it resumes at `checkpoint.next_page`; units are upserted by `(source_id, ingest_key)`.
- **Chat rule:** chat needs a serving state (`filling_bank`, `ready`, `updating`), i.e. an active taxonomy. `POST /chat` without `student_id` uses one shared "Demo student" row (students/intake arrive in slice 3).
- Thresholds: the sufficiency threshold comes from `thresholds` (per reranker). Without a calibrated row, `ALLOW_PROVISIONAL_THRESHOLDS=true`
  seeds a provisional one (0.35) and records its id on every retrieval; otherwise chat returns 503.

## Slice 2: taxonomy

```
ingest_source (last source ready, same transaction: ingesting -> building_taxonomy) -> build_taxonomy -> activate_taxonomy
POST /courses/{id}/rebuild-taxonomy : ready -> updating, next version building, active version keeps serving
```

- **Build** (`app/taxonomy.py`): extract (gen, one call per unit, reused by input hash) -> canonicalize (embed `name: definition`,
  average-linkage clustering at `cluster_distance`, gen picks the canonical name from the members, else a logged fallback) -> advisory
  size warnings (never re-clusters) -> topics (gen, validated: every concept in exactly one topic) -> tags (`accepted` if the candidate
  is at least `tag_min_cosine` from the canonical concept, else `needs_review`; no concept = `untagged`) -> prerequisite candidates
  (structural, semantic top 8, LLM per topic; proposals must name a concept or alias) -> evidence pack (<= 4 units) -> batched fresh
  verification by `verify` -> accept only with confidence >= `edge_confidence` and a cited unit from the pack -> insert by descending
  confidence; the DB cycle trigger's rejection is stored as `rejected_cycle` with the path. Candidates without evidence are rejected
  without a model call (`concept_edges` row with no verification, reason `no_evidence_units`).
  Everything is computed in memory and written in ONE fenced transaction that also marks the version `candidate`, queues
  `activate_taxonomy` and finishes the job. A retry starts over (model runs are reused).
- **Activation** (`app/taxonomy_migration.py`): `compute_mappings` (tag Jaccard >= 0.3, else embedding cosine >= 1 - `cluster_distance`;
  same / renamed / merged / split with weights / dropped / new), then one transaction: `concept_migrations` (a deferred DB trigger checks
  weights sum to 1), student state carry-over (`learner_events(kind='migration')`, math in `app/learner.py`), questions and misconceptions
  carry-over (same/renamed/merged only), pointer switch, course `ready`. Any error rolls everything back; the old version keeps serving.
  Until slice 3 adds the bank stage, activation moves the first version through `filling_bank` straight to `ready` (`BANK_STAGE`).
  A source that became ready during a build is covered by the next version, started right after activation.
- **Failure**: a dead build/activation during `updating` marks the version `failed` and returns the course to `ready` on the old version.
  A dead first-build job fails the course; `POST /jobs/{id}/retry` resumes the same version. A failed version is not retried: rebuild.
- **Retrieval**: mode `full` (default) adds graph units before reranking; scope accepts `source_ids`, `concept_ids`, `topic_ids`.
- **API**: `GET /courses/{id}/taxonomy?version=`, `GET /courses/{id}/graph?student_id=&version=`, `POST /courses/{id}/rebuild-taxonomy`.
- **Thresholds**: `cluster_distance`, `tag_min_cosine` (embedder), `edge_confidence` (verifier) come from `thresholds`; without a
  calibrated row `ALLOW_PROVISIONAL_THRESHOLDS=true` seeds a provisional one, and the ids used are stored in the version `config` and on
  every accepted edge. Calibrate with `python eval/calibrate.py <name> <file>` (formats in its docstring; calibration data files do not exist yet).

## Frontend (`frontend/`)

Vite + React + TypeScript, `react-router`, `pdfjs-dist`. The dev server proxies `/api/*` to the backend (`API_URL`, default `http://localhost:8000`).

```bash
cd frontend && npm install
npm run dev          # http://localhost:5173
npm run typecheck && npm test && npm run build
```

Screens: **Upload** (create course, drop a PDF, per-source progress polled every 2 s, retry on dead jobs, state badge) and **Chat**
(claims with citation chips; click a chip to open the PDF page with the cited region highlighted; refusal state with nearest material;
"Outside your course material" box when enabled; derived units labelled "AI description") and **Course map** (cytoscape: topics as
groups, concepts coloured by mastery when a student is given, orange/dashed outlines for review and untagged status, taxonomy warnings,
counts, migration table, tags needing review, rebuild button).

## Running with real models

```bash
docker compose up -d db && cp .env.example .env     # point LLM_BASE_URL at vLLM/Ollama, set PARSER__NAME
cd backend && pip install -e '.[dev]'
uvicorn app.main:app & python -m app.worker
```

The automated tests use deterministic fakes for the LLM, embedder and reranker (`backend/tests/fakes.py`), so they check plumbing and
fail-closed rules, not answer quality.
