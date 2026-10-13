# Development

Slice 1: foundation (database, migrations, lifecycle, durable jobs, worker), model/prompt registry, PDF ingestion, hybrid
retrieval, grounded chat with claim verification, the Slice 1 API and the React frontend. Slice 2 adds the versioned concept taxonomy,
prerequisite graph, tagging, migration/activation, graph expansion in retrieval, the taxonomy/graph API and the course map.
Slice 3 adds the learner model, the verified question bank, the numeric sandbox, grading, selection, reports, students/intake,
tutor micro-checks and the Quiz/Report screens. Slice 4 adds figures (VLM descriptions), PPTX decks, lecture video (ASR, scene
detection, keyframes), cross-modal links, range-capable file serving and the slide/video citation viewer. The evaluation harness (calibration, RAG metrics, simulated students; `docs/evaluation.md`) is Slice 5.
Slice 6 adds the student dashboard with the revision schedule and exam planning, flashcards, Hindi answers, the taxonomy review screen and the final
navigation (see the Slice 6 section). Setup, API summary and the demo are in `README.md` and `docs/demo.md`.
Design source: `SPEC.md` §2, §3, §5, §6, §7, §8, §9, §10, §11.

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
- `GET /ready`: 200 only if the database answers, every migration file is applied with a matching checksum and the embedding model is usable; otherwise 503.
  The body lists `components` (`database`, `embedding`: `ok` or `unavailable: <reason>`, e.g. `model 'bge-m3' is not installed on the endpoint (Ollama: ollama pull bge-m3)`)
  and `warnings` (`ALLOW_PROVISIONAL_THRESHOLDS=true` shows a warning here, in the API and worker logs and in every evaluation result's provenance and banner).
  The embedding check reads the endpoint's model list only: it loads and runs nothing. Use for readiness.

## Tests

The tests use a real PostgreSQL (transactions, triggers, `SKIP LOCKED`, advisory locks, leases). They need a server with the `vector` extension. Each test gets its own database cloned from a migrated template, so the server user needs `CREATEDB`.

```bash
cd backend
TEST_DATABASE_URL=postgresql://tutor:tutor@localhost:5432/tutor pytest      # default value; any database on the server
```

Without a reachable server the run aborts with exit code 2; tests are never skipped.

Tests run in parallel (pytest-xdist, `addopts` in `pyproject.toml`: up to 8 workers); `pytest -n 0` runs them serially, e.g. under a debugger. Each worker reuses one database: after every test it is emptied and the template's seed rows and sequences are restored (`conftest.py`), because a `DROP DATABASE` per test forces a checkpoint and was most of the suite's time.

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
- The bank warm-up (`fill_bank`) and a quiz's `generate_questions` job yield their lease after each question. A quiz's job (priority 5) runs before ingestion and taxonomy work (0) and the warm-up (-10). A yield keeps its checkpoint and retry budget.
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
  Activation moves the first version's course `building_taxonomy -> ready` and queues the `fill_bank` warm-up;
  after an update the course is `ready` at once as well. A source that became ready during a build is covered by the next
  version, started once the course is `ready` (`taxonomy_migration.catch_up`).
- **Failure**: a dead build/activation during `updating` marks the version `failed` and returns the course to `ready` on the old version.
  A dead first-build job fails the course; `POST /jobs/{id}/retry` resumes the same version. A failed version is not retried: rebuild.
- **Retrieval**: mode `full` (default) adds graph units before reranking; scope accepts `source_ids`, `concept_ids`, `topic_ids`.
- **API**: `GET /courses/{id}/taxonomy?version=`, `GET /courses/{id}/graph?student_id=&version=`, `POST /courses/{id}/rebuild-taxonomy`.
- **Thresholds**: `cluster_distance`, `tag_min_cosine` (embedder), `edge_confidence` (verifier) come from `thresholds`; without a
  calibrated row `ALLOW_PROVISIONAL_THRESHOLDS=true` seeds a provisional one, and the ids used are stored in the version `config` and on
  every accepted edge. Calibrate with `python eval/calibrate.py <name> <file>` (formats in its docstring; calibration data files do not exist yet).

## Slice 3: learner model, question bank, assessment

```
activate_taxonomy -> course ready; fill_bank (starter, then expand) # bank.py: one verified medium question per concept, rest in the background
POST /students, POST /students/{id}/intake                       # students.py; topic self-ratings -> concept priors
POST /assessments {kind: quiz|exam, counts: {mcq, msq, numeric}} # ondemand.py: bank questions now, generate_questions job for the rest
POST /assessments {kind: diagnostic, n}                          # selection.py: assessment row + attempts (predicted p, selection record)
GET  /assessments/{id}                                           # questions so far (+ answered, sources) + generation {status, ready, missing, reasons}
GET  /courses/{id}/assessments                                   # the caller's past quizzes of the course, newest first
GET  /courses/{id}/topics                                        # topics.py: topics, concepts, verified summaries, places, prerequisites, mastery
POST /courses/{id}/topics/summaries                              # queue the summary job of the active map (TOPIC_SUMMARIES)
POST /attempts/{id} {choice | choices | value | text}            # grading.py: grade -> learner.apply_observation, ONE savepoint
GET  /assessments/{id}/report                                    # report.py
POST /chat -> passive exposure + micro-check (assessments.kind = 'microcheck')   # tutor.py
```

- **Learner model** (`app/learner.py`): pure rules (`update`, `prior`, `retention`, `schedule`, ...) plus the only writer of
  `student_concepts` (`_commit`: one `learner_events` row and the projection together). Constants are `learner_params` v1 (migration 0002).
  Self-check: `python -m app.learner`. Replay: `learner.replay_mismatches(conn, student_id)` rebuilds the projection from the events in id order,
  checks every event's `before` against the state the previous event left, and compares with `student_concepts` bit for bit
  (migration 0003 makes the state columns `double precision` for this). Mastery/confidence for display and selection use the stored row, or
  the cold-start prior a missing row would get, without writing it; the first graded answer writes the `prior` event and the row.
- **Question bank** (`app/assessment/bank.py`): gen -> structural checks -> blind verification by `verify` (fresh run, key never shown; short
  answers are marked by `verify` against the rubric, pass >= 0.75; numeric answers are compared with the solver) -> dedup (signature,
  stem cosine vs `dedup_stem_cosine`) -> `verified` only at level >= `VERIFY_MIN_LEVEL` (level is DB-computed in `verifications`), else
  `rejected` with `questions.reason`. Nothing is written in a transaction across a model call (`build_candidate` has no DB connection).
  A cell that fails `BANK_MAX_TRIES` times is skipped and listed in the job's checkpoint; a model outage raises and the job retries.
  Only `bank.servable_sql` admits a question to selection.
- **Numeric sandbox** (`assessment/numeric.py`, `numeric_runner.py`): AST allowlist (one `def solve(**p)`, `import math` only, attribute
  allowlist, no `while`, no dunder, no format strings), then `python -I -S` with an empty environment, CPU 2 s, 256 MB, no files or
  processes, 3 s wall clock. Stems are rendered by a plain `{name}` substituter, not `str.format`.
- **Selection** (`assessment/selection.py`): `priority = 0.6(1-m) + 0.4(1-R)`; one-level prerequisite-first substitution (weak concept with a
  weak direct prerequisite, mastery < 0.5, also outside the scope; `microcheck` and `exam` never substitute); at most `ceil(n/3)` per concept;
  unseen question closest to p = 0.675 (prefer 0.6-0.75). Unseen = no attempt by the student with the same signature or a stem at cosine >=
  `dedup_stem_cosine`; a numeric question is re-asked with new parameters until its grid is used up. No candidate = verified fallback and an urgent refill (SPEC §10.4); nothing is written in the request.
  The diagnostic is stateless: each call derives the frontier from the assessment's attempts (`diagnostic_frontier`); `POST /attempts/{id}`
  returns `next_question` and `assessment_done`. Budget: `min(n, DIAGNOSTIC_MAX_QUESTIONS)`.
- **Taxonomy versions**: an assessment stores its version; selection, grading, reports and learner updates only use concepts of that version.
  A carried question keeps its v1 misconception ids in `options`; grading resolves them to the new version's copy (`migrated_from_id`).
- **Errors**: 404 unknown student/course/attempt/assessment, 409 course state or already answered, 422 bad scope/response/intake, 503 model
  or solver failure while grading (nothing is recorded; the attempt can be answered again).
- New settings: `BANK_MAX_TRIES` (3), `DIAGNOSTIC_MAX_QUESTIONS` (10), `BANK_FILL_MODE`, `BANK_STARTER_PER_CONCEPT`, `BANK_STARTER_CONCEPT_CAP`,
  `BANK_BACKGROUND_EXPANSION`, `BANK_QUESTIONS_PER_CELL`, `BANK_REFILL_THRESHOLD` (`BANK_WARM_PER_SOURCE` is no longer read). Prompts: `gen_question`, `blind_answer` (v2 adds the answer format, needed for multiple-select), `mark_keypoints`,
  `pick_misconception`.
- **On demand** (`assessment/ondemand.py`, migration 0017): question types are `mcq` (single correct), `msq` (multiple correct) and
  `numeric`; short answers are graded but no longer written. Tests that need a full bank use `conftest.fill_full_bank` (the `bankc` fixture
  calls it); the test settings turn the starter fill and the expansion off (`bank_starter_per_concept=0`,
  `bank_background_expansion=False`) unless a test sets them.
- Tests use the lexical fakes in `tests/fakes.py`; hooks on `FakeChat` (`question_hook`, `blind_hook`, `marks_hook`, `pick_hook`) let a
  test make the generator or verifier misbehave.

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
counts, migration table, tags needing review, rebuild button). The app now creates one quiet default learner profile instead of
showing a student picker. Slice 3 adds **Quiz** (diagnostic / quiz / exam, scope and type pickers, question runner with per-answer feedback, citation chips,
misconception note and the verification level per question) and **Report** (score, weak concepts, misconceptions, next concepts,
"Practice these"); a chat answer carries an inline micro-check.

## Running with real models (Ollama test stack)

```bash
docker compose up -d db && cp .env.example .env     # the example is the Ollama stack below; set DATABASE_URL, PARSER__NAME
ollama pull bge-m3 && ollama pull qwen3:4b && ollama pull gemma3:4b && ollama pull qwen2.5vl:7b   # bge-m3 first: ingestion needs it
cd backend && python3.11 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements.lock && pip install --no-deps -e .
python -m app.smoke --audio path/to/short_speech.wav     # exit 0 only if every check passed
uvicorn app.main:app & python -m app.worker
```

| Role | Model | Where |
|---|---|---|
| gen | `qwen3:4b` (family qwen) | Ollama |
| verify | `gemma3:4b` (family gemma) | Ollama |
| vlm | `qwen2.5vl:7b` | Ollama |
| embed | `bge-m3` (1024-d) | Ollama (`EMBED_BACKEND=endpoint`) or in-process (`local`) |
| rerank | `BAAI/bge-reranker-v2-m3` | in-process, FlagEmbedding |
| asr | `large-v3` (or `Systran/faster-whisper-large-v3`) | in-process, faster-whisper; `faster-whisper-large-v3` is rejected at startup |
| judge | not set | final evaluation only; independent family; see NEEDED.md |

Models are loaded and unloaded by Ollama as calls arrive; nothing assumes two models are resident together (a role switch can cost a load, so the first call after
a switch is slow: `LLM_TIMEOUT_SECONDS`). The smoke test and `/ready` check that models are *installed*, never that they are loaded.

**Smoke test** (`python -m app.smoke`, no database): Ollama reachable; gen, verify, vlm, embed installed (judge not required); reranker and Whisper packages import;
one structured generator response; one verifier response (and its family differs from the generator's); one vision description of a generated chart; one
embedding with 1024 dimensions; one rerank (relevant passage first); one Whisper transcription of `--audio`. It proves plumbing and output shape only.
`--only generator,verifier` runs the named checks. nvidia-smi memory is read before and after every model check and printed.

**Device policy** (`app/devices.py`, optional; the local profile sets none and each library picks its device as before). `<ROLE>__DEVICE` is `cpu` or `cuda:N`,
N = the physical GPU (nvidia-smi index; use `CUDA_DEVICE_ORDER=PCI_BUS_ID`). A process started with `CUDA_VISIBLE_DEVICES=1` calls physical GPU 1 `cuda:0`:
`devices.visible_device` translates, and a GPU hidden from the process is an error, never a fallback. In-process models (reranker, Whisper, Docling, the embedder with
`EMBED_BACKEND=local`) are loaded on exactly that device. For gen, verify and vlm the device states the GPU their endpoint is pinned to; `<ROLE>__BASE_URL` gives a role
its own Ollama. `ASR__COMPUTE_TYPE` is the CTranslate2 type. The API and the worker log the assignment at start; `python -m app.devices` prints it. With a device set,
the role's smoke check must prove it: an endpoint role is checked alone on its emptied endpoint (Ollama `/api/ps` fully in VRAM, the physical GPU holds it, no other
GPU grew), a `cpu` role must leave every GPU's memory unchanged.

**Structured output** (`app/structured.py`, `app/llm.py`): `PROMPT_SCHEMAS` maps each of the 15 prompts to its Pydantic schema. `STRUCTURED_OUTPUT=auto` sends a strict JSON schema
(`response_format=json_schema`; every property required, no extra properties) when `unsupported()` finds the schema inside the subset Ollama's grammar converter handles;
otherwise it requests `json_object` and appends the schema to the prompt. In both modes the reply is validated with Pydantic; an invalid reply is retried once with the
validation error; a second failure raises `InvalidOutput` and the caller fails closed. `python -m app.structured` prints the audit. The audit is static and conservative:
it does not prove that a given Ollama version accepts a schema (the smoke test and NEEDED.md D1 do). Set `STRUCTURED_OUTPUT=json` if a server rejects `json_schema`.
The mode is part of the recorded run params, so changing it never replays runs made in the other mode.

**Dependencies.** `backend/pyproject.toml` holds ranges (Python `>=3.11,<3.13`; `.python-version` is 3.11); `backend/requirements.lock` holds exact versions with hashes
(Linux x86-64, Python 3.11, `dev` extra). Regenerate after changing the ranges, on the target platform:

```bash
pip install uv                                   # once
cd backend && uv pip compile pyproject.toml --extra dev --python-version 3.11 --generate-hashes -o requirements.lock
uv pip install --python .venv/bin/python --require-hashes -r requirements.lock && uv pip install --no-deps -e .   # or the pip form in README
```

The automated tests use deterministic fakes for the LLM, embedder and reranker (`backend/tests/fakes.py`), so they check plumbing and
fail-closed rules, not answer quality.

## Slice 4: figures, slides, video, cross-modal links

```
ingest_source: .pdf | .pptx (soffice -> converted.pdf, slide = page) | .mp4/.webm/.mkv (ffprobe, ASR, scene cuts, keyframes)
   last source ready, same transaction: a ready video AND ready page/slide units -> crosslink job, else ingesting -> building_taxonomy
crosslink (one fenced transaction): keyframe -> closest page/slide unit >= crosslink_cosine, then ingesting -> building_taxonomy
```

- **Providers** (`app/ingest/media.py`): `Media` = converter, prober, transcriber, scene detector, frame grabber. Real ones wrap `soffice`,
  `ffprobe`/`ffmpeg` (argument lists, timeouts), faster-whisper and PySceneDetect and import lazily. `Models(..., media=...)` injects fakes
  (`backend/tests/fakes.py`: deterministic converter, ASR, scenes, frames, VLM hook). No test loads a model or starts a tool.
- **Uploads** (`app/sources.py`): `.pdf`, `.pptx`, `.mp4`, `.webm`, `.mkv`; magic bytes; PPTX must be a bounded OOXML zip (no `..`/absolute names, no
  macros, entry/size/ratio limits, slides present); video must pass the probe (picture track, `MAX_VIDEO_SECONDS`). Caps: 2 GB video, 200 MB else.
  Nothing is stored when a check fails.
- **Figures** (`ingest/figures.py`): parser pictures (Docling `picture`, or PyMuPDF images and vector-drawing clusters) are cropped at 150 dpi and
  described by the VLM (`describe_figure` prompt, JSON schema `FigureDescription`). Result: a `derived` `figure` unit with the region's page and bbox,
  `ingest_key = p{page}:f{n}`; a deck also gets `p{page}:slide` for every slide whose text covers at most 80 % of the page. Images are files under
  `data/{course}/{source}/derived/` and rows in `source_artifacts`; a citation of a derived unit is labelled "AI description of figure / slide / video frame".
- **Video** (`ingest/video.py`): one `asr` run stores words, scene cuts and duration (a retry reuses it). Segments come from scene cuts; a segment over 120 s is split
  at the sentence end nearest to an even split. Units: `s{n}` transcript (`t_start`/`t_end`, words by midpoint) and `k{n}` keyframe description (middle frame,
  parent = the transcript unit). Checkpoint `{next_segment}`, commits of 8 segments.
- **Atomicity** (`ingest/units.py`): a group of units, artifact rows, progress and checkpoint commit in one fenced transaction. A worker calls `ctx.fence()` before files and
  VLM calls, so a stale worker stops early. A source that fails on its last attempt is abandoned: units retired, links and artifact rows deleted, files removed, checkpoint reset.
- **Crosslink** (`ingest/crosslink.py`): top 1 per keyframe, same course, same embedder, exact scan. Threshold `crosslink_cosine`: calibrated row, else provisional (only with
  `ALLOW_PROVISIONAL_THRESHOLDS`), else the job fails loudly. The DB trigger `unit_links_guard` refuses cross-course links. `eval/calibrate.py crosslink_cosine crosslinks.jsonl`.
- **Serving**: `GET /sources/{id}/file` (PDF, converted deck as PDF, video; Range/206/416), `GET /units/{id}/image` (crop, slide render or keyframe), `GET /units/{id}` (`linked` = eligible linked units).
- **Frontend**: `citation.ts` (pure: viewer target, labels, AI label), `VideoView` (seeks to `t_start`), linked chips in `CitationPanel` switch between video and slide/page.

## Slice 6: dashboard, flashcards, Hindi, taxonomy review

```
GET   /students/{id}/dashboard?course_id=&daily_minutes=     dashboard.py   read only
GET   /students/{id}/flashcards?course_id=&concept_ids=&topic_ids=&limit=     flashcards.py   read only, no model call
PATCH /students/{id}                                         students.update_student (goals, exam date, language; never learner state)
POST  /chat                                                  tutor.chat_turn -> translate.translate_answer for a Hindi student, last
POST  /courses/{id}/taxonomy/review                          taxonomy_review.create_review -> candidate version (ready course, no pending version)
POST  /courses/{id}/taxonomy/{v}/activate | /reject          activate: ready -> updating + activate_taxonomy job; reject: candidate -> rejected
GET   /courses/{id}/concepts/{cid}/units?version=            units tagged with a concept (needed to split one)
```

- **Dashboard** (`app/dashboard.py`): concepts of the active version with mastery/confidence from the stored state or the cold-start prior a missing row
  would get (`learner.current_states`, nothing written), grouped by topic; `learner.schedule` gives the order and, with an exam date, spreads the due
  concepts over the remaining days at most `daily_minutes/4` a day. `exam_plan.over_capacity` is true when more concepts are due than days x cap (the last day then
  carries the overflow) or the date has passed. `status` is `new` (never practiced), `review` or `overdue` (due date before today). Recent reports are summarised
  from finished non-microcheck assessments; they use the same attempts as `GET /assessments/{id}/report`.
- **Flashcards** (`app/flashcards.py`): one card per servable question (`bank.servable_sql`: verified, passed, level >= `VERIFY_MIN_LEVEL`) that still has a
  live source/derived evidence unit. MCQ front lists the options, the back is the stored correct option; short back = the rubric key points; numeric uses the first
  value of each parameter range and the sandbox solver, so a card is stable. At most 2 cards per concept, concepts in schedule order. Cards carry the question's
  citations. Nothing is written and no learner event exists for studying a card.
- **Hindi** (`app/translate.py`, prompt `translate.v1`, role `gen`): runs after grounding, the learner update and the micro-check, so the English answer, its
  stored claims (`answer_claims` stay English), retrieval, citations, learner events, follow-up history and grading are final before it. Output must be one
  translation per shown claim (by idx), contain Devanagari, no `[U<id>]` label, and keep every number of the English claim; anything else, or a model error,
  fails closed to English with `translation_failed`. A good translation sets `answers.translation_run_id` and fills `Claim.original_text` with the English text.
  The micro-check question and feedback stay English.
- **Taxonomy review** (`app/taxonomy_review.py`): edits are applied to the ACTIVE version as one set: tag decisions first (`needs_review` -> accepted/rejected),
  then structural edits (rename, merge, split, delete); a concept can be touched by one structural edit only. A split must assign every accepted unit of the concept
  to exactly one part and needs its `needs_review` tags resolved first. The result is the next version, status `candidate`, `config.review = {reviewer,
  base_version, at, edits}`. Accepted edges are remapped (merged edges union, self loops dropped, a remapped edge that closes a cycle becomes `rejected_cycle`);
  other edges and `rejected` tags of a split concept are not carried. The migration table is written at review time from the edits, with the reviewer in each row's
  evidence (`same` / `renamed` / `merged` / `split` with weights / `dropped`), and `activate_taxonomy` uses the stored rows instead of computing them from tag
  overlap, then runs the normal atomic activation (learner state through `learner_events(kind='migration')`, questions, misconceptions). Embeddings of renamed, merged and
  split concepts are recomputed (`embed` run); other concepts copy theirs. An activation that fails returns the course to `ready` on the old version. A later
  automatic rebuild starts from the units again and does not keep reviewer edits.
- **Frontend**: Dashboard (plan + language form, mastery per topic, schedule by day, recent reports, embedded course map), Flashcards (flip, topic filter, citation panel),
  Review (versions and migration tables, concept table with rename/merge/split/delete, tag decisions, pending edits, candidate with activate/reject), Chat shows the Hindi marker
  with a "Show English" toggle. Pure logic is in `dashboardLogic.ts` and `reviewLogic.ts` with unit tests.
- **Tests**: `tests/test_slice6.py` (dashboard, exam plan, flashcards, Hindi, review: rename/merge/split/delete/tag, validation, lifecycle, failed activation),
  `tests/test_slice6_demo.py` (PDF + PPTX + video end to end).
