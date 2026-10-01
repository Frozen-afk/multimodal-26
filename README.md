# Track D Study Companion

A personalised study companion for a course made of PDFs, slide decks and lecture videos. It answers questions only from the
uploaded material (every claim is checked against the passages it cites, and every citation opens the exact page, slide or video
second), builds a versioned concept map with prerequisites, quizzes the student from a verified question bank, models what the student
knows (with forgetting), and shows it on a dashboard with a revision schedule.

Status: all six slices are implemented and pass the automated checks with **deterministic stand-in models**. Nothing here has been run
with the real models yet, and no evaluation number in this repository is a real-model result (see [Validation status](#validation-status)).

## What it does

| Area | Behaviour |
|---|---|
| Grounded chat | Hybrid retrieval (full-text + vector, RRF, rerank, concept-graph expansion), evidence-sufficiency check, per-claim verification by a second model, refusal when the material does not cover the question. Outside knowledge is off by default and, when on, shown separately and never used for grading or learner state. |
| Citations | `page` + `bbox` for PDFs, slide number for decks, `t_start`/`t_end` for video. Figure and keyframe descriptions are labelled "AI description". Linked chips switch between a slide and the video frame that shows it. |
| Concept map | Versioned taxonomy (extraction, synonym clustering, topics, tags, prerequisite edges verified by a second model, acyclic by a database trigger). Rebuilding creates a new version with a migration table; learner state, questions and misconceptions carry over. |
| Taxonomy review | Rename, merge, split, delete concepts and resolve tags that wait for review. Edits create a *candidate* version (reviewer recorded in the migration evidence); activate it or reject it. |
| Assessment | Pre-generated question bank (MCQ with named misconceptions, short answer with a cited rubric, numeric with a sandboxed solver), blind cross-model verification, adaptive selection (prerequisite first, no repeats), diagnostic for new students, cited feedback, report with weak concepts and misconceptions. |
| Learner model | Deterministic (no LLM): logistic EKF update per concept, forgetting half-life, prerequisite prior, append-only event log that replays to the stored state. |
| Dashboard | Mastery and confidence per topic and concept, revision schedule, exam-date planning (says so when the plan cannot fit), recent reports, course map coloured by mastery. Read only. |
| Flashcards | Made only from verified, source-backed bank questions; no model call; studying a card never changes learner state. |
| Hindi | The grounded English answer is translated afterwards. Citations, grading, retrieval and learner state are untouched; a bad translation falls back to English. |

## Repository layout

```
backend/app/        FastAPI app, durable job worker, ingestion, taxonomy, retrieval, grounding, learner, assessment, dashboard
backend/tests/      pytest suite (real PostgreSQL, deterministic fakes), schema_check.sql
frontend/           Vite + React + TypeScript (Upload, Chat, Quiz, Report, Dashboard, Flashcards, Course map, Review)
eval/               gold splits + manifest, calibrate.py, rag_eval.py, simulate.py, run_all.py
docs/               development.md (internals), evaluation.md (methods), demo.md (demo script + validation checklist)
docker-compose.yml  Postgres 16 + pgvector
.env.example        endpoint, model roles, prompt versions, flags
```

## Setup (reproducible)

Requirements: **Python 3.11 or 3.12** (3.11 is the tested one; not 3.13+, see `backend/pyproject.toml`), Node 20+, PostgreSQL 16 with the
`vector` extension. For real models also Ollama (the test stack below; any OpenAI-compatible endpoint works), plus `soffice` (decks) and
`ffmpeg`/`ffprobe` (video) on `PATH`.

Real-model test stack (all roles configurable in `.env`): Ollama with `qwen3:4b` (generator), `gemma3:4b` (verifier, another family),
`qwen2.5vl:7b` (vision) and `bge-m3` (embeddings, **`ollama pull bge-m3` first**), in-process `BAAI/bge-reranker-v2-m3` and faster-whisper
`large-v3`. Ollama loads and unloads models on demand; they need not fit in memory together. The judge is separate and optional.

```bash
# 1. database
docker compose up -d db                       # or any PostgreSQL 16 + pgvector; see "Without Docker"
cp .env.example .env                          # then edit LLM_BASE_URL and the model names

# 2. backend (applies pending migrations on startup)
cd backend
python3.11 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements.lock && pip install --no-deps -e .   # exact versions (docling, FlagEmbedding, ...)
python -m app.smoke --audio sample.wav        # real-stack smoke test (needs Ollama + models; see docs/development.md)
uvicorn app.main:app --reload                 # API on :8000
python -m app.worker                          # job worker (run several to scale)

# 3. frontend
cd ../frontend && npm install && npm run dev  # http://localhost:5173, proxies /api to :8000
```

`PARSER__NAME=pymupdf` ingests PDFs without downloading the Docling layout model. Models load lazily, so starting the API downloads nothing.

**Without Docker.** The `pgserver` wheel bundles PostgreSQL 16 and pgvector:

```bash
pip install pgserver
python -c "import pgserver; s = pgserver.get_server('/tmp/pgdata'); print(s.get_uri())"
```

Use the printed URI as `DATABASE_URL` / `TEST_DATABASE_URL`. The snapshot test (`pg_dump`) needs `PGHOST` (the socket directory) and `PGUSER=postgres`
exported, or `PG_DUMP` set to a command that reaches the server (see `docs/development.md`).

## Validation (automated, no real models)

```bash
cd backend
TEST_DATABASE_URL=postgresql://tutor:tutor@localhost:5432/tutor pytest      # whole backend suite incl. schema_check.sql and the schema snapshot
ruff check . ../eval                                                         # lint
python -m app.learner                                                        # learner self-check
python ../eval/gold/build.py verify                                          # gold splits match the frozen manifest
cd ../frontend && npm run typecheck && npm test && npm run build
```

The suite uses a real PostgreSQL and deterministic stand-ins for the LLM, embedder, reranker and media tools (`backend/tests/fakes.py`). It checks
plumbing and fail-closed rules, not answer quality. `docs/demo.md` has the end-to-end demo flow and the final validation checklist.

## API summary

| Method | Path | Purpose |
|---|---|---|
| POST, GET | `/courses`, `/courses/{id}` | create; state, sources, job progress, taxonomy warnings |
| POST | `/courses/{id}/sources` | upload `.pdf`, `.pptx`, `.mp4`, `.webm`, `.mkv` (magic bytes checked, duplicates return the existing source) |
| POST | `/courses/{id}/rebuild-taxonomy`, `/archive` | new taxonomy version; archive |
| GET | `/courses/{id}/taxonomy?version=`, `/graph?student_id=` | concepts, tags, migrations, versions; mastery-coloured graph |
| GET | `/courses/{id}/concepts/{cid}/units?version=` | units tagged with a concept |
| POST | `/courses/{id}/taxonomy/review` | reviewer edits -> candidate version |
| POST | `/courses/{id}/taxonomy/{v}/activate`, `/reject` | activate (queues `activate_taxonomy`) or reject a reviewed candidate |
| POST | `/jobs/{id}/retry` | re-queue a dead job |
| GET | `/sources/{id}/file`, `/units/{id}`, `/units/{id}/image` | original file (Range), citation, figure/keyframe image |
| POST | `/chat` | grounded answer (+ micro-check; Hindi for a Hindi student) |
| POST, GET, PATCH | `/students`, `/students/{id}` | create, list, update goals / exam date / language |
| POST | `/students/{id}/intake` | topic self-ratings |
| POST | `/assessments`, `/attempts/{id}` | start a diagnostic / quiz / exam; answer |
| GET | `/assessments/{id}/report` | weak concepts, misconceptions, next concepts |
| GET | `/students/{id}/dashboard?course_id=&daily_minutes=` | mastery, schedule, exam plan, recent reports |
| GET | `/students/{id}/flashcards?course_id=&concept_ids=&topic_ids=&limit=` | flashcards from the verified bank |
| GET | `/health`, `/ready` | liveness; database + migrations + embedding model, plus warnings |

Errors are `{detail}` with a 4xx/5xx status; a course state that does not allow an action returns 409. There is no authentication: a student is picked
from a list. Do not expose it publicly without adding auth.

## Design rules the code keeps

- **Grounding.** A source claim is shown only if a different model confirms it against its own citations; a missing or duplicated verdict fails closed.
- **Provenance.** Every stored result records the models, prompts, thresholds and parameters that produced it (append-only run, verification and learner-event tables).
- **Versions.** A taxonomy build or review never edits another version; activation is one transaction and the old version serves until it commits.
- **Verification level.** Only questions verified at the configured level (default cross-model) are served, and the level is shown.
- **Learner state.** Only graded answers move mastery. Chat gives passive exposure only; outside knowledge, translation and flashcards never reach it.
- **Thresholds** are calibrated per model on the calibration split; heldout data is never used for tuning (`eval/gold/MANIFEST.json`).

## Validation status

Implemented and covered by automated checks (fake providers): everything above. **Pending external validation** (not run, no blocker for the code):
real Docling / LibreOffice / ffmpeg / faster-whisper / PySceneDetect / bge-m3 / Qwen / Gemma stack; JSON-schema decoding of every prompt with real
models; Hindi translation quality; question quality and verification agreement; threshold calibration with real model scores; a real-model evaluation
run (`eval/run_all.py --provider real`) and human claim labels; browser and screen-recording checks of the UI. `docs/demo.md` lists them as a checklist.
The recorded fake-provider simulation shows the adaptive policy **not** beating the baselines on true mastery gain; it is kept as found and is not a
finding about the real system (`docs/evaluation.md`).
