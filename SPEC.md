# Implementation Specification — Track D Study Companion

Architecture source: [`plan.md`](plan.md) (approved). Problem statement: `Track D.pdf`.
This file turns the plan into build instructions: layout, data model, algorithms with constants, API, screens, evaluation, and a definition of done per slice. Nothing is implemented yet; modules are stubs whose docstrings point back to the sections below.

These files are already concrete because every other part depends on them:

- `backend/app/migrations/0001_initial.sql`: all storage (Postgres + pgvector, graph included). This is the schema.
- `backend/app/schema.sql`: reference snapshot generated from the migrations. Never applied.
- `backend/app/models.py`: Pydantic contracts for API and LLM structured output.
- `backend/app/config.py` and `.env.example`: settings, model roles, prompt versions.
- `backend/tests/schema_check.sql`: constraint self-check for the migrations.

When the design changes, add a migration and update the contracts first. Then update this file.

---

## 1. Repository layout

```
.
├── plan.md                 approved architecture review
├── SPEC.md                 this file
├── docker-compose.yml      Postgres 16 + pgvector
├── .env.example            endpoint, model roles, prompt versions, flags
├── data/                   uploads + derived files, gitignored: data/{course_id}/{source_id}/...
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py         FastAPI routes (§11)
│   │   ├── worker.py       durable job worker process (§5.0)
│   │   ├── config.py       settings (§2)
│   │   ├── db.py           connection pool, migration runner (§3.1)
│   │   ├── migrations/     NNNN_name.sql, forward-only (§3.1)
│   │   ├── schema.sql      reference snapshot, generated (§3.1)
│   │   ├── models.py       contracts (§4)
│   │   ├── llm.py          role-based LLM client, embed, rerank, run recording (§2)
│   │   ├── prompts/        {name}.v{N}.txt, versioned templates (§2.2)
│   │   ├── ingest/         jobs, pdf, figures, video, crosslink (§5)
│   │   ├── taxonomy.py     versioned concept pipeline and migration (§6)
│   │   ├── retrieval.py    hybrid search (§7)
│   │   ├── grounding.py    claim check (§8)
│   │   ├── learner.py      learner model (§9)
│   │   ├── assessment/     bank, numeric, grading, selection, report (§10)
│   │   └── tutor.py        chat turn (§10.5)
│   └── tests/              one check per non-trivial module (§13)
├── frontend/               Vite + React + TS (§11.2), scaffolded in slice 1
└── eval/
    ├── gold/               dev/, calibration/, heldout/ (§12.1)
    ├── calibrate.py        threshold calibration per model (§2.3)
    ├── rag_eval.py
    ├── simulate.py
    └── results/            generated tables + JSON, gitignored
```

Rules: no ORM (raw SQL via psycopg), no LangGraph (plain functions with a retry loop), no graph DB, no vector DB other than pgvector, no object storage, no external queue (jobs live in Postgres). Each module owns its SQL.

## 2. Stack, models, prompts, thresholds

| Concern | Choice |
|---|---|
| API | FastAPI. Long work never runs in the request; it is a job (§5.0) |
| Worker | `python -m app.worker`, one or more processes, Postgres-backed queue |
| DB | Postgres 16 + pgvector (HNSW, cosine), FTS with `ts_rank_cd` |
| LLM serving | One OpenAI-compatible endpoint (vLLM preferred, Ollama OK) |
| Generator (`gen`) | Qwen2.5-14B-Instruct class |
| Verifier (`verify`) | Different family by default: Gemma-3-12B or Llama-3.1-8B |
| Vision (`vlm`) | Qwen2.5-VL-7B class |
| Judge (`judge`) | Strongest model available, preferably a family used by neither `gen` nor `verify`. Named in every results table |
| Embeddings | `BAAI/bge-m3` (1024-d, multilingual), in-process |
| Reranker | `BAAI/bge-reranker-v2-m3`, in-process |
| PDF | Docling (layout + bbox), PyMuPDF (renders, crops) |
| Slides | `soffice --headless --convert-to pdf`, then the PDF path |
| Video | faster-whisper (word timestamps), PySceneDetect |

### 2.1 Model configuration

Each role (`gen`, `verify`, `vlm`, `judge`, `embed`, `rerank`, `asr`, `parser`) is configured with an explicit `KIND`, `NAME`, `FAMILY` and `VERSION` (`GEN__NAME=...`, see `.env.example`). The family is stated, never parsed from the name. At startup, each role's spec is upserted into `model_configs` (`UNIQUE(name, version)`). If a stored row with the same name and version has a different family, startup fails.

`llm.complete(role, prompt_name, variables, schema)` is the only LLM entry point. It:
1. loads the pinned prompt version,
2. with `schema`, sends `response_format={"type":"json_schema", ...}` built from the Pydantic model, validates the result, and retries once with the validation error,
3. writes one `model_runs` row (model id, role, prompt id, params, input hash, output, status, tokens, latency, job id).

`embed`, `rerank`, `asr` and `parse` calls write one `model_runs` row per batch. Code never names a model directly.

**Reuse:** a call whose `(model_id, prompt_id, input_sha256)` matches an `ok` run returns the stored output, unless the caller sets `fresh=True`. Verifier calls always set `fresh=True`. This makes retried jobs and taxonomy rebuilds cheap and deterministic.

### 2.2 Prompt versions

Templates live in `backend/app/prompts/{name}.v{N}.txt`. `PROMPT_VERSIONS` pins one version per prompt name. `config.PROMPT_NAMES` lists every name, and startup fails if one is missing. At startup, each pinned template is hashed and upserted into `prompts`. If `(name, version)` already exists with a different hash, startup fails, because the template was edited without a version bump.

### 2.3 Thresholds calibrated per model

A threshold value depends on the model that produces the score, so thresholds are stored per model in `thresholds (name, model_id, value, method, distribution, metrics, calibration_sha)`. At most one row per `(name, model_id)` is active.

| Threshold | Scoring model | Calibration data (`calibration/` split only) | Objective |
|---|---|---|---|
| `sufficiency` | reranker | `rag.jsonl` (answerable vs off-material) | max refusal F1 |
| `cluster_distance` | embedder | `synonyms.jsonl` (synonym pairs + hard negatives) | max pair F1 |
| `tag_min_cosine` | embedder | `synonyms.jsonl` candidate→canonical matches | precision ≥ 0.9, then max recall |
| `crosslink_cosine` | embedder | `crosslinks.jsonl` (labelled keyframe↔slide pairs) | max F1 |
| `dedup_stem_cosine` | embedder | paraphrase pairs vs distinct same-concept questions from the bank | max F1 |
| `edge_confidence` | verifier LLM | `prereqs.jsonl` (labelled concept pairs) | max F1 |

`eval/calibrate.py` scores the calibration data with the configured model. It stores the per-class score quantiles (5/25/50/75/95) and n in `distribution`, sweeps the threshold, stores the chosen value and objective in `metrics`, records the calibration file's sha256, and activates the row. A threshold is only used for the model it was calibrated on. Changing a model therefore means recalibrating, and old values are never silently reused.

If a threshold has no calibrated row, the code falls back to a `provisional` row (seeded from `PROVISIONAL_THRESHOLDS`), but only when `ALLOW_PROVISIONAL_THRESHOLDS=true`. Otherwise the feature that needs it fails loudly. Every retrieval, link, tag, edge and dedup decision records the threshold row id it used, so eval results show when provisional values were in play.

## 3. Data model

See `migrations/0001_initial.sql`. The DB enforces what it can: CHECKs, composite FKs and triggers. The code must keep the rest.

### 3.1 Migrations

- Files `backend/app/migrations/NNNN_name.sql` are applied in numeric order by `db.migrate()` at API and worker startup.
- Each file is applied in its own transaction and recorded in `schema_migrations(version, name, sha256, applied_at)`. The runner holds `pg_advisory_lock` so that API and worker startups do not race.
- Forward-only. A file that is already applied is never edited. If an applied file's sha256 differs from the recorded one, startup fails. A fix is always a new file.
- A migration that changes data (backfill) does so in batches and is idempotent.
- `schema.sql` is a reference snapshot only. Regenerate it after each new migration with `pg_dump --schema-only` on a freshly migrated empty DB (command in its header). A test fails if the snapshot differs from a fresh dump.
- `backend/tests/schema_check.sql` exercises the constraints and must pass after every migration.
- Changing the embedding model's dimension is a migration (column type plus re-embed job), not a config change.

### 3.2 Course lifecycle

States (`course_state`):

| State | Meaning | Chat | Assessments |
|---|---|---|---|
| `created` | course exists, no ingestion started | no | no |
| `ingesting` | at least one source ingest job is pending/running | no | no |
| `building_taxonomy` | first taxonomy version being built | no | no |
| `filling_bank` | taxonomy active, question bank filling | yes | no |
| `ready` | serving | yes | yes |
| `updating` | new version being built; the active version keeps serving | yes | yes |
| `failed` | a first-build stage exhausted its retries; nothing to serve | no | no |
| `archived` | read-only, terminal | no | no |

Allowed transitions (seeded in `course_state_transitions`):

```
created ─► ingesting ─► building_taxonomy ─► filling_bank ─► ready ◄─► updating
   │            │               │                  │            │
   └────────────┴───────────────┴──────────────────┴─► failed   └─► archived
failed ─► ingesting | building_taxonomy | filling_bank   (resume at the failed stage)
created | failed ─► archived
```

- The only way to change state is to `INSERT INTO course_events (course_id, from_state, to_state, reason, job_id)`. A trigger locks the course row. It rejects the insert if `from_state` is not the current state (stale writer) or if the pair is not allowed. Direct `UPDATE courses SET state` is rejected.
- CHECK: states `filling_bank`, `ready` and `updating` require `active_taxonomy_version_id`.
- `updating` never goes to `failed`. A failed update returns to `ready` (reason `update_failed:<job id>`) with the old version still active, and the failed version is marked `failed`.
- A source uploaded during `building_taxonomy` or `filling_bank` is ingested immediately. Its units become retrievable when its source is `ready`, and it is tagged by the next taxonomy version, which is started when the course reaches `ready` (`ready → updating`).
- Routes check the state table above and return 409 when the state does not allow the action.

### 3.3 Content units: source, derived, generated

| origin | What | Location | Provenance | Retrieval / citation |
|---|---|---|---|---|
| `source` | text taken from a file location: text, table, transcript | required: `page` + `bbox`, or `t_start` < `t_end`. Plus `source_id`, `order_idx`, `ingest_key` | `extraction_run_id` (parser/ASR run) | yes / yes |
| `derived` | model interpretation of a located region: figure or keyframe description | same as source | `model_run_id` (VLM run). `parent_unit_id` optional | yes / yes, and the chip is labelled "AI description of figure" |
| `generated` | model-written text with no location: notes, summaries | must be absent | `model_run_id` | never retrieved as evidence / never cited |

All of these rules are DB CHECKs. Citations (`claim_citations`) and question evidence (`question_sources`) reference `content_units(id, origin)` through a composite FK, and their `unit_origin` column only allows `source` or `derived`. A generated unit therefore cannot become evidence.

Units are never deleted while their course exists. A retired source sets `retired_at` on its units, which removes them from retrieval but keeps old citations resolvable. `ingest_key` (for example `p12:b3`) is deterministic per source, so a retried ingest attempt upserts instead of creating duplicates.

### 3.4 Other invariants

- `concepts` belong to a `taxonomy_versions` row. Concept ids are per version. `parent_id` is PART_OF inside the same version (composite FK).
- `concept_edges` holds candidates and verdicts. Only `status='accepted'` rows form the graph (view `prerequisites`), and they stay acyclic. A trigger rejects any accepted edge that would close a cycle, under a per-version advisory lock.
- `unit_concepts.role` replaces the EXPLAINS / EXAMPLE_OF edge types. Only `status='accepted'` tags feed the learner model, question generation and concept-scoped retrieval.
- `questions.b` is the calibrated difficulty. The label only sets its starting value: easy −1.0, medium 0.0, hard +1.0, with `b_var` = 1.0.
- Learner state lives only in `student_concepts` (current projection) and `learner_events` (append-only log).
- Misconceptions are rows tied to a concept. MCQ distractors reference them via `options[i].misconception_id`.
- Provenance tables (`model_runs`, `verifications`, `learner_events`, `retrieval_results`, `answer_claims`, `claim_citations`, `course_events`, `model_configs`, `prompts`, `learner_params`) reject UPDATE. DELETE happens only through course or student deletion cascades.

Graph queries use recursive CTEs over the view, for example all prerequisites of concept X:

```sql
WITH RECURSIVE pre(id) AS (
  SELECT src FROM prerequisites WHERE dst = $1
  UNION SELECT p.src FROM prerequisites p JOIN pre ON p.dst = pre.id)
SELECT * FROM concepts WHERE id IN (SELECT id FROM pre);
```

### 3.5 Provenance chain

Every stored result can be traced to the inputs, models, prompts, thresholds and parameters that produced it:

| Artifact | Records |
|---|---|
| source | file sha256, bytes |
| content unit | origin, source location, `extraction_run_id` / `model_run_id`, `embedding_model_id`, `content_sha256` |
| taxonomy version | `config` (model ids, prompt versions, threshold ids, source ids covered), parent version, warnings |
| concept | version, `created_by_run_id`, aliases |
| tag | version, `unit_tagging.extraction_run_id`, `match_cosine`, status |
| prerequisite edge | candidate sources, verification (runs, level), confidence, threshold id, evidence units |
| concept migration | from/to concept, kind, weight, evidence |
| retrieval | query, scope, mode, embedder/reranker ids, taxonomy version, threshold id, sufficiency run, every candidate with its ranks and scores, via/graph path |
| answer | retrieval, generator run, verification (level), outside flag, all claims with verdicts and dispositions, citations, translation run |
| question | generator run, verification (level), taxonomy version, source units, supersedes |
| attempt | question, params, predicted p, grading run (short answer), misconception |
| learner update | `learner_events`: before/after state, kind, attempt/answer/migration id, evidence weight, `learner_params` version |
| assessment | taxonomy version, selection params |
| eval result | git commit, gold file sha256 per split, model ids, prompt versions, threshold ids, learner params version, seeds |

## 4. Contracts

See `models.py`. Key points:

- `Citation` carries everything the viewer needs (`page`+`bbox` or `t_start`/`t_end`) plus `origin`, and `linked` unit ids for cross-modal chips.
- LLM output and API output are separate types. `DraftAnswer`/`DraftClaim` are generator output. `ClaimVerdicts` is the batched verifier output. `Answer`/`Claim` are what the API returns: only shown claims, with `citations` filled by code, never by the LLM.
- `UnitConcepts.concepts` may be empty, and the unit is then untagged.
- `EdgeVerdict` and `ClaimVerdict` carry an `idx`. Code requires exactly one verdict per index. A missing or duplicated index fails closed.
- `GeneratedQuestion` is generator output. `BlindAnswer` is verifier output, and the verifier never sees the key.
- `QuestionOut` goes to the student, has no answer key, and shows its `verification_level`.
- `VerificationLevel` mirrors the DB-computed `verifications.level`.

## 5. Ingestion

### 5.0 Durable jobs (`ingest/jobs.py`, `worker.py`)

All background work is a row in `jobs`. Nothing runs in `BackgroundTasks`, so nothing is lost when a process restarts.

- **Enqueue:** in the same transaction as the state change that requires it (transactional enqueue). `dedupe_key` has a partial unique index over `queued`/`running`, so a second `build_taxonomy:course:7` cannot be queued while one is active.
- **Claim:**
  ```sql
  UPDATE jobs SET status='running', attempts=attempts+1, lease_token=gen_random_uuid(),
         lease_owner=$worker, lease_expires_at=now()+$lease, started_at=coalesce(started_at, now())
  WHERE id = (SELECT id FROM jobs WHERE status='queued' AND run_after<=now()
              ORDER BY priority DESC, run_after FOR UPDATE SKIP LOCKED LIMIT 1)
  RETURNING *;
  ```
  Insert a `job_attempts` row in the same transaction.
- **Heartbeat:** every `JOB_HEARTBEAT_SECONDS` (at most half the lease), extend `lease_expires_at` `WHERE id=$id AND lease_token=$token`. If 0 rows are updated, the lease was lost and the handler aborts.
- **Fencing:** every fenced job write (heartbeat, progress, checkpoint, handler writes, next-job enqueue, and the final `succeeded` or `failed`) runs in a transaction that first locks the job row with `SELECT ... FOR UPDATE` and requires all of: matching `lease_token`, `status = 'running'`, and `lease_expires_at > clock_timestamp()`. If any fails, the write raises `LeaseLost` and the whole transaction rolls back. A worker that stalled, or whose lease expired before the reaper ran, can therefore never commit. The check uses `clock_timestamp()`, not `now()`: `now()` is fixed at transaction start, so it is stale when the fence runs late in a long handler transaction.
- **Recovery:** a reaper (in every worker, every 30 s) moves `running` jobs with `lease_expires_at < now()` back to `queued`. It closes their `job_attempts` row as `lease_expired`, or marks the job `dead` if attempts are exhausted.
- **Retry:** on an exception the job goes back to `queued` with `run_after = now() + min(max, base·2^(attempts−1)) · U(0.5, 1.0)` (jitter) and `last_error` set. When `attempts = max_attempts` it becomes `dead`.
- **Dead jobs:** a dead first-build stage job moves the course to `failed`. A dead job during `updating` moves the course back to `ready` and marks the taxonomy version `failed`. `POST /jobs/{id}/retry` re-queues a dead job with a fresh attempt budget.
- **Idempotency:** every handler can be re-run from the start or from its `checkpoint`. Ingest upserts units by `(source_id, ingest_key)`. Taxonomy writes into its own `building` version. Bank fill skips concept × type × difficulty cells that are already full. Crosslink upserts by `(unit_a, unit_b)`.

Pipeline (each arrow is the next job, enqueued in the transaction that completes the previous one):

```
POST source ─► ingest_source (per source) ─► [last source of the course ready] ─► crosslink ─► build_taxonomy
   ─► activate_taxonomy ─► fill_bank ─► course ready
```

"Last source ready" is decided under `SELECT ... FROM courses FOR UPDATE`, so two concurrent finishers cannot both enqueue, or both miss, the next step. The dedupe key is the backstop.

The upload screen reads `jobs.progress` (0..1) via `GET /courses/{id}`.

### 5.1 PDF and slides (`ingest/pdf.py`)
1. PPTX: convert to PDF and store `pdf_path`. From here on, a slide is a page.
2. Docling parse (one `parse` run per source). Each text/table block becomes one `source` unit with `page`, `bbox` (PDF points), `order_idx` and `ingest_key = p{page}:b{block}`.
3. Merge consecutive text blocks on the same page up to ~350 tokens. Never merge across pages, so citations stay exact. The merged bbox is the union.
4. Tables: Markdown text, `modality='table'`, origin `source`.
5. Embed all units in batches of 32. Checkpoint `{next_page}` after each page commit.

### 5.2 Figures (`ingest/figures.py`)
- Each Docling picture is cropped with PyMuPDF at 150 dpi. The VLM gets the prompt `describe_figure` ("describe this figure for a student: what it shows, labels, axes, values, relationships"). The result is one `derived` unit, `modality='figure'`, with the same page and bbox and `ingest_key = p{page}:f{n}`.
- Slide decks: also render every full slide and caption it (bbox = full page), because slide diagrams often are not detected as pictures. Skip slides whose render is mostly text (text area > 80% of the page).

### 5.3 Video (`ingest/video.py`)
1. faster-whisper with `word_timestamps=True` (one `asr` run).
2. PySceneDetect `ContentDetector` gives slide-change boundaries. If a segment is longer than 120 s, split it at the nearest sentence end.
3. One `source` transcript unit per segment: `t_start`, `t_end`, the text of the words inside, `ingest_key = s{n}`.
4. One keyframe per segment (the middle frame). The VLM describes it, giving one `derived` `figure` unit with the segment's `t_start`/`t_end`.
5. Progress = seconds processed / duration. Checkpoint `{next_segment}`.

### 5.4 Cross-modal links (`ingest/crosslink.py`)
For each video keyframe unit, compare its embedding with the slide/page `figure` and `text` units of the same course. If cosine ≥ `crosslink_cosine` (calibrated for the embedder), add `unit_links(keyframe, page_unit, score, embedding_model_id, threshold_id)`. Keep the top 1 per keyframe. This runs as its own job after the course's sources are ready.

## 6. Taxonomy (`taxonomy.py`)

### 6.1 Versions

Every build creates a new `taxonomy_versions` row (`version` = previous + 1, `parent_version_id` = active version). Status: `building → candidate → activated`, or `failed` / `rejected`. The version's `config` records model ids, prompt versions, threshold ids and the source ids it covers. A build never modifies another version's rows. Rebuilds are triggered by new sources, new prompt or model versions, or reviewer edits, and are allowed at any time, including after students exist.

### 6.2 Build (`build_taxonomy` job)

1. **Extract.** For each non-trivial unit (≥ 30 words, or a figure), `gen` returns `UnitConcepts` (0–5 `CandidateConcept`s with a role). Unchanged units reuse their previous run (§2.1 reuse). A unit with zero candidates gets `unit_tagging.status='untagged'` with a reason.
2. **Canonicalize.** Embed `name + ": " + definition`. Run agglomerative clustering (cosine, average linkage, distance threshold `cluster_distance` calibrated for the embedder). For each cluster, `gen` picks one canonical name and definition from the members. The member names become `aliases`.
3. **Size check (advisory).** If the concept count is outside `CONCEPT_COUNT_RANGE` (30–80) or the topic count is outside `TOPIC_COUNT_RANGE` (5–12), append a warning to `taxonomy_versions.warnings`. The warning is shown in the review screen and in `GET /courses/{id}`. The clustering is **not** re-run to hit a target, because forcing the count merges distinct concepts or splits synonyms against the evidence.
4. **Topics.** `gen` groups the concepts into topics, given names, definitions and first-appearance order. It sets `parent_id` and `syllabus_order` = minimum `order_idx` of the tagged units (ordered by source upload, then position).
5. **Prerequisites.**
   - *Candidates* (union, deduplicated by unordered pair, `candidate_sources` records every origin):
     - `structural`: A first appears before B, and either A's name or an alias occurs in a B `definition`/`derivation` unit, or A has role `definition` and B has role `derivation`/`example` in the same unit.
     - `semantic`: for each concept, its top 8 other concepts by embedding cosine within the version.
     - `llm`: `gen` with `propose_prereqs`, given one topic's concepts (names, definitions, order) plus the names of earlier topics' concepts. Proposed names must match a concept name or alias exactly. Unmatched proposals are dropped and logged.
   - *Evidence pack* per candidate: up to 4 units, namely A's `definition` unit and B's `definition`/`derivation` units that mention A. Candidates with no evidence units are rejected without an LLM call.
   - *Verification:* `verify` with `verify_prereqs` (a separate run, `fresh=True`), batched `EDGE_VERIFY_BATCH_SIZE` candidates per call, each judged only from its own pack. It returns one `EdgeVerdict` per index with a direction. Accept if the relation is not `none`, `confidence ≥ edge_confidence` (calibrated for the verify model), and at least one `evidence_unit_id` is in that candidate's pack. The cited units go to `concept_edge_evidence`. A verification row is written per batch. LLM-proposed candidates also reference the proposal run, so they get a level.
   - *Cycle prevention:* insert accepted edges in descending confidence. The DB trigger rejects an edge that closes a cycle. Code catches that error and stores the edge as `rejected_cycle`, with the cycle path in `reason`.
6. **Tag.** Map step 1's candidates to canonical concepts. A tag is `accepted` if `match_cosine ≥ tag_min_cosine`, otherwise `needs_review`. `unit_tagging.status` is `tagged` if at least one tag is accepted, `needs_review` if only review tags exist, and `untagged` if there are none. Weight = 1 / (number of accepted tags on the unit). Units are never force-tagged to a nearest concept.
7. Mark the version `candidate`, then enqueue `activate_taxonomy`.

Optional (slice 6): a review screen that renames, merges, splits or deletes concepts and resolves `needs_review` tags. Reviewer edits create a new version whose migration evidence records the reviewer.

### 6.3 Migration and activation (`activate_taxonomy` job)

For a version with a parent, compute `concept_migrations` from the parent to the candidate version:
- For every old/new concept pair, compute `tag_jaccard` (Jaccard of their accepted unit sets) and the embedding cosine.
- An old concept maps to the new concepts with `tag_jaccard ≥ 0.3`. With no such match, it maps to the new concept with the best embedding cosine, if that cosine ≥ 1 − `cluster_distance`.
- 1 old → 1 new: `same` if the name is unchanged, else `renamed`. k old → 1 new: `merged`. 1 old → k new: `split`, with weights proportional to the shared unit counts (they sum to 1). No match: `dropped`. A new concept with no source: `new`.

Activation runs in **one transaction**:
1. Learner state (one `learner_events(kind='migration')` per new row):
   - `same`/`renamed`: copy θ, var, h, n, last.
   - `merged`: θ = precision-weighted mean Σ(θᵢ/varᵢ)/Σ(1/varᵢ). var = min(var₀, 1/Σ(1/varᵢ) + variance of the θᵢ), so disagreement between the merged concepts adds uncertainty. h = min hᵢ, n = Σnᵢ, last = max.
   - `split` with weight ω: θ copied, var = min(var₀, var/ω), n = round(n·ω), h and last copied.
   - `dropped`: nothing is carried; the old rows remain for history. `new`: cold-start prior (§9).
2. Questions: for `same`/`renamed`/`merged` concepts, add `question_concepts` rows for the mapped new concepts. Questions that touch a `split` or `dropped` concept are not carried and get regenerated by `fill_bank`. Misconceptions are carried the same way (`migrated_from_id`).
3. Set `courses.active_taxonomy_version_id`, mark the version `activated`, and insert the course event.

Old versions, with their concepts, states and attempts, remain queryable. Assessments and retrievals record the version they used.

## 7. Retrieval (`retrieval.py`)

`search(query, course_id, scope, mode="full") -> list[ScoredUnit]`, where `mode ∈ {vector, hybrid, rerank, full}` exists for the ablations.

1. Filter to the course and scope (source ids, or concept ids through accepted `unit_concepts` of the active version). Only `origin IN ('source','derived')`, `retired_at IS NULL`, and units from `ready` sources are eligible.
2. FTS: `websearch_to_tsquery('simple', q)`, top 50 by `ts_rank_cd`. Vector: top 50 by cosine.
3. RRF: `score = Σ 1/(60 + rank)`. Keep the top 30 as the **direct** pool.
4. Graph expansion (`full` only), **before** reranking: take the concepts with accepted tags on the top 5 direct units, plus their accepted direct prerequisites and the other concepts in the same topic. Add up to 10 of their `definition`/`figure` units that are not already in the pool, with `via='graph'` and `graph_path` = the concept ids.
5. Rerank the whole pool (≤ 40) with the cross-encoder and keep the top 8 by rerank score. Graph units compete on the same score as direct units, so a graph unit only enters the context if it is relevant to the query.
6. Sufficiency: `sufficient = top_rerank ≥ sufficiency (calibrated for the reranker) AND verify answers yes to "Can this question be answered from these passages alone?"`.
7. Write `retrievals` plus every candidate to `retrieval_results`, with FTS rank, vector rank, RRF, rerank score, final rank, via and path.

The `rerank` and `full` modes differ only in step 4, which isolates the graph's effect in the ablation.

## 8. Grounding (`grounding.py`)

`answer(question, retrieval, history) -> Answer`

Outside knowledge is **off by default** (`ALLOW_OUTSIDE_KNOWLEDGE=false`). PS 2b allows declining, and declining is the safer default.

1. If not sufficient: return `Answer(refused=True, refusal_reason='insufficient_evidence')`. The UI shows "Not covered by your course material" plus the 2 nearest units as "nearest material".
2. `gen` writes a `DraftAnswer` from units labelled `[U{id}]`. The prompt receives the outside flag (recorded in run params). When the flag is off, the prompt says to write only claims supported by the passages.
3. Code drops citation ids that are not in the retrieved final set. A `source` claim with no valid citation is `unsupported` without a verifier call.
4. **Batched claim verification:** send up to `CLAIM_VERIFY_BATCH_SIZE` source claims per `verify` run (`fresh=True`, a separate run from the generator). Each claim is shown with only its own cited texts and its index. The result is `ClaimVerdicts`. Code validates exactly one verdict per index and `supporting_unit_ids ⊆ claim's citation_ids`. A missing or duplicated verdict, or an invalid output after one retry, makes that claim `unsupported` (fail closed). There is one `verifications` row per batch, and its `level` records self, cross-model or cross-family. If the level is below `VERIFY_MIN_LEVEL`, the answer is refused.
5. Disposition per claim:
   - `supported` → `source`. Its citations are its supporting ids.
   - Anything else, and any claim the generator proposed as `outside`: `outside` if outside knowledge is enabled, else `dropped`.
6. If no `source` claim is shown: refused (`no_supported_claims`).
7. Persist the answer, all claims (including dropped ones) with verdicts and dispositions, and the citations. Code builds `Citation`s from the surviving ids, with `unit_links` as `linked`.

**Outside-knowledge isolation (all modes):**
- Outside claims have no citations and are shown in a separate "Outside your course material" box in a different colour.
- They never produce learner events. Passive exposure (§9) uses only units cited by shown `source` claims.
- They are never assessment material. Questions, rubrics, answer keys and feedback are built only from `question_sources`, which the FK restricts to source/derived units. Grading never sees chat answers.

## 9. Learner model (`learner.py`)

Deterministic. No LLM calls. Constants are the `learner_params` row for `LEARNER_PARAMS_VERSION`. Every change to `student_concepts` is written together with a `learner_events` row (before, after, kind, evidence weight, params version) in the same transaction.

Per (student, concept): `θ`, `var` (uncertainty), `n`, `h` (half-life, days), `last`, `exposure`.

Params v1: `var₀=1.0`, `var_min=0.05`, `q=0.02/day`, `Δθ_max=0.6`, `λ=1.0`, `h₀=2`, `H_MIN=1`, `H_MAX=60`, `a_up=0.6`, `a_down=0.3`, `R_first=0.5`, evidence strength `s`: mcq/numeric 1.0, short answer (LLM-marked) 0.8, and ×1.0 in every assessment kind. Items: `var_b0=1.0`, `var_b_min=0.05`. Tune these only on dev simulation seeds (§12.2), then freeze them under a new version.

- **Forgetting:** `R = 2^(−Δdays/h)`, `θ_eff = θ − λ·(1 − R)`. With no practice yet, `R = 1`.
- **Uncertainty growth over time:** before an update, `var ← min(var₀, var + q·Δdays)`.
- **Prediction for question q** with concept weights `w_c` (normalized to sum 1): `p = σ(Σ w_c·θ_eff_c − b_q)`.
- **Update** with score `y ∈ [0,1]` (MCQ/numeric 0 or 1, short answer = the fraction of key points hit) and strength `s`, as an approximate Bayesian (EKF) step on the logistic model:
  - `g = p(1−p)`, `H_c = g·w_c`, `H_b = g`
  - `S = Σ_c H_c²·var_c + H_b²·var_b + g/s`
  - `K_c = var_c·H_c / S`; `θ_c += clamp(K_c·(y − p), ±Δθ_max)`; `var_c ← max(var_min, var_c·(1 − K_c·H_c))`; `n_c += 1`
  - `K_b = var_b·H_b / S`; `b_q −= K_b·(y − p)`; `var_b ← max(var_b_min, var_b·(1 − K_b·H_b))`; `b_n += 1`
  - The evidence weight of the event for concept c is `e_c = s·w_c`.

  The blame for a multi-concept question is split by tag weight **and** current uncertainty. A well-known concept moves little, and an uncertain one moves more. Weaker evidence (lower `s`) moves every concept less. Since `K_c ≥ 0`, the direction of the change always follows the sign of `(y − p)`.
- **Half-life, bounded gradual update** (R at the time of the observation, or `R_first` if the concept was never practiced):
  - `y ≥ 0.5`: `h ← min(H_MAX, h·(1 + a_up·e_c·(2y−1)·(1−R)))`
  - `y < 0.5`: `h ← max(H_MIN, h·(1 − a_down·e_c·(1−2y)·R))`
  - The per-step ratio is bounded to [0.7, 1.6], compared with ×0.5 / ×2 before. A success right after practice (R ≈ 1) barely grows h, because massed practice is not spaced practice. A failure when R was high (the student should have remembered) shrinks h the most. Set `last = now`.
- **Mastery (display):** `m = σ(θ_eff)`. **Confidence:** `1 − var/var₀`.
- **Cold-start prior** (row created on first need, event kind `prior`): if any accepted prerequisite has `n > 0`, `θ₀` = the confidence-weighted mean of the prerequisites' θ_eff − 0.5, with `var = var₀`. Else, if a self-rating exists (event `self_rating`), `θ₀ = (rating − 3)·0.75`, `var = 0.8·var₀`. Else `θ₀ = 0`, `var = var₀`. In all cases `h = h₀`.
- **Passive signals** (event `passive`): `exposure += 1` for the concepts with accepted tags on units cited by shown source claims. θ, var and h never change from passive signals.
- **Misconception evidence:** a chosen MCQ distractor sets `attempts.misconception_id`. For short answers, `verify` (`pick_misconception`) picks from the concept's misconception list or `null`, and only a named match is recorded.
- **Schedule:** for each concept in scope, the due date is when `R` drops to 0.7: `last + h·log2(1/0.7)`. Order by due date, then by lowest `m`. With an `exam_date`, spread the due items evenly over the remaining days, at most `daily_minutes/4` concepts per day.
- **Replay:** `student_concepts` can be rebuilt by replaying `learner_events` in id order. The test checks that replay equals the stored projection.

`learner.py` must include a `__main__` self-check: 20 correct answers on an easy item raise `m`, 20 wrong answers lower it, `b` moves in the right direction, `var` decreases monotonically with observations, and h stays within [H_MIN, H_MAX] with per-step ratio bounds.

## 10. Assessment

### 10.1 Bank (`assessment/bank.py`, `fill_bank` job)
`fill(course_id, taxonomy_version_id)`: for each concept, for each type in {mcq, short, numeric if the concept has numeric content}, for each difficulty, generate until 2 servable questions exist. Carried questions (§6.3) count. A concept has numeric content if `gen` flags it once per concept during taxonomy, or if its tagged units contain equations.

Per question:
1. `gen` → `GeneratedQuestion` from the concept's top units (accepted tags, definition and example roles, `source`/`derived` only). MCQ: 4 options, exactly 1 correct, and each distractor names a misconception. Misconceptions are upserted into `misconceptions`.
2. Structural checks by code: option count, exactly one correct option, every source unit belongs to the course and is not generated (also enforced by FK), valid rubric unit ids ⊆ source units, and the numeric solver passes §10.2 on 3 random parameter draws.
3. Blind verification by `verify` (`fresh=True`, a separate run): it gets the stem (and options) plus the cited unit texts, but not the key, and returns `BlindAnswer`. It passes if the question is answerable and the answer matches the key (MCQ: same option; numeric: within tolerance of the solver; short: `verify` marks its own answer against the rubric, ≥ 0.75). This writes a `verifications` row whose DB-computed `level` records self, cross-model or cross-family.
4. Dedup: reject if the signature `sha1(sorted concept names, sorted source unit ids, normalized answer)` exists in the course, or if the stem cosine to an existing stem for the same concept is ≥ `dedup_stem_cosine`.
5. Status `verified` if it passed and `level ≥ VERIFY_MIN_LEVEL`, else `rejected`. Failures retry up to 3 times, then are logged and skipped.

Only `verified` questions with `level ≥ VERIFY_MIN_LEVEL` are served. The level is shown on the question and in the report.

When a quiz finds no eligible question, `bank.generate_one(concept, type, difficulty)` runs synchronously with the same steps.

### 10.2 Numeric sandbox (`assessment/numeric.py`), a trust boundary
Solver code is LLM output and must be treated as hostile.
- AST allowlist: a single `def solve(**p)`. Only the `math` import. No attribute names starting with `_`. No `exec`, `eval`, `open`, `__import__`, `getattr`, `globals`, and no `while`.
- Run in `python -I -S` in a subprocess with `RLIMIT_CPU=2s`, `RLIMIT_AS=256MB`, no inherited env, and a 3 s wall timeout. Parameters go in and the result comes out as JSON over stdin/stdout.
- Variant values: draw each parameter from `(lo, hi, step)`, render the stem with `str.format`, and store `params` on the attempt.

### 10.3 Grading (`assessment/grading.py`)
- MCQ: index compare. Numeric: `|x − solve(params)| ≤ tol·|solve(params)|`.
- Short: `verify` returns `KeyPointMarks` (recorded as `grading_run_id`), and code computes `score = hits/total`.
- Feedback: the question's `explanation` plus citations of its `question_sources`. For a wrong MCQ, add the misconception text of the chosen distractor.
- Then call `learner.update` with `s` from §9, and return `Graded` with `mastery_after` (mastery and confidence).

### 10.4 Selection (`assessment/selection.py`)
`next_questions(student, scope, n, kind)` over the active taxonomy version:
1. For each concept in scope, compute `priority = 0.6·(1 − m) + 0.4·(1 − R)`.
2. Prerequisite-first: if `m_c < 0.5` and an accepted direct prerequisite `p` has `m_p < 0.5`, replace `c` with `p`, even if `p` is outside scope. Mark it "prerequisite check" in the UI.
3. Take the top concepts by priority, with no concept more than `ceil(n/3)` times.
4. For each, choose the unseen question (no attempt by this student with the same signature, and stem cosine < `dedup_stem_cosine` to the student's past stems) whose `p` is closest to 0.675, preferring `0.6 ≤ p ≤ 0.75`. Store `predicted_p` on the attempt. Numeric questions get fresh parameters, so they never repeat.
5. `kind="exam"`: fixed topic coverage in proportion to concept count, mixed types, no prerequisite substitution.

The assessment stores its taxonomy version and `selection_params`.

**Diagnostic** (`kind="diagnostic"`, new student): start from the root concepts (no accepted prerequisites) in syllabus order and ask one medium question each. If an answer is correct, move to that concept's dependents and skip their easy prerequisites. If it is wrong, stop descending that branch. Stop at 10 questions.

### 10.5 Tutor turn (`tutor.py`)
1. Save the user message. Retrieve, then produce a grounded `Answer` (§7, §8).
2. Passive update (§9) on the concepts of the cited units.
3. If not refused, attach one micro-check: a new `assessments(kind='microcheck')` with one question on the main answered concept, chosen by §10.4 with `n=1`. When answered via `POST /attempts`, it is a normal observation.
4. If `students.language='hi'`, translate the shown claim texts to Hindi with `gen` after grounding (`translation_run_id`). Citations stay the same, and the UI marks the text as translated.

### 10.6 Report (`assessment/report.py`)
- `weak_topics`: concepts in the assessment scope with `m < 0.5`, sorted by `m`, with confidence.
- `misconceptions`: grouped `attempts.misconception_id` for this assessment, plus any repeated in earlier attempts, with evidence attempt ids.
- `next_concepts`: the top 3 by the §10.4 priority, each with a one-line reason built by code (for example "prerequisite of X, mastery 0.31").

## 11. API and UI

### 11.1 Routes (`main.py`)

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/courses` | | `[{id, name, state}]`, newest first (course picker) |
| POST | `/courses` | `{name}` | `CourseOut` |
| GET | `/courses/{id}` | | `CourseOut` (state, sources, job progress, taxonomy warnings) |
| POST | `/courses/{id}/sources` | multipart file | source (queued) + job |
| POST | `/courses/{id}/rebuild-taxonomy` | | job (`ready → updating`) |
| POST | `/courses/{id}/archive` | | `CourseOut` |
| GET | `/courses/{id}/taxonomy` | `version?` | concepts, tags needing review, migrations from parent |
| POST | `/jobs/{id}/retry` | | job (only `dead` jobs) |
| GET | `/sources/{id}/file` | | original PDF (or converted PDF) or video, with range support |
| GET | `/courses/{id}/graph` | `student_id?` | nodes (topic/concept, mastery), accepted prerequisite edges |
| POST | `/students` | `{name, goals, exam_date?, language}` | student |
| POST | `/students/{id}/intake` | `{course_id, self_ratings: {topic_id: 1..5}}` | ok |
| POST | `/chat` | `{student_id, course_id, scope, message}` | `Answer` |
| POST | `/assessments` | `{student_id, course_id, kind, scope, n}` | `{id, questions: QuestionOut[]}` |
| POST | `/attempts/{id}` | `{response}` | `Graded` |
| GET | `/assessments/{id}/report` | | `Report` |
| GET | `/students/{id}/dashboard` | `course_id` | mastery and confidence per concept, schedule, recent reports |
| GET | `/units/{id}` | | `Citation` |

Errors return `{detail}` with a 4xx status. A course state that does not allow the action returns 409 (§3.2). Uploads accept only `.pdf`, `.pptx`, `.mp4`, `.webm` and `.mkv`, and the file is checked by magic bytes, not only the extension. Size cap: 2 GB for video, 200 MB otherwise. A duplicate upload (same sha256 in the course) returns the existing source.

### 11.2 Frontend (`frontend/`)
Scaffold: `npm create vite@latest frontend -- --template react-ts`. Libraries: `react-router`, `pdfjs-dist`, `cytoscape` (course map). No UI kit is required.

Screens, built in this order:
1. **Upload**: file drop, course state badge, per-source progress bars from job progress (poll `GET /courses/{id}` every 2 s), a retry button on dead jobs, and taxonomy warnings.
2. **Tutor chat** plus **citation panel**. Chips open a right-hand panel: PDF.js at `page` with a bbox overlay (PDF points scaled to the viewport), or `<video>` with `currentTime = t_start`. Derived-unit chips are labelled "AI description". Linked chips switch the panel to the other modality. The refusal state must be visible, and so must the outside-knowledge box when enabled. The micro-check renders inline.
3. **Quiz**: scope picker (topics/concepts/sources), type mix, question runner, per-answer feedback with chips, and the verification level per question.
4. **Report**: weak topics, misconceptions, next concepts, and a "practice these" button.
5. **Dashboard**: mastery bars with confidence, the course map (nodes coloured by mastery, prerequisite arrows), and the schedule.

## 12. Evaluation (`eval/`)

### 12.1 Splits

```
eval/gold/
  MANIFEST.json            sha256 per file, written when the split is frozen
  dev/rag.jsonl            iterate freely (≥ 40 questions)
  calibration/rag.jsonl    threshold calibration only (≥ 50)
  calibration/synonyms.jsonl, prereqs.jsonl, crosslinks.jsonl
  heldout/rag.jsonl        final numbers only (≥ 60)
  heldout/prereqs.jsonl, synonyms.jsonl, claims.jsonl
```

- Each `rag.jsonl` is stratified by type with ~20% `off_material`. Heldout has ≥ 8 per type.
- Heldout is written before any tuning and frozen in `MANIFEST.json`. `calibrate.py` and `rag_eval.py --tune` refuse any file under `heldout/`. Tools check the manifest hashes and refuse modified frozen files.
- Dev is used for prompt and pipeline iteration. Calibration is used only by `calibrate.py`. Heldout is used only for the reported numbers.
- If a change is made after seeing heldout numbers, the report says so. The heldout split is not quietly re-used for tuning.
- Every result JSON records the git commit, the manifest hashes, model ids, prompt versions, threshold ids (flagging provisional ones), the learner params version and the seeds.

`rag.jsonl` line:

```json
{"id": "q017", "question": "...", "type": "direct|multi_source|diagram|prerequisite|numerical|ambiguous|off_material",
 "gold": [{"source": "lec03.pdf", "page": 12, "bbox": [72, 140, 520, 300]}, {"source": "lec03.mp4", "t": 754.0}],
 "reference_answer": "..."}
```

`bbox` is optional. `gold` lists every location needed for a complete answer. `claims.jsonl` (heldout): human labels `{claim, cited_unit_ids, label: supported|partial|unsupported|contradicted}` for claims sampled from system answers on heldout questions, labelled without seeing the system verdict.

### 12.2 RAG metrics (`rag_eval.py`)

Per ablation `mode ∈ {vector, hybrid, rerank, full}`, on heldout:

- **Location match** `match(c, g)`: same source, and
  - pdf/slide: same page (page level). If gold has a bbox, IoU(cited bbox, gold bbox) ≥ 0.3 also counts at region level.
  - video: the cited `[t_start, t_end]` overlaps `[t_gold − 15, t_gold + 15]`.
- **Citation precision** = cited locations matching some gold location / cited locations.
- **Citation recall** = gold locations matched by some citation / gold locations.
- **Location accuracy** is reported at three levels: source, page/time window, and region (where gold has a bbox).
- **Claim-support accuracy** (on `claims.jsonl`): agreement of the system's claim verdicts with human labels (accuracy, plus precision/recall of `supported`), and the **shipped-claim support rate**, which is the fraction of shown `source` claims that humans labelled `supported`.
- **Judge-scale support rate:** the judge model labels all shown claims. Report its agreement with the human labels (Cohen's κ) on the labelled subset, and name the judge model and family. Flag any case where the judge shares a family with `gen` or `verify`.
- **RAGAS:** faithfulness, answer relevancy, context precision and context recall, using the `judge` role.
- **Refusal:** precision, recall and F1 on off_material versus the rest.
- Micro averages (over citations and gold locations) and macro averages (over answers), per-type breakdowns, and 95% bootstrap CIs. Output goes to `results/rag_{timestamp}.json` plus a Markdown table.

**Taxonomy metrics** (heldout): synonym pair F1 of the clustering, prerequisite-edge precision and recall against `prereqs.jsonl`, the fraction of units untagged or needing review, and the size warnings.

### 12.3 Simulated students (`simulate.py`)
- Uses the real concept graph and question bank of a course. It calls `learner` and `selection` directly (no HTTP, no LLM).
- Each student has hidden true ability `a_c ~ N(μ, 1)`, where the mean follows prerequisites (a concept's mean is at most its prerequisites' mean + 0.5). It also has learning rate `η ~ U(0.05, 0.25)`, forgetting half-life `U(2, 10)` days, and 0–3 injected misconceptions (it picks the matching distractor with probability 0.7 when wrong).
- The response model is 3PL and differs from the system's on purpose: `P = g + (1−g)·σ(1.7·α·(a − b_true))`, with `g = 0.25` for MCQ and 0 otherwise, slip 0.1, and `α ~ U(0.7, 1.5)` per item. `b_true` = the question's initial `b` + N(0, 0.5).
- After each practiced item, `a_c += η·(1 − P)`. Between sessions, 1–3 simulated days pass and forgetting applies to `a`.
- Policies: `adaptive` (§10.4), `random` (uniform over the bank in scope), `syllabus` (syllabus order, fixed difficulty ramp).
- **Seeds:** dev seeds 0–999 are for tuning learner params and the policy. Reported numbers use heldout seeds 10000–10999, which are never used for tuning. Every policy gets the same seeds.
- 30+ students × 5 sessions × 15 questions.
- Metrics, as means with 95% bootstrap CIs: RMSE and AUC of predicted `p` against simulated outcomes, the calibration curve of `p`, RMSE of `m` against `σ(a)`, coverage of the confidence (the fraction of concepts where `|θ − a| ≤ 2√var`), true mastery gain `Δ mean σ(a)` per session, repetition rate (same signature, or stem cosine ≥ the dedup threshold, across a student's assessments), and misconception recall (injected misconceptions that appear in reports).
- The personalization-improves-with-data claim is shown as the `p` AUC per session index.
- Optional: LLM-persona students that answer real rendered questions end to end.

Report weak or negative results as they come out. Rigor and honesty are scored.

## 13. Tests

One small check per non-trivial module, runnable with `pytest backend/tests` (plus `schema_check.sql`):
- `schema_check.sql` (exists): transitions, stale/illegal course events, the serving-state CHECK, verification levels and composite family FKs, append-only tables, content origin location/provenance CHECKs, generated units rejected as evidence, the prerequisite cycle trigger, job dedupe and lease CHECK, course delete cascade.
- `migrations`: applied in order; a modified applied file fails startup; the snapshot matches a fresh `pg_dump`.
- `jobs`: claim is exclusive under two concurrent workers; an expired lease is reclaimed; a stale lease token cannot commit; backoff grows; a job becomes `dead` after max attempts; a transactional enqueue rolls back with its transaction.
- `learner`: update direction, uncertainty shrinks with evidence, multi-concept blame follows `w·var`, forgetting decay, half-life ratio bounds, prior from prerequisites, and replay of events equals the projection.
- `taxonomy`: cycle rejection is recorded as `rejected_cycle`; migration mapping (same, renamed, merged, split with weights summing to 1, dropped, new); merged/split learner-state math; empty extraction gives `untagged`.
- `numeric`: an allowlisted solver runs; a forbidden AST node, an infinite loop and memory abuse are all rejected.
- `selection`: prerequisite-first substitution; no repeated signature; questions below `VERIFY_MIN_LEVEL` are never served.
- `grounding`: a citation outside the retrieved set is stripped; a missing or duplicated batch verdict gives unsupported; with the outside flag off, unsupported claims are dropped; outside claims create no learner events.
- `retrieval`: graph units enter the pool before rerank and carry `via='graph'` and a path; generated and retired units are never returned.
- `config`: missing prompt version, same-model verify at level ≥ 2 and same-family verify at level 3 all fail.
- `rag_eval`: the citation matcher (page, IoU, ±15 s window), precision/recall arithmetic, and refusal to tune on heldout.

LLM-dependent paths are checked by the slice demos below, not by unit tests.

## 14. Build slices and definition of done

Each slice ends in a working demo. Do not start slice N+1 until slice N passes its check.

| Slice | Build | Done when |
|---|---|---|
| 1 | compose, config, db + migration runner, model/prompt registry, llm with run recording, jobs + worker, ingest/pdf, retrieval (no expansion), grounding with batched verification, tutor (no micro-check), routes for courses/sources/jobs/chat/units, frontend Upload + Chat + citation panel. Build the gold splits: dev ≥ 40, and freeze heldout. | Upload a textbook PDF and watch the progress bar. Kill the worker mid-ingest, restart it, and the job resumes without duplicate units. A covered question returns chips, and clicking one opens the right page with the bbox highlighted. An off-material question is refused. `schema_check.sql` passes. |
| 2 | taxonomy versions (build, prerequisites, tagging, migration, activation), calibrate.py for cluster/tag/edge thresholds, retrieval expansion, `/graph`, course map | No duplicate synonyms on a manual scan, the DAG holds, untagged and needs-review units are counted, and size warnings (if any) are shown. Rebuilding after adding a source creates version 2 with a migration table, and a student's state carries over. |
| 3 | bank, numeric, grading, selection, report, learner with events, micro-checks, students/intake/diagnostic, Quiz + Report screens | A new student runs the diagnostic and then a quiz. Picking a distractor on purpose lowers that concept's mastery and shows the misconception in the report. A second quiz repeats no question. Every served question has a verification level ≥ `VERIFY_MIN_LEVEL`. Replaying the learner events reproduces the state. |
| 4 | figures, pptx, video, crosslink, crosslink calibration | A diagram-only question retrieves a figure unit, labelled as an AI description. A slide citation opens the right slide. A video citation seeks within ±15 s. A linked chip switches the modality. |
| 5 | calibrate (sufficiency, dedup), rag_eval, simulate, gold splits complete | The heldout results JSON and tables are produced with manifest hashes and no provisional thresholds. Adaptive is compared with both baselines with CIs, whatever the outcome. |
| 6 | dashboard, schedule, flashcards (from bank), Hindi, taxonomy review screen, docs, demo video | The end-to-end check in `plan.md` "Verification" passes on one PDF, one PPTX and one lecture video. |

Slices 1–3 together give a complete system that scores in every rubric category.

## 15. Defaults decided here (change them if needed)

- Hindi: output translation only; retrieval stays in English. bge-m3 already handles Hindi queries.
- Auth: none. A student is picked from a list. It is a demo, but do not deploy it publicly without adding auth.
- Outside knowledge: off. Turning it on changes only what is displayed, never assessment or learner state.
- Verification minimum: cross-model (level 2). Cross-family (level 3) is the configured default pairing and is recorded when met.
- Audio tutoring (6e): not planned.
