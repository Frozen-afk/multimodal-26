# Implementation Specification — Track D Study Companion

Architecture source: [`plan.md`](plan.md) (approved). Problem statement: `Track D.pdf`.
This file documents the implemented prototype: layout, data model, algorithms, API, screens and evaluation contracts.
The current release adds learner-aware brief/deep tutoring and capability readiness; target-machine validation is
tracked separately in `docs/track-d-release.md` and `NEEDED.md`.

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
│   │   ├── grounding.py    claim check (§8), tutor lessons (§8.2)
│   │   ├── mathcheck.py    KaTeX validation of typed math blocks (§8.2)
│   │   ├── learner.py      learner model (§9)
│   │   ├── assessment/     bank, numeric, grading, selection, report (§10)
│   │   ├── tutor.py        chat turn (§10.5)
│   │   ├── visuals.py      interactive visuals: typed spec, validation, verification (§8.3)
│   │   ├── imagegen.py     static image fallback for a visual (§8.3)
│   │   ├── voice.py        voice input for chat (§10.7)
│   │   └── evaluation.py   live evaluation sessions and report generation (§12.4)
│   └── tests/              one check per non-trivial module (§13)
├── frontend/               Vite + React + TS (§11.2), scaffolded in slice 1
└── eval/
    ├── gold/               dev/, calibration/, heldout/ (§12.1)
    ├── calibrate.py        threshold calibration per model (§2.3)
    ├── rag_eval.py
    ├── simulate.py
    ├── report.py           report-ready exports and the finality gate of the dataset evaluation
    ├── live_report.py      the same exports for a live evaluation session (§12.4)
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

Templates live in `backend/app/prompts/{name}.v{N}.txt`. `PROMPT_VERSIONS` pins one version per prompt name. `config.PROMPT_NAMES` lists every name, and startup fails if one is missing. At startup, each pinned template is hashed and upserted into `prompts`. If `(name, version)` already exists with a different hash, startup fails, because the template was edited without a version bump. Without `PROMPT_VERSIONS` the pins are `config.DEFAULT_PROMPT_VERSIONS`: version 1 of every prompt except `tutor_answer`, which is at 4. Interactive visuals (§8.3) added `interactive_visual` and `verify_visual`; a `PROMPT_VERSIONS` value in `.env` must list them.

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
| `ingesting` | at least one source ingest job is pending/running | if a complete source is indexed | no |
| `building_taxonomy` | first taxonomy version being built | if a complete source is indexed | no |
| `filling_bank` | legacy (before on-demand questions): no longer entered | yes | no |
| `ready` | serving | yes | yes |
| `updating` | new version being built; the active version keeps serving | yes | yes |
| `failed` | a first-build stage exhausted its retries | if a complete source is indexed | no |
| `archived` | read-only, terminal | no | no |

`CourseOut.chat_ready`, `practice_ready` and `map_ready` are serving capabilities separate from lifecycle/progress.
Chat uses only ready, non-retired sources with active embedded units. Without an active taxonomy, concept scopes and
learner updates are unavailable. A failed taxonomy/bank stage does not invalidate successfully indexed source evidence.

Allowed transitions (seeded in `course_state_transitions`):

```
created ─► ingesting ─► building_taxonomy ─► ready ◄─► updating      (filling_bank: legacy, no longer entered; migration 0017 moved such courses to ready)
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
| retrieval | query, scope, mode, embedder/reranker ids, taxonomy version, threshold id, sufficiency or classification run, every candidate with its ranks and scores, via/graph path; enriched runs also `category` and `evidence` (§7.1) |
| answer | retrieval, generator run, verification (level), outside flag, final `category` (§8.1), all claims with verdicts, dispositions and lesson parts, the enrichment verdict and enrichment verification (run, level) of every general-knowledge claim, citations, translation run; for a tutor lesson (§8.2) the shown structure (`answers.lesson`: parts, typed math blocks with their KaTeX status and equation-repair run, diagram walkthroughs), the lesson-repair run (`answers.repair_run_id`), each reworded claim (`answer_claims.shown_text` next to the generated `text`) and the verifications of the reworded texts |
| interactive visual (§8.3) | `answer_visuals`: answer, status and reason, the validated spec (claims it rests on, split by provenance; the trusted figure), generator run, verification (verifier run, verdict, level) |
| question | generator run, verification (level), taxonomy version, source units, supersedes |
| attempt | question, params, predicted p, grading run (short answer), misconception |
| learner update | `learner_events`: before/after state, kind, attempt/answer/migration id, evidence weight, `learner_params` version |
| assessment | taxonomy version, selection params |
| eval result | git commit, gold file sha256 per split, model ids, prompt versions, threshold ids, learner params version, seeds |

## 4. Contracts

See `models.py`. Key points:

- `Citation` carries everything the viewer needs (`page`+`bbox` or `t_start`/`t_end`) plus `origin`, and `linked` unit ids for cross-modal chips.
- LLM output and API output are separate types. `DraftAnswer`/`DraftClaim` are generator output. `ClaimVerdicts` is the batched verifier output. `Answer`/`Claim` are what the API returns: only shown claims, with `citations` filled by code, never by the LLM.
- `QueryClass` (`coverage: full|brief|none`, `related`) is the verifier output of the enriched tutor (§7.1), `FactVerdicts` (`verdicts[{idx, verdict: supported|unsupported|contradicted}]`) that of the enriched-claim check (§8.1). `Claim.verification_level` is the level of the check that let the claim through (0 = an unchecked `outside` claim of a strict answer). `Answer.category` is one of `course_supported | course_mentioned | course_related | off_topic`, or `null` for a strict answer. `Claim.text` is Markdown (never HTML) and `Claim.section` is the lesson part it belongs to (`""` for a strict answer). `Answer.diagrams` are `Citation`s of course figures, built by code.
- Tutor lesson contracts (§8.2). Generator output: `DraftLesson`, one list per `SectionType` (`direct_answer`, `prerequisite_bridge`, `intuition`, `core_explanation`, `working_steps`, `examples`, `equations`, `diagram_walkthroughs`, `comparisons`, `limitations`, `common_confusions`, `exam_summary`, `next_topics`), every list empty by default; prose parts hold `DraftPoint{text, kind, citation_ids}`, `equations` holds `DraftMath{latex, explanation, symbols[{symbol, meaning}], mode: inline|display, kind, citation_ids}`, `diagram_walkthroughs` holds `DraftDiagram{figure_unit_id, components[{label, role}], flow[], takeaway}`. Repair output: `RepairedLesson{parts[{idx, text}]}`, `RepairedMath{latex}`. API output: `Answer.lesson = Lesson{sections[LessonSection{type, blocks[LessonBlock{kind, claims[]}], equations[MathBlock], diagrams[DiagramWalkthrough], repaired}], repair_run_id}`. A lesson holds no prose: every block, `MathBlock.claim` and `DiagramWalkthrough.claim` is an index into `Answer.claims`. `MathBlock{claim, latex | null, mode, explanation, symbols, status: valid|repaired|fallback|unchecked, repair_run_id}`; `DiagramWalkthrough{claim, figure: Citation, components, flow, takeaway}`. `Answer.lesson` is `null` for strict and refused answers.
- Interactive visual contracts (§8.3). Generator output: `DraftVisual{decision: interactive|static_image|none, type: VisualType, title, objective, alt, fallback_text, claim_ids, figure_unit_id, nodes[VNode{id, label, detail, claim_ids}], edges[VEdge{source, target, label}], items[VItem{title, text, marker, highlight, claim_ids}], table: VTable{columns, rows}, controls[VControl{id, type: slider|toggle, label, min, max, step, default}], series[VExpr{label, expr, unit}], outputs[VExpr], axis: VAxis{min, max, x_label, y_label}, formulas[VFormula{latex, explanation}], step_ms}`; every model in it forbids extra properties. Verifier output: `VisualVerdict{verdict, reason}`. API output: `VisualOut{answer_id, status: ready|none|static_fallback|failed, reason, spec, generator_run_id, verification_id, verification_level}` with `VisualSpec` = the validated parts plus `version`, `source_claims`, `enrichment_claims`, `figure: Citation`, `VisualExpr.ast`, `VisualAxis.y_min/y_max`, `truth: VisualTruth{inputs, outputs, rows}` and `VisualFormula.status`. `Answer.interactive_visuals` says whether the client may ask for one.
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
   ─► activate_taxonomy ─► course ready   (then the low-priority fill_bank warm-up; quiz questions per request)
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
2. Questions: for `same`/`renamed`/`merged` concepts, add `question_concepts` rows for the mapped new concepts. Questions that touch a `split` or `dropped` concept are not carried; quizzes write new ones on demand. Misconceptions are carried the same way (`migrated_from_id`).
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

### 7.1 Enriched retrieval (`search(..., enrich=True)`, normal tutoring)

Steps 1–3 and the rerank are unchanged. `enrich=False` (the default: evaluation, calibration, every direct caller) is exactly the pipeline above. With `enrich=True`:

1. **Named concepts.** Every concept of the active version whose name or an alias occurs in the query as whole words is *named*. Matching is on a normalised form (`retrieval.norm`: NFKC, case-folded, every run of punctuation or space one space), so `Gradient-Descent`, `gradient  descent` and `GRADIENT DESCENT` are one term. Nothing is matched against a fixed word list: the names come from the course's own taxonomy.
2. **Aggregation.** Named concepts seed the graph expansion (step 4) next to the tagged seeds. Their accepted units of **every** role and modality (text, table, figure description, transcript, so equations, truth tables, circuits and diagrams that were extracted as such units) qualify and are taken first, still at most `GRAPH_UNITS`, with `via='graph'` and `graph_path=[concept]`. A question that uses an alias therefore reaches units that use the canonical name, on any page, slide or video segment.
3. **Exact-term evidence.** A candidate is *strong* when one of four exact matches holds, all of them found in the course's own data and none in a list of subjects, concepts or topics in code:
   - **concept**: its normalised text states a name or alias of a named concept as whole words;
   - **phrase**: FTS finds in it (`tsv @@ phraseto_tsquery('simple', p)`, case- and punctuation-insensitive) a quoted part of the query, or a run of 2–5 query words that starts and ends with a content word. Content words are those PostgreSQL's own `english` stop-word dictionary keeps;
   - **heading**: one of its lines is short (≤ 10 words), does not end a sentence, occurs in the query as whole words and stands on at most 3 units (a heading the course repeats, such as "Overview", is generic and protects nothing);
   - **title**: its source's file name without the extension occurs in the query as whole words.
   Phrase and heading matches are looked up over the whole course and up to `EXACT_UNITS` (10) of them that the direct search missed join the pool (`via='direct'`). Every lookup uses the same eligibility filter as step 1 of §7 (this course, `ready` and non-retired source, non-retired unit, origin source/derived, the request's scope), so a retired, unready, out-of-scope or other-course unit is never protected. Up to `STRONG_KEEP` (4) strong units stay in the final 8 whatever their rerank score; the rest of the final set is filled by rerank score.
4. **Classification** replaces the yes/no sufficiency check. One `verify` run (`classify_query`, `fresh=True`) sees the course's topic and concept names (at most 150), the question and the final passages, and returns `QueryClass`:
   - `coverage`: `full` (the passages answer the question), `brief` (they name or partly explain its subject), `none`;
   - `related`: the question belongs to the course's subject area.
   Code then applies two rules. The reranker gate still holds: without strong evidence and with `top_rerank < sufficiency`, coverage is `none` whatever the verifier said. And strong evidence is never "no coverage": `none` with strong units becomes `brief`.
5. **Category:** `full → course_supported`, `brief → course_mentioned`, `none` and related `→ course_related`, `none` and not related `→ off_topic`. `sufficient = coverage ≠ none`. One or two relevant units are enough for `course_mentioned`; a small number of units is never a reason to refuse.
6. `retrievals.category` and `retrievals.evidence` (`coverage` and `related` as the verifier gave them, named concept ids, strong unit ids, the exact terms that made them strong (`exact_terms`), and the number of distinct sources, locations and modalities in the final set) are stored; the classification run is `sufficiency_run_id`.
7. **Fail-safe.** If the classification call fails in any way (timeout or transport error, invalid JSON after the one retry, a class outside the schema), the retrieval is finished as a **strict** one: `category = NULL`, no protected units, the yes/no sufficiency check of §7 step 6, `evidence = {classification: 'failed', error}`. The answer then follows §8, so nothing is enriched and an uncovered question is refused. A failed classification never becomes `course_related` or any other category.

Limits: phrases have no document-frequency cut, so a phrase the whole course repeats makes its top-ranked units strong; a single word that is neither a concept name, a heading nor a title depends on FTS, the vector search and the reranker like any other word; headings are found as short lines of unit text on every question (not stored at ingest).

## 8. Grounding (`grounding.py`)

`answer(question, retrieval, history) -> Answer`

This section is the **strict** path: it applies whenever the retrieval was made without `enrich` (evaluation, and chat with `TUTOR_ENRICHMENT=false`). In the strict path outside knowledge is **off by default** (`ALLOW_OUTSIDE_KNOWLEDGE=false`). PS 2b allows declining, and declining is the safer default. Normal tutoring uses §8.1.

1. If not sufficient: return `Answer(refused=True, refusal_reason='insufficient_evidence')`. The UI shows "Not covered by your course material" plus the 2 nearest units as "nearest material".
2. `gen` writes a `DraftAnswer` from units labelled `[U{id}]`. The prompt receives the outside flag (recorded in run params). When the flag is off, the prompt says to write only claims supported by the passages.
3. Code drops citation ids that are not in the retrieved final set. A `source` claim with no valid citation is `unsupported` without a verifier call.
4. **Batched claim verification:** send up to `CLAIM_VERIFY_BATCH_SIZE` source claims per `verify` run (`fresh=True`, a separate run from the generator). Each claim is shown with only its own cited texts and its index. The result is `ClaimVerdicts`. Code validates exactly one verdict per index and `supporting_unit_ids ⊆ claim's citation_ids`. A missing or duplicated verdict, or an invalid output after one retry, makes that claim `unsupported` (fail closed). There is one `verifications` row per batch, and its `level` records self, cross-model or cross-family. If the level is below `VERIFY_MIN_LEVEL`, the answer is refused.
5. Disposition per claim:
   - `supported` → `source`. Its citations are its supporting ids.
   - `contradicted` → `dropped`, always: what the course contradicts is never shown as knowledge.
   - Anything else, and any claim the generator proposed as `outside`: `outside` if outside knowledge is enabled, else `dropped`.
6. If no `source` claim is shown: refused (`no_supported_claims`).
7. Persist the answer, all claims (including dropped ones) with verdicts and dispositions, and the citations. Code builds `Citation`s from the surviving ids, with `unit_links` as `linked`.

### 8.1 Enriched tutor answers (`TUTOR_ENRICHMENT=true`, the default for `POST /chat`)

A retrieval made with `enrich=True` carries a category (§7.1), and `answer` follows this policy instead of steps 1–2 and 6:

| Category | Answer |
|---|---|
| `course_supported` | A complete teaching-style explanation built from the passages (`source` blocks). An `outside` block only where the passages lack a clarification |
| `course_mentioned` | The little the passages say is stated first as `source` blocks (the foundation); general model knowledge completes the explanation in `outside` blocks |
| `course_related` | No passage is shown to the generator. The whole answer is general knowledge (`outside` blocks, no citations) and is labelled as beyond the uploaded material |
| `off_topic` | Refused (`refusal_reason='insufficient_evidence'`, `category='off_topic'`), nothing generated, no "nearest material" |

- **Prompt** `tutor_answer` (v4): the answer is a typed lesson (`DraftLesson`, §8.2). Every point and equation has a `kind` and `citation_ids`; a "block" below is one such claim. The per-category instruction is added by code (`grounding.POLICY`) and names no subject. `tutor_answer.v1` / `.v2` (a flat list of Markdown blocks with free headings and `$...$` formulas) stay on disk and are no longer pinned.
- **Answer quality, mathematics, figures:** §8.2. Code removes an `outside` block that repeats a shown block word for word (normalised); a paraphrase is the prompt's job.
- **LaTeX through the whole path:** (typed math blocks: §8.2; the same pass also covers them) backslashes are made safe once, before JSON parsing (`llm._json_text`), and nothing rewrites the text afterwards. Inside `$...$` / `$$...$$` of a raw JSON string, a single backslash followed by exactly a LaTeX command name that starts with `b`, `f`, `n`, `r` or `t` (the letters JSON reads as escapes) is doubled, so `\nabla`, `\neq`, `\nu`, `\theta`, `\rho`, `\frac`, `\beta` keep their backslash, while `\n` before anything else stays a line break. Anywhere, a backslash that starts no JSON escape (`\alpha`, `\sum`) is doubled. Text outside math and already-correct JSON are unchanged; inline math follows the pandoc delimiter rule, so a price (`$5`) is not math and does not shift the pairing. The same protection applies to the whole string of a typed math field (`"latex"`, `"symbol"`), which is raw LaTeX with no `$` around it. The parsed string is stored (`answer_claims.text`, `answers.lesson`, `model_runs.output`), serialised by the API and handed to the renderer as is. The frontend rewrites nothing: KaTeX shows a formula it cannot parse as its source text (`.katex-error`), and a rendering failure shows the whole block as plain text.
- **Course-claim verification is unchanged** (steps 3–5): every `source` block is checked by the verifier against only its own cited passages, one verdict per index, fail closed. `supported` → `source`; `contradicted` → `dropped`; everything else is a general-knowledge candidate.
- **Enriched-claim verification:** every general-knowledge candidate (a block proposed as `outside`, or a `source` block the course check did not support) goes through a second, separate `verify` call (`verify_enrichment`, `fresh=True`, batches of `CLAIM_VERIFY_BATCH_SIZE`, never the run that checked the course claims). It sees the question, the passages and the candidates, and returns `FactVerdicts`: `supported` (factually correct, well-established, not contradicted by the passages), `unsupported` or `contradicted`. A block is shown as `outside` only with exactly one `supported` verdict from a run whose level is at least `VERIFY_MIN_LEVEL`. `contradicted`, `unsupported`, a missing or duplicated index, an unknown verdict, invalid JSON after the retry, a timeout: all drop the block (the course blocks of the answer are still shown). Stored per claim: `answer_claims.enrichment_verdict` and `enrichment_verification_id` → one `verifications` row per batch (`target_kind='enriched_claims'`, generator and verifier runs, `level`); a CHECK forbids showing a claim whose enrichment verdict is not `supported`. The API returns the level as `Claim.verification_level`.
- **Final category:** if no `source` block is shown but `outside` blocks are, the answer is `course_related` (`answers.category`), so an answer the course does not back is never presented as course material. If nothing can be shown it is refused (`no_supported_claims`). A verification level below `VERIFY_MIN_LEVEL` refuses, as in the strict path.
- **Course diagrams** (`Answer.diagrams`): figure units of the final retrieved set that have a stored image (crop, slide render or keyframe) and are cited by a shown claim, are strong evidence (§7.1), or share an accepted concept with a cited unit. Code builds them as `Citation`s from stored rows (file, page or time, bbox, `origin='derived'`); the model never names, draws or describes a figure on its own. Only answers with cited course claims have diagrams.
- `answers.outside_knowledge_enabled` is true for enriched answers; `answer_claims.section` stores the lesson part.

### 8.2 Tutor lessons (every enriched answer)

`POST /chat` accepts `response_mode: brief | deep` (default `brief`). Prompt v4 receives a bounded, read-only learner context: relevant mastery with observation counts, weak direct prerequisites, recorded misconceptions, goals and exam date. Brief mode requests a concise explanation, one useful example and at most one related-topic suggestion; deep mode uses the fuller lesson rules below. Source and enrichment verification are unchanged. Receiving an explanation remains exposure; it does not become a scored mastery observation. Before an active taxonomy exists, source-backed chat is permitted but concept-scoped learning updates are withheld.

**Saved conversations and source scope.** The tutor conversation is kept on the server, never in the browser. Each question is committed to `chat_messages` before it is answered (with its response mode and `scope.source_ids`; empty = all of the course), so it shows as pending after a reload; the reply row links to its question and holds the answer as it was sent. `GET /courses/{id}/chat` returns the turns since the last clear, each `pending`, `answered` or `failed` (an error was recorded, or nothing arrived within 30 minutes); answers from before whole answers were kept are rebuilt once from `answers`/`answer_claims`. `DELETE /courses/{id}/chat` clears it, also as tutor history. The chat composer lets the learner ask about all ready sources or any subset. The active course and voice-input language are account preferences (`PATCH /auth/me`).

The generator returns a `DraftLesson` (§4): thirteen optional parts in a fixed reading order. Query classification (§7.1), the category policy, course-claim verification, enriched-claim verification, the final category and the isolation rules of §8.1 are unchanged: the lesson only changes what the generator writes and how the verified claims are shown.

- **Adaptive parts (prompt rules, `tutor_answer.v4`):** every part is optional and an unused part is an empty list; a part is never filled to make the lesson look complete. A narrow question (a fact, a definition, a value, a yes/no) gets a short `direct_answer` and another part only if the answer cannot be understood without it. A broad question (explain, how, why, derive, compare) gets a lesson from first principles for a student new to the topic: every term defined before use, simple before full, no missing step. No target length, no required number of parts or points, no filler. The points of a part are full sentences that read as one connected explanation when placed one after another.
- **Claim-level inside, section-level outside:** code flattens the lesson in reading order into claims: each point, each equation and each walkthrough is one claim with an index. Verification (§8 steps 3–5, §8.1) runs on these claims exactly as before. The shown structure groups consecutive shown claims of one provenance inside a part into a `LessonBlock`; the frontend joins a block's claim texts into one paragraph (a numbered list for `working_steps`). `Answer.claims` stays the flat list of shown claims, so citations, verification levels, history and translation are per claim. A part with nothing shown is absent.
- **Provenance:** a `source` block is made of verified course claims and carries their citations; an `outside` block is made of claims that passed the enriched-claim check and is uncited. The two never share a block, and the frontend shows `outside` blocks in their own labelled box (§11.2).
- **Post-verification repair:** when a prose part lost a claim (any dropped claim in it) and still shows one, a single `gen` run (`repair_lesson`, recorded in `model_runs`, id in `answers.repair_run_id` and `Lesson.repair_run_id`) receives only the accepted claims of the damaged parts, as `[idx] text` under `Part: <type> (n removed)`. No rejected text, passage or question is sent. It returns one text per accepted claim (`RepairedLesson`). Code accepts the output only if it has exactly one text for each of those indexes; a changed text must be non-empty, contain no passage label, and keep the claim's numbers and its LaTeX tokens. Each changed text is then checked again as output of the repair run: a course claim by `verify_claims` against that claim's supporting units, a general-knowledge claim by `verify_enrichment` (fresh runs, `verifications.generator_run_id` = the repair run, level ≥ `VERIFY_MIN_LEVEL`). An accepted rewording is shown and stored in `answer_claims.shown_text`; `answer_claims.text` keeps the generated text; the part is marked `repaired`. A text that fails any rule, an invalid output or a failed call leaves the accepted claim as written. The repair never adds, merges or drops a claim.
- **Typed math blocks:** the prompt forbids formulas, LaTeX and dollar signs in point texts; each formula is a `DraftMath` with raw LaTeX (no delimiters; a stray `$...$`, `$$...$$`, `\(...\)` or `\[...\]` pair is stripped), a plain-language explanation that can be understood without the formula, the meaning of every symbol, and `inline` or `display` mode. Before verification, `mathcheck.KatexChecker` parses all formulas with KaTeX (one `node` process using the frontend's `katex`, `KATEX_DIR`; `throwOnError`, `trust` off, timeout). An invalid formula gets one `repair_equation` run (`gen`, recorded) that sees only that formula, the parser error, its explanation and its symbols, and the result is parsed again. Status: `valid`, `repaired`, `fallback` (`latex = null`: the explanation alone is shown and is the claim) or `unchecked` (node or the package is missing: the LaTeX is sent as is and the browser validates). The claim that is verified, stored and carried in history is `$$latex$$ explanation Here $symbol$ is meaning; ...` (without the first part on fallback), so the verifier judges the final formula.
- **Diagram walkthroughs:** code lists the figures the generator may use: figure units of the final retrieved set that have a stored image, each as `[F<unit id>]` with its stored description and the course text around it (up to 3 non-retired `source` units of the same source on the same page or slide, or the keyframe's transcript unit). A `course_related` lesson is offered none. A walkthrough names a listed id, the labelled components and what each does, the flow through the figure, and a learner-focused takeaway. Code keeps it only if the id was listed, it has at least one component and a takeaway, and it does not copy the description word for word (normalised); otherwise it is stored as a dropped claim. A kept walkthrough is a `source` claim cited with the figure unit and its surrounding units, verified like any course claim; if it is not supported it is dropped and never offered as general knowledge. The shown `DiagramWalkthrough.figure` is a `Citation` built by code from the stored unit.
- **Storage** (migration `0007`): `answers.lesson` (the `Lesson` as returned), `answers.repair_run_id`, `answer_claims.shown_text` (CHECK: never for a dropped claim).
- **Unchanged outside chat:** the strict path (`answer.v1`, `DraftAnswer`) writes no lesson, makes none of the lesson calls and is what evaluation, calibration and a failed classification use.

### 8.3 Interactive visuals (`visuals.py`, `InteractiveVisual.tsx`, `POST /answers/{id}/interactive-visual`)

An optional visual explanation attached to a chat answer. The model never writes HTML, CSS, JavaScript, React, an iframe, a script or a URL: it fills a typed specification for one approved component, code validates it, a second model checks it against the answer, and a fixed frontend renderer maps it to the app's own React components. The static image path (`imagegen.py`, `POST /answers/{id}/visual`) is kept only as a fallback.

**Flow.** `POST /chat` returns the verified answer exactly as before, with `Answer.interactive_visuals = INTERACTIVE_VISUALS and not refused`. After the answer is on screen the client sends `POST /answers/{id}/interactive-visual` in a separate request, so the visual never delays the text. The route takes a per-answer advisory lock, returns the stored `answer_visuals` row if there is one, and otherwise:

1. **Inputs.** The shown claims of the answer in order (`answer_claims` with `disposition <> 'dropped'`; their positions are the indexes of `Answer.claims`), listed as `[C<n>] (course | additional knowledge) text`. Usable claims are `source` claims and `outside` claims with `enrichment_verdict = 'supported'`; an unchecked outside claim of a strict answer is never usable. Trusted figures: figure units cited by a shown `source` claim that have a stored image, listed as `[F<unit id>]` with their stored description. A refused answer or one without a usable claim returns `none` without a model call.
2. **Generation** (`gen`, prompt `interactive_visual`, schema `DraftVisual`, recorded in `model_runs`). `decision` is `none` (no visual would materially improve the explanation: the prompt's default for a fact, a definition or a short answer), `static_image` (a picture would help but no approved component can show it) or `interactive`. The prompt tells the model to use `source_figure` when a listed course figure already shows the idea.
3. **Validation** (`visuals.build`, fail closed with `VisualInvalid`): the rules below.
4. **Verification** (`verify`, prompt `verify_visual`, schema `VisualVerdict`, `fresh=True`): the verifier sees the usable claims and the whole visual as text (`visuals.as_text`: title, objective, text fallback, parts, links, items, table, controls, expressions, the computed truth table, formulas) and answers `supported`, `unsupported` or `contradicted`. One `verifications` row (`target_kind = 'interactive_visual'`, generator and verifier runs, DB-computed `level`). Only `supported` at `level >= VERIFY_MIN_LEVEL` is shown.
5. **Storage** (migration `0010`): `answer_visuals(answer_id PK, status, reason, spec, generator_run_id, verification_id)`, append-only, one row per answer. `status`: `ready` (with `spec`), `none`, `static_fallback`, `failed` (rejected by code or by the verifier; `reason`). A failed model call (transport error, invalid JSON after the retry, an unknown component or property in the reply) is not stored and returns `failed`, so a later request tries again; the failed runs are in `model_runs`.

**Approved components** (`VisualType`) and the parts each uses (`visuals.SHAPES`; a part the type does not use is cleared and never rendered or verified):

| Type | Required parts | Optional | Interaction |
|---|---|---|---|
| `labelled_diagram` | `nodes` (>= 2) | `edges` | pick a part to read what it does and what it connects to |
| `flowchart` | `items` (2-12 steps) | | ordered steps |
| `state_diagram` | `nodes` (>= 2), `edges` (>= 1) | | pick a state; a transition button moves to its target |
| `comparison_table` | `table` (2-6 columns, 1-12 rows) | | a real table with header cells |
| `timeline` | `items` with `marker` | | ordered events |
| `plot` | `axis`, `series` (1-4) | `controls` | curves of `y = f(x, controls)` |
| `truth_table` | toggle `controls` (1-4), boolean `outputs` | | toggles pick the row; rows computed by code |
| `graph` | `nodes`, `edges` | | circuit, network or dependency graph |
| `slider_demo` | `controls` (>= 1 slider), `outputs` | `axis` + `series` | sliders recompute readouts and curves |
| `step_simulation` | `items` (2-12) | `nodes`, `edges`, `highlight` per item | play / pause, previous, next |
| `toggle_comparison` | `items` (2-4) | | radio buttons switch the alternative |
| `expandable` | `items` (1-12) | | native `<details>` |
| `source_figure` | `figure_unit_id` of a trusted figure, `nodes` (its parts) | | the course's stored image; opens the cited page with the figure highlighted |

Every type also has `title`, `objective`, `alt` (accessibility label of the graphic), `fallback_text` (the explanation without the visual), `claim_ids`, and optional `formulas` (at most 4).

**Validation rules** (constants in `visuals.py`, checked again in `frontend/src/visualSpec.ts`):

- **Closed contract.** `DraftVisual` and its parts forbid extra properties (`extra="forbid"`), `type` is an enum: an unknown component or property is invalid output. There is no field for HTML, CSS, a class name, an event handler, an action or a URL.
- **Limits.** 16 nodes, 32 edges, 12 items, 6 x 12 table cells, 4 controls, 4 series, 4 outputs, 4 formulas; labels 80 characters, texts 400, the text fallback 1200, LaTeX 300; every number finite and within ±1e6; the whole spec at most 24 000 bytes. A slider needs `min < max`, `min <= default <= max` and at most 1000 steps; a toggle is 0 or 1. `step_ms` is clamped to 400-5000 ms, so a simulation runs for at most 60 s and only when the learner presses Play.
- **Text.** NFC, control, zero-width and bidi-override characters removed, whitespace collapsed. Text that contains a tag, a `javascript:` / `vbscript:` / `data:` scheme or any URL is rejected, not repaired.
- **Ids.** Node and control ids match `[a-z][a-z0-9_]{0,23}` and are unique; edges and `highlight` must name existing nodes; a control id may not be `x`, a constant or an operator name.
- **Expressions** (`visuals.compile_expr`). The source string is read by Python's parser (never executed) and converted to a tree: a number, a variable name, or `[operator, arguments]`. Numeric: `+ - * / ^`, unary minus, `sin cos tan exp ln log10 sqrt abs floor ceil min max`, `pi`, `e`, the control ids, and `x` in a series. Boolean (truth tables): `and or not xor`, `0`, `1`, the control ids. At most 200 characters, 60 nodes, depth 12. Anything else (a call, an attribute, a comparison, a name that is not a control) is invalid. The API returns the tree (`VisualExpr.ast`) next to the source text, which is display only.
- **Deterministic calculation.** The server evaluates the trees (`visuals.evaluate`): an output must be finite at the default values, a series must be defined on at least half of its range, the plot's y range is computed over the corners of the control ranges, and the truth table rows are computed for all 2^n inputs. The browser evaluates the same trees with a fixed interpreter (`visualSpec.evalAst`, a `Map` of the same operators). No `eval`, no `Function`.
- **Formulas.** Raw LaTeX, parsed by KaTeX through `mathcheck` (`trust` off). A formula KaTeX rejects keeps its explanation only (`status = fallback`); without `node` on the server it is `unchecked` and the browser validates it.
- **Grounding.** `claim_ids` (visual, nodes, items) index `Answer.claims`. An id that is not a usable claim is dropped; a visual left with no claim is invalid. `VisualSpec.source_claims` and `enrichment_claims` split the used claims by provenance.
- **Source figure.** `figure_unit_id` must be one of the listed trusted figures; `VisualSpec.figure` is a `Citation` built by code from the stored unit. The model supplies no image and no coordinates.

**Renderer** (`InteractiveVisual.tsx`). `validateVisual(raw, claimCount)` re-checks the whole spec on its own (exact key sets, types, limits, cross-references, every tree against the operator table). `VIEWS` maps each `VisualType` to one component; nothing else can be rendered. Every string is a React text node; styling is the app's fixed class names; the only image is a course figure served by `/units/{id}/image`; formulas use the existing KaTeX path (`mathHtml`, `trust` off). Controls are native buttons, range inputs, checkboxes, radio buttons and `<details>`, so they work from the keyboard; changing one updates only the React state of that visual. No component makes a network request or touches application or learner state. Graphics are `role="img"` with `alt`; changing text is in `aria-live` regions; tables have header cells; "Text version" always shows `fallback_text`. If validation fails the plain `fallback_text` is shown alone when it is safe text, otherwise nothing; an error boundary shows the fallback when a component throws. Neither breaks the chat.

**Provenance in the UI.** An element whose claims are course claims shows their citation chips; an element that rests on a general-knowledge claim is tagged "Additional knowledge, not from your course material" and has no chip. Below the visual: the verification level of the visual check, a note when general knowledge is used, and the chips of all course claims it was built from.

**Static image fallback.** The "Generate visual" button (the local image model) is offered only when the stored status is `static_fallback`, or when `INTERACTIVE_VISUALS=false`; it still needs `IMAGE_BASE_URL` / `IMAGE_MODEL`.

**Isolation.** `visuals.py` writes `answer_visuals`, `model_runs` and `verifications` only. It writes no `learner_events` row and nothing reads `answer_visuals` except the route: mastery, grading, assessments, the question bank, question generation, retrieval, follow-up history and evaluation are unchanged. Interactions never leave the browser.

**Limits.** The visual is English (a Hindi answer keeps an English visual). The graph layout is a fixed ring. `source_figure` lists the parts beside the image instead of drawing regions on it, because the generator sees a description, not pixels. The verifier's judgement of the visual is a model's judgement (NEEDED I7).

**Outside-knowledge isolation (all modes, enriched or strict):**
- Outside claims have no citations. The UI shows them in their own box, never mixed with course claims: "Additional explanation" next to course claims, "Outside course scope" for a `course_related` answer. For an enriched answer the box says the content was checked by a second model and gives the level.
- They never produce learner events. Passive exposure (§9) uses only units cited by shown `source` claims.
- They are never assessment material. Questions, rubrics, answer keys and feedback are built only from `question_sources`, which the FK restricts to source/derived units. Grading never sees chat answers.
- They never return as context: follow-up history carries shown `source` claims only.
- Enrichment exists only in `POST /chat`. The question bank, question generation, grading, assessments, the learner model, flashcards, `eval/rag_eval.py` and `eval/calibrate.py` never call an enriched retrieval and never read `answer_claims`, so their behaviour and every reported metric are those of the strict path. Being verified changes none of this: a verified general-knowledge claim is still uncited and still has no effect outside the chat answer it is shown in.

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

### 6.4 Topics page (`topics.py`, `summarize_topics` job)
After each activation a lowest-priority job (`TOPIC_SUMMARIES`, default on) writes one summary per topic and concept of the version, in reading order, one node per claim. A summary is a brief tutor answer scoped to that node: retrieval limited to the node (`topic_ids` or `concept_ids`), `tutor_answer` in brief mode, claim verification and the enrichment check. Course sentences carry citations; general knowledge is shown only when fact-checked and is labelled. A node with no verified sentence is `failed` and the page shows its taxonomy definition. Summaries write no learner event. `GET /courses/{id}/topics` adds, per concept, where it appears (files, pages or first video time), accepted prerequisites and what builds on it, and the caller's mastery once practised. The course map draws the same concepts as cards in columns by topic or by learning step (one more than the latest prerequisite).

## 10. Assessment

### 10.1 Bank (`assessment/bank.py`, `assessment/ondemand.py`)
Questions are written in the background, never in a request. Activating the first taxonomy version moves the course straight to `ready`; the bank is not a pipeline stage.
- **Quiz request** (`POST /assessments` with `counts`): the student asks for 0/2/4/6/8/10 questions of each type: `mcq` (single correct, SCQ in the UI), `msq` (multiple correct, MCQ in the UI) and `numeric`. Short answers are no longer written (older banks keep them and they are still graded). `ondemand.plan()` orders the scope's concepts weakest / most due first (an exam goes round the topics), spreads each type's questions over the concepts that can carry it (numeric needs equations in the concept's units), serves what the verified bank already has, and queues one `generate_questions` job (priority 5) for the rest. No model is called in the request.
- **`generate_questions` job**: one slot per claim, each through steps 1-5 below; a verified question is stored in the bank and added to the assessment in the same fenced transaction, then the job yields. A slot that never verifies tries up to 2 other concepts of the scope, then counts as missing. `GET /assessments/{id}` reports per-type `requested`, `ready` and `missing` and the job status (`writing`, `done`, `stopped`); the assessment is finished only when nothing is unanswered and writing is over.
- **Coverage**: the scope's concepts go round the topics (each topic's weakest / most due concept first); types take turns and each question takes the least-used concept that can carry its type, so a quiz covers every topic and concept it can before repeating one.
- **Sources**: the writer sees each passage with a `Source:` line (file, page / slide / video time, figure); `gen_question` v2 makes a stem name that place instead of "the provided text", and a stem that points at unseen text ("the provided text", "the visual guide", "the figure above") is dropped before verification. Each question carries its source references (file and location, no excerpt) so the student sees where it comes from before answering.
- **History**: `GET /courses/{id}/assessments` lists the student's quizzes, exams and diagnostics of that course; an unfinished one resumes at its first unanswered question.
- **Starter bank** (`fill_bank` job, phase `starter`, priority -10, after each activation): one verified `medium` question (`BANK_STARTER_PER_CONCEPT`, default 1; 0 = no starter fill) for each concept that has evidence. Type: the first of `mcq`, `msq`, `numeric` the concept supports and the checks accept (`numeric` only when the concept's units contain equations; `msq` only with `blind_answer` v2). Order (`bank.fill_order`): roots and prerequisites of other concepts first, then the rest, syllabus order inside each group; `BANK_STARTER_CONCEPT_CAP` (default 0 = all) limits the starter to the first N. A concept that already has enough servable medium questions (carried ones count) is skipped; one for which nothing verifies is skipped and logged. One cell per claim, then the job yields.
- **Readiness rule**: the course is `ready` when the first taxonomy version is activated. No bank job changes the course state or blocks chat; a failed bank job changes nothing. "Starter bank ready" is a status, not a state (below).
- **Background expansion** (phase `expand`, priority -30, queued by the starter when it ends; `BANK_BACKGROUND_EXPANSION`, default true): the concepts past the cap, then every concept × type × difficulty cell (`medium`, `easy`, `hard`), one question per cell before a second, up to `BANK_QUESTIONS_PER_CELL` (default 2). It writes one question per claim and stands back (20 s) while any higher-priority job is runnable, so alternate types and easy/hard questions are written only when the worker is idle or on demand (a quiz's `generate_questions` job, a refill).
- **Urgent refill** (phase `refill`, priority 5, queued by selection, §10.4): one more question for one concept, type and difficulty. Idempotent: dedupe key `refill_bank:<concept>:<type>:<difficulty>`, one active job at a time. It is queued on its own connection, so it survives a request that ends in 422, and a failure to queue never fails the request.
- **Dense mode** (`BANK_FILL_MODE=dense`; default `starter`): the first job fills every cell up to `BANK_QUESTIONS_PER_CELL` and there is no expansion job. It does not block readiness either.
- **Status** (`bank.coverage`, `BankStatusOut`, in `CourseOut.bank` and `AssessmentOut.bank`): `starter_ready` (the starter job of the active version has gone through its concepts, or every concept has a verified question), `generating` (a `fill_bank` job of the active version is queued or running), `concepts`, `covered` (concepts with at least one servable question). The UI shows "Starter bank ready" and "additional questions generating".
- Every phase uses the per-question steps below unchanged, so verification level, evidence provenance (`question_sources`), dedup and the taxonomy version of each question are as before. A fill job stops when its version is no longer active.

Per question:
1. `gen` → `GeneratedQuestion` from the concept's top units (accepted tags, definition and example roles, `source`/`derived` only). MCQ: 4 options, exactly 1 correct, and each distractor names a misconception. MSQ: 4 options, 2 or 3 correct, each wrong option names a misconception. Misconceptions are upserted into `misconceptions`.
2. Structural checks by code: option count, exactly one correct option, every source unit belongs to the course and is not generated (also enforced by FK), valid rubric unit ids ⊆ source units, and the numeric solver passes §10.2 on 3 random parameter draws.
3. Blind verification by `verify` (`fresh=True`, a separate run): it gets the stem (and options) plus the cited unit texts, but not the key, and returns `BlindAnswer`. It passes if the question is answerable and the answer matches the key (MCQ: same option; MSQ: exactly the set of correct letters, which needs `blind_answer` v2; numeric: within tolerance of the solver; short: `verify` marks its own answer against the rubric, ≥ 0.75). This writes a `verifications` row whose DB-computed `level` records self, cross-model or cross-family.
4. Dedup: reject if the signature `sha1(sorted concept names, sorted source unit ids, normalized answer)` exists in the course, or if the stem cosine to an existing stem for the same concept is ≥ `dedup_stem_cosine`.
5. Status `verified` if it passed and `level ≥ VERIFY_MIN_LEVEL`, else `rejected`. Failures retry up to 3 times, then are logged and skipped.

Only `verified` questions with `level ≥ VERIFY_MIN_LEVEL` are served. The level is shown on the question and in the report.

No request writes a question. `bank.generate_one` (synchronous, same steps) remains for scripts and tests only.

### 10.2 Numeric sandbox (`assessment/numeric.py`), a trust boundary
Solver code is LLM output and must be treated as hostile.
- AST allowlist: a single `def solve(**p)`. Only the `math` import. No attribute names starting with `_`. No `exec`, `eval`, `open`, `__import__`, `getattr`, `globals`, and no `while`.
- Run in `python -I -S` in a subprocess with `RLIMIT_CPU=2s`, `RLIMIT_AS=256MB`, no inherited env, and a 3 s wall timeout. Parameters go in and the result comes out as JSON over stdin/stdout.
- Variant values: draw each parameter from `(lo, hi, step)`, render the stem with `str.format`, and store `params` on the attempt.

### 10.3 Grading (`assessment/grading.py`)
- MCQ: index compare. MSQ: partial credit; marking any wrong option scores 0 and the first one marked names the misconception, otherwise the score is correct options marked / correct options. Numeric: `|x − solve(params)| ≤ tol·|solve(params)|`.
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

**When the bank lacks the question asked for** (`selection._try_concept`; diagnostic, micro-check, and a quiz or exam requested with `n`/`types`), in this order:
1. the same concept at another difficulty (the unseen question with the closest predicted p);
2. the same concept in another verified type (short answers of older banks included);
3. adaptive quiz only: a verified question on a direct prerequisite, marked "prerequisite check" (an exam keeps its fixed coverage, a diagnostic its own descent, a micro-check its cited concept);
4. fewer questions than asked (a 422 when there is none at all).

A concept on which the student has fewer than `BANK_REFILL_THRESHOLD` (default 1; 0 = never) unseen servable questions of the asked types gets an urgent refill queued (§10.1). A quiz or exam with per-type `counts` keeps the types the student asked for: it serves what the bank has (any difficulty) and its own `generate_questions` job writes the rest.

The assessment stores its taxonomy version and `selection_params`.

**Diagnostic** (`kind="diagnostic"`, new student): start from the root concepts (no accepted prerequisites) in syllabus order and ask one medium question each (the starter bank holds these). If an answer is correct, move to that concept's dependents and skip their easy prerequisites. If it is wrong, stop descending that branch. Stop at 10 questions.

### 10.5 Tutor turn (`tutor.py`)
1. Save the user message. Retrieve with `enrich=TUTOR_ENRICHMENT` (§7.1), then produce the `Answer` (§8.1; §8 when enrichment is off).
2. Passive update (§9) on the concepts of the cited units. An answer with no cited unit (`course_related`) changes nothing and gets no micro-check.
3. If not refused, attach one micro-check: a new `assessments(kind='microcheck')` with one question on the main answered concept, chosen by §10.4 with `n=1`. When answered via `POST /attempts`, it is a normal observation.
4. If `students.language='hi'`, translate the shown claim texts to Hindi with `gen` after grounding (`translation_run_id`). Citations stay the same, and the UI marks the text as translated.

### 10.6 Report (`assessment/report.py`)
- `weak_topics`: concepts in the assessment scope with `m < 0.5`, sorted by `m`, with confidence.
- `misconceptions`: grouped `attempts.misconception_id` for this assessment, plus any repeated in earlier attempts, with evidence attempt ids.
- `next_concepts`: the top 3 by the §10.4 priority, each with a one-line reason built by code (for example "prerequisite of X, mastery 0.31").

### 10.7 Voice input for chat (`voice.py`, `VoiceInput.tsx`, `transcribe_voice` job)

Speech-to-text for the chat question only. The transcript is put into the normal chat input, the learner edits it and presses Ask; it is never sent automatically. Typed chat is unchanged and `POST /chat` does not know how its text was made, apart from the provenance id below.

- **Recording (browser):** `MediaRecorder` on a `getUserMedia({audio})` stream. The container is chosen at run time, the first of `audio/webm;codecs=opus`, `audio/webm`, `audio/ogg;codecs=opus`, `audio/mp4` that `MediaRecorder.isTypeSupported` accepts (none: the browser default, which the server may reject). Controls: start, pause/resume, stop, re-record, cancel; elapsed time (pauses excluded) against the limit, with an automatic stop at the limit. After stop the recording can be played back, then *Transcribe* uploads it. Permission, missing-device, busy-device and unsupported-browser errors are shown in words. Leaving the screen stops the recorder and the microphone tracks, revokes the preview object URL and aborts an upload in flight.
- **Upload checks** (`POST /voice/transcriptions`, multipart), in order: declared type in the allow-list (`audio/webm`, `audio/ogg`, `audio/mp4`; parameters ignored), size cap enforced while streaming (`VOICE_MAX_MB`, also on `Content-Length`), magic bytes of that container, then `ffprobe`: an audio stream and no video stream, and a duration measured by the server between 0.3 s and `VOICE_MAX_SECONDS` (a MediaRecorder file has no duration in its header, so the audio packets are read when the container gives none). The stored path is generated (`{course}/voice/{id}.{ext}` under `DATA_DIR`); the client file name is not used and no route serves the audio. A rejected or failed upload leaves no file; temp files of a killed process are removed at API startup.
- **Job:** the upload enqueues `transcribe_voice` (§5.0) in the transaction that inserts `voice_transcriptions`, and returns 202. The worker transcribes with the configured `ASR` model (the same `WhisperTranscriber` instance as video ingestion, §5.3): `language` is `en`, `hi`, or `auto` (detected by the model). The API process never loads the model. Priority 10 (ahead of pipeline jobs), 2 attempts. Segment progress is written to `jobs.progress`. A transcription has no status column: it is its job's status, with `dead` shown as `failed`.
- **One at a time, no duplicates:** the dedupe key is `transcribe_voice:student:{s}:course:{c}`. While that job is queued or running, the same bytes (sha256) return the existing transcription with 200, other audio gets 409.
- **Restore:** `GET /voice/transcriptions/pending` returns the newest transcription of the student and course that is not acknowledged and not cancelled. The chat screen asks for it on mount and on the browser's `online` event: a running one is polled again (1 s; a network error keeps polling), one that finished meanwhile is put into the input, a failed one offers retry.
- **Retry, cancel, acknowledge:** `POST .../retry` requeues a `failed` transcription whose audio is still stored (the job's manual retry, §5.0). `DELETE /voice/transcriptions/{id}` cancels a queued, running or failed one (the job becomes `cancelled` and loses its lease, so the worker's next fenced write raises `LeaseLost`; the audio is deleted) and acknowledges a succeeded one. The row is kept in every case.
- **Raw audio:** deleted when the transcription succeeds (`VOICE_DELETE_AUDIO=true`, the default) or is cancelled or superseded by a newer recording; `false` keeps the audio of successful transcriptions on disk. `audio_deleted_at` records the deletion.
- **Provenance:** `voice_transcriptions` holds student, course, job, container, sha256, size, measured duration, requested and detected language, `asr_model_id` and the transcript as the model wrote it. `POST /chat` takes an optional `voice_transcription_id`; it is stored on the user row of `chat_messages` when it belongs to that student and course (else `NULL`), next to the text that was actually sent.
- **Learner model:** untouched. No `learner_events` row is written by this path; the turn that follows is an ordinary §10.5 turn.
- **Pipeline isolation:** `transcribe_voice` jobs are not course work: they are left out of `CourseOut.jobs`, of the busy checks for course deletion and source removal, and a dead one never changes the course state or an update in progress.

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
| POST | `/chat` | `{student_id, course_id, scope, message, voice_transcription_id?}` | `Answer`: `category`, `claims[{text (Markdown), kind: source\|outside, section, citation_ids, verification_level}]`, `lesson` (§8.2, `null` for strict and refused answers), `citations`, `diagrams`, `nearest`, `micro_check` |
| POST | `/answers/{id}/interactive-visual` | | `VisualOut` (§8.3): the stored visual of the answer, or one generated, validated and verified now; 404 for an unknown answer or `INTERACTIVE_VISUALS=false` |
| POST | `/answers/{id}/visual` | | static image fallback (§8.3): one cached PNG from the shown, supported course claims; 503 without a local image model |
| GET | `/answers/{id}/visual/image` | | that PNG |
| POST | `/assessments` | `{student_id, course_id, kind, scope, n}` | `{id, questions: QuestionOut[]}` |
| POST | `/attempts/{id}` | `{response}` | `Graded` |
| GET | `/assessments/{id}/report` | | `Report` |
| GET | `/students/{id}/dashboard` | `course_id` | mastery and confidence per concept, schedule, recent reports |
| GET | `/units/{id}` | | `Citation` |
| GET | `/voice/config` | | `{max_seconds, max_bytes, languages, mime_types}` (§10.7) |
| POST | `/voice/transcriptions` | multipart `file`, `course_id`, `language` (`auto`\|`en`\|`hi`), `student_id?` | `VoiceOut` `{id, status, progress, language, detected_language, transcript, duration_seconds, error, can_retry}`; 202 queued, 200 already here |
| GET | `/voice/transcriptions/pending` | `course_id`, `student_id?` | `VoiceOut` or `null` |
| GET | `/voice/transcriptions/{id}` | | `VoiceOut` |
| POST | `/voice/transcriptions/{id}/retry` | | `VoiceOut` (only `failed`, audio still stored) |
| DELETE | `/voice/transcriptions/{id}` | | `VoiceOut` (cancelled, or acknowledged) |
| GET, POST | `/courses/{id}/evaluation/sessions` | POST `{name}` | the caller's evaluation sessions of the course; POST creates one (§12.4) |
| GET | `/courses/{id}/evaluation/answers` | | the caller's completed tutor answers in the course `[{answer_id, question, refused, latency_ms, created_at}]` |
| GET | `/evaluation/sessions/{id}` | | session: items (question, answer text, citations, annotation, `missing`), course sources, reports, `formal_ready`, `unreviewed` |
| POST | `/evaluation/sessions/{id}/items` | `{answer_ids}` | session; 409 once frozen; 404 for an answer that is not the caller's in this course |
| DELETE | `/evaluation/sessions/{id}/items/{item_id}` | | session; 409 once frozen |
| POST | `/evaluation/sessions/{id}/ask` | `{message, response_mode?}` | session: a normal chat turn whose answer is selected; 409 once frozen |
| POST | `/evaluation/sessions/{id}/items/{item_id}/rerun` | | session: the question asked again, the new answer replaces the item (explicit rerun); 409 once frozen |
| PUT | `/evaluation/sessions/{id}/items/{item_id}/annotation` | `{expected, category, reference_answer, gold[{source_id, page?, bbox?, t?}], human_reviewed, reviewed_by}` | session; 422 for evidence of another course or a location that does not fit the source kind |
| POST | `/evaluation/sessions/{id}/reports` | `{mode: diagnostic\|formal, include_personalization}` | 202 report row (`running`); freezes the session on the first call; 409 for an empty session, a running report, or a formal report with missing annotations |
| GET | `/evaluation/reports/{id}` | | `{status, progress, error, final, final_label, checks, failures, personalization, files, run}` |
| GET | `/evaluation/reports/{id}/files/{name}` | | one artifact of a finished report (`system_evaluation.zip`, `.md`, `.json`, the CSV files, `charts/*.svg`) |

Errors return `{detail}` with a 4xx status. A course state that does not allow the action returns 409 (§3.2). Uploads accept only `.pdf`, `.pptx`, `.mp4`, `.webm` and `.mkv`, and the file is checked by magic bytes, not only the extension. Size cap: 2 GB for video, 200 MB otherwise. A duplicate upload (same sha256 in the course) returns the existing source. Voice recordings have their own checks and limits (§10.7).

### 11.2 Frontend (`frontend/`)
Scaffold: `npm create vite@latest frontend -- --template react-ts`. Libraries: `react-router`, `pdfjs-dist`, `cytoscape` (course map), `react-markdown` + `remark-math` + `rehype-katex` (tutor text), `katex` directly (typed math blocks). No UI kit is required.

Screens, built in this order:
1. **Upload**: file drop, course state badge, per-source progress bars from job progress (poll `GET /courses/{id}` every 2 s), a retry button on dead jobs, and taxonomy warnings.
2. **Tutor chat** plus **citation panel**. Chips open a right-hand panel: PDF.js at `page` with a bbox overlay (PDF points scaled to the viewport), or `<video>` with `currentTime = t_start`. Derived-unit chips are labelled "AI description". Linked chips switch the panel to the other modality. The refusal state must be visible. The micro-check renders inline. A tutor lesson (`Answer.lesson`, §8.2) is shown as its parts in reading order, each with a fixed heading (`answerView.SECTION_LABELS`):
   - a `source` block is one paragraph (its claims joined, a numbered list for working steps) followed by the citation chips of its claims;
   - an `outside` block is the same prose in its own box inside the part, labelled "Additional knowledge, not from your course material" with the level of the second-model check, and never has a chip;
   - a math block is rendered with KaTeX from the raw LaTeX (`throwOnError`, `trust` off), followed by its explanation and symbol list; a formula that is `null` or that KaTeX rejects is replaced by the explanation, never shown as raw LaTeX or an error;
   - a diagram walkthrough shows the course figure (stored image, file and page/slide/time, opens the citation panel) beside its components, flow and takeaway; that figure is not repeated in the diagram list below;
   - a `course_related` lesson is one "Outside course scope" box.

   Below the lesson, "Course diagrams and citations" lists the remaining course figures and every citation chip. A strict answer (no lesson) is shown in up to four blocks, and a claim appears in exactly one of them:
   - **From your course material**: `source` claims grouped under their section headings, each with its chips;
   - **Additional explanation**: `outside` claims of an answer that also has course claims, labelled as general knowledge without course citations and, for an enriched answer, as checked by a second model with its level;
   - **Outside course scope**: the `outside` claims of a `course_related` answer, or the refusal of an `off_topic` question;
   - **Course diagrams and citations**: each diagram as its stored image with file and page/slide/time, labelled "AI description of figure/slide/video frame" (the caption is a model's description), opening the citation panel; then every citation chip.

   Between the answer and that list, the optional **interactive visual** (§8.3): requested after the answer is shown ("Preparing an interactive visual…" meanwhile), rendered by the fixed component set from the validated spec, with its text version, verification level and citation chips; nothing is shown when the server returns `none` or `failed`, and the static "Generate visual" button appears only for `static_fallback`.

   Claim text is rendered as Markdown with KaTeX (`$...$`, `$$...$$`). Model output is untrusted: raw HTML is dropped, unsafe URLs are filtered and Markdown images are not rendered, so the only pictures in an answer are course figures the app serves. The renderer changes no character of the text; malformed LaTeX is shown as its source text and a rendering failure falls back to the plain text of that block, so neither breaks the answer or the chat. A display equation, a wide inline formula, a table or a code block scrolls inside its own box, and the page never scrolls sideways on a small screen.
   Above the composer, the voice control (§10.7): *Speak*, a language choice (detect, English, Hindi), recording time, pause/resume, stop, re-record, cancel, playback, *Transcribe*, upload and transcription progress, errors. The transcript is appended to the input and focused; the Ask button is the only way to send.
3. **Quiz**: scope picker (topics/concepts/sources), type mix, question runner, per-answer feedback with chips, and the verification level per question.
4. **Report**: weak topics, misconceptions, next concepts, and a "practice these" button.
5. **Dashboard**: mastery bars with confidence, the course map (nodes coloured by mastery, prerequisite arrows), and the schedule.
6. **System evaluation** (`Evaluation.tsx`, §12.4): choose or create a session for the selected course; add completed tutor answers (checkbox list) or ask inside the session; the table of selected answers with outcome, latency and what each annotation still lacks; the annotator (expected outcome, category, reference answer, expected locations, human review with the reviewer's name) beside a viewer of the course sources (PDF.js page or slide with a region drawn by dragging, `<video>` with "add timestamp"); the tutor's own citations only move the viewer and never fill an annotation. "Generate evaluation report" with the mode, the finality conditions (missing annotations block a formal report, unreviewed annotations make it `FINAL: NO`), the optional personalization checkbox, a progress bar polled every 1.5 s, failures, the failed integrity checks and download links.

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

### 12.4 Live course evaluation (`backend/app/evaluation.py`, `eval/live_report.py`)

The dataset evaluation (§12.1–12.3, `run_all.py`) is unchanged. This is a second entry to the same report pipeline, for a course a user uploaded: upload → ask the tutor normally → select completed answers → optionally annotate → generate a report.

- **Sessions** (`evaluation_sessions`, per course and user). Items (`evaluation_items`) are completed chat answers of that user in that course, added from the list or asked inside the session through `tutor.chat_turn` (a real chat turn). The tutor is rerun only by `ask` and by the explicit `rerun` of one item.
- **What is persisted.** Chat already stores the question, claims, citations, retrieval candidates, refusal state and model runs; `answers.latency_ms` (new) stores the wall time of the chat turn. `evaluation.snapshot()` reads those rows into one JSON document per answer: question, claims with dispositions and citations, cited units with location and full text, the final retrieved passages in rank order, retrieval mode / sufficiency / threshold, the generator, sufficiency, verifier, repair and translation runs with model, prompt version, tokens and latency.
- **Freeze.** The first report of a session writes every item's snapshot, sets `frozen_at` and `dataset_sha256` (sha256 of the snapshots as stored). From then on items cannot be added, removed or rerun, and every report reads only the snapshots. Annotations stay editable.
- **Annotations** are a reviewer's input and are stored as given after validation: `expected` (`answerable` | `off_material`), `category` (the §12.1 question types; `off_material` goes with the off-material label), `reference_answer`, `gold` locations (PDF page with optional bbox in PDF points, slide, or video second; each must be a source of the session's course and fit the source kind), `human_reviewed` with `reviewed_by` and `reviewed_at`. No code writes a label, a reference answer or a location.
- **Diagnostic mode** reads no annotation. It reports judge-based faithfulness, answer relevancy, context precision (answered questions; judged relevance of the ranked passages, no gold) and judge support rate, citation validity (citations that point at a located unit of a current source of the course), refusal rate and outcome counts, and latency (mean, median, p95 over answers that recorded it). Context recall, citation precision/recall, location accuracy and refusal precision/recall/F1 are `null` with the reason "needs gold annotations". The report is always `FINAL: NO` and says it is judge-based and non-final. Without a judge model the judge metrics are `null`, not zero.
- **Formal mode** is refused (409) until every question has the label and category and, when answerable, a reference answer and at least one location. It adds context recall, citation precision/recall (micro, macro), location accuracy (source, page/time, region) and refusal precision/recall/F1, with the same functions as §12.2 (`rag_eval.score_answer`, `ragas`, `STATS`). The first citation is the lowest unit id cited by the first shown course claim (chat does not store citation order).
- **Finality.** `live_report.integrity()`: `formal_mode`, the dataset gate's `real_models`, `independent_judge`, `calibrated_thresholds` and `clean_commit` (shared code, `report.model_checks`), `frozen_answers_unchanged`, `complete_annotations`, `human_reviewed_labels`, `judge_metrics_complete`, `answer_models_match` (the answers were generated by the configured generator) and, when a simulation is attached, `personalization_final`. Every check must hold for `FINAL: YES`.
- **Personalization** is optional: the newest saved `simulate_*.json` under `eval/results` is attached with its own provenance and status. Nothing is simulated from here. Not requested or not found = "not included" with the reason, no personalization file, chart or number.
- **Artifacts**, in a new directory `DATA_DIR/{course_id}/evaluation/session_{id}/run_{UTC timestamp}_{mode}/` (never reused; files are opened with `x`): `system_evaluation.json`, `system_evaluation.md`, `rag_question_results.csv`, `rag_summary.csv`, `charts/{rag_metrics,retrieval_ablation,refusal}.svg`, `system_evaluation.zip`, plus `personalization_results.csv` and the two personalization charts when a simulation is attached. Provenance in every file: course id, session id, selected answer ids, git commit and dirty flag, dataset hash, models per role and the models that generated the answers, prompt versions, thresholds, judge, bootstrap seeds.
- **Execution.** The report runs in a thread of the API process; progress, failure and the result are in `evaluation_reports`. A report interrupted by a restart is marked failed at the next start. The provider is recorded as `real` unless the app was built with injected stand-in models.
- **Limits.** The selected questions are not a sample of any population. Only course claims are judged; general-knowledge blocks of an enriched answer are not scored. Locations are matched by filename as in §12.2.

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
- `live evaluation` (`python eval/live_report.py --self-check`, no database or model; not a pytest file): invented frozen answers and a stub judge; diagnostic reads no label (identical results with and without annotations), computes no gold metric and is `FINAL: NO`; judge metrics are `null` without a judge; formal computes the gold metrics; the gate passes only for a formal report with real models, a clean commit and reviewed annotations, and fails on an unreviewed label or a changed frozen hash; a missing annotation stops a formal report; an existing run directory is not overwritten; the ZIP holds every artifact.
- `tutor enrichment`: each of the four categories; course claims and enrichment are separate and enrichment is uncited; a `course_related` answer shows the generator no passage, writes no learner event and has no micro-check; `off_topic` generates nothing; exact-term evidence survives a zero rerank score, through an alias; a contradicted block is dropped; an answer with no supported block becomes `course_related`; strict chat makes no classification call; only enrichment verified as `supported` is shown (unsupported, contradicted, missing, duplicated, invalid and timed-out verdicts drop it) with its run, verdict and level stored; enrichment has no learner, question, assessment or strict-evaluation effect; a failed classification (invalid JSON, unknown class, wrong shape, timeout) gives a strict answer and refuses an uncovered question; LaTeX with single or doubled backslashes (`\nabla`, `\neq`, `\nu`, `\theta`, `\rho`, `\frac`) is identical after parsing, in the database and in the API response, and ordinary text is untouched; exact phrase, heading and title evidence without a taxonomy entry prevents a refusal, while retired, unready, out-of-scope and other-course units are never protected; Frontend: section grouping, one block per claim, KaTeX inline and display, unsafe HTML/images/links not rendered, the API's LaTeX string renders its symbols, malformed math shows as source text, a renderer failure falls back to plain text.
- `tutor lesson` (`test_tutor_lesson.py`, subject-neutral, fakes only): a broad question gives parts in reading order with blocks of one provenance each and every shown claim in exactly one block; a narrow question gives one `direct_answer` block and no repair, enrichment or KaTeX call; every part alone is a valid lesson; parts with nothing shown are absent and an empty lesson is refused; strict and refused answers have no lesson; the prompt sets no fixed counts; repair uses only accepted claims, is a recorded run, stores generated and shown text, re-verifies changed texts, and an unusable repair (new number, new formula, passage label, missing or extra index, failed re-check, invalid JSON, timeout) keeps the accepted claims as written; a math block with single or doubled backslashes is identical after parsing, in `answers.lesson`, `answer_claims`, `model_runs` and the API; invalid LaTeX gets exactly one isolated repair and then the explanation; without KaTeX on the server formulas go out `unchecked`; real KaTeX accepts and rejects the expected formulas (needs node and the frontend packages); a walkthrough cites the trusted figure unit and its surrounding text, and an unlisted id, a copied description, a missing component or an unsupported walkthrough is never shown; additional knowledge in a lesson changes no learner, question or assessment row and the strict evaluation path writes no lesson. Frontend (`lessonView.test.tsx`): parts in order as connected prose, additional knowledge boxed and chip-free, citation chips kept, numbered steps, math from the wire form with every backslash, fallback to the explanation, figure beside its walkthrough and not listed twice, the outside-scope box, no model text rendered as markup, English on request for a translated lesson.
- `interactive visuals` (§8.3): no test file was added (by instruction). `python -m app.visuals` is a self-check without a model or a database: one synthetic, subject-neutral draft per approved component builds a valid spec, and markup, a URL, a call or attribute in an expression, an unknown name, an unbounded slider, a dangling edge, a missing claim, an unlisted figure, an oversized list, a ragged table, an unknown component and an unknown property are all rejected. `tests/test_structured.py` has a sample for the two new prompts. Tests of `visuals.create`, the route and the renderer are pending (NEEDED M8).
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
- Tutor enrichment: on for chat (`TUTOR_ENRICHMENT=true`), never used by assessment or evaluation. `TUTOR_ENRICHMENT=false` gives strict course-only chat. General knowledge is shown only after the enriched-claim check (§8.1); there is no setting that shows it unchecked. A failed classification means a strict answer (§7.1).
- Outside knowledge in strict answers: off (`ALLOW_OUTSIDE_KNOWLEDGE=false`). Enrichment and this flag change only what is displayed, never assessment or learner state.
- Interactive visuals: on (`INTERACTIVE_VISUALS=true`), one generator and one verifier call per answered chat question, made after the answer is shown. They are shown only when validated by code and found supported by the verifier; they never affect mastery, grading, assessments or question generation (§8.3). The static image is a fallback only.
- Verification minimum: cross-model (level 2). Cross-family (level 3) is the configured default pairing and is recorded when met.
- Audio tutoring (6e): spoken answers are not planned. Spoken questions are supported as speech-to-text input only (§10.7): one recording of at most `VOICE_MAX_SECONDS` (180) and `VOICE_MAX_MB` (25), raw audio deleted after transcription, nothing sent without the learner pressing Ask.
