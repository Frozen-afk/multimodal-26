# PROGRESS

## Video ingestion: defensive media handling after a remote `IndexError` (2026-10-13, uncommitted)

Report: a video upload on another machine failed with `IndexError: tuple index out of range`; the course page showed only
"Could not be processed: IndexError: tuple index out of range". The file, database, traceback and logs of that machine are
not available. **The root cause is not proven.** This is an audit of the local code and a defensive fix.

Code paths audited:
- `backend/app/sources.py`: `save_upload`, `_stream_to_temp`, `_check_video` (extension allow-list, magic bytes, upload probe).
- `backend/app/ingest/media.py`: `_run`, `FfprobeProber.probe`, `WhisperTranscriber.transcribe`, `ContentSceneDetector.cuts`, `FfmpegFrames.frame`.
- `backend/app/ingest/video.py`: `run_video`, `make_segments`, `_split`, stored `asr` run decoding, checkpoint handling.
- `backend/app/ingest/jobs.py` (`make_ingest_source`), `backend/app/ingest/units.py` (`publish`, `abandon`), `backend/app/worker.py` (`_execute`), `backend/app/jobs.py` (`fail`, `_bury`, `retry`).
- `backend/app/courses.py` (`last_error` in the course payload), `frontend/src/CoursePage.tsx` (shows `job.last_error` as text).

Findings (unsafe indexing, unpacking and shape assumptions in the video path):
- `run_video` always called the transcriber, also for a video with no audio track. With the real stack this asks faster-whisper
  (PyAV) to decode an audio stream that does not exist. This is the most likely source of the reported error; it was not reproduced here (PyAV is not installed).
- `WhisperTranscriber`: `segments, info = model.transcribe(...)` (fixed 2-unpack), `w.word.strip()` on a word that may be `None`.
- `ContentSceneDetector`: `for start, _end in detect(...)[1:]` (fixed 2-unpack of each scene).
- `FfprobeProber`: only `ValueError`/`KeyError`/`TypeError` were caught; a JSON list, a non-dict stream or `"format": []` raised `AttributeError`. Duration came from `format.duration` only. An attached picture (cover art) counted as a picture track.
- `run_video`: `Word(*w)` and `stored["words"]`/`stored["cuts"]` on a stored run; frame bytes were not checked; a NaN duration was not rejected by name.
- The worker stored `f"{type(e).__name__}: {e}"` for any exception, so a raw exception text reached the UI. `ffprobe` stderr (which contains the stored file path) was part of a `MediaError` message.
- No unsafe index was found in `make_segments`/`_split` (an empty word list and an empty cut list are handled), and none in `units.publish`/`abandon`.

Defensive fixes:
- `MediaError(reason, *, stage, retryable, source_id, cause)`. `str()` = `reason [stage=...; retryable=yes|no; source=N; cause=Type@file.py:line]`; without a stage it is the plain reason, so PPTX conversion and voice errors are unchanged. This string is what `jobs.last_error`, `job_attempts.error` and `sources.error` store and what the course page shows.
- `video._stage(name, source, root)` wraps every media step (`probe`, `transcription`, `scene_detection`, `segmentation`, `frame_extraction`). A `MediaError` gets the stage and source id, and the data directory and file path are replaced by `<data>`/`<file>`. Any other exception becomes a `MediaError` with a fixed reason and `cause` = exception type + file name and line (no message, no path). `LeaseLost` passes through. VLM, embedding and database errors are not wrapped.
- Silent video: valid. No audio track -> the transcriber is not called, keyframe units only. With `EXTRACT_FIGURES=false` the error is "audio stream required: ...".
- Audio-only file, cover-art-only "video", unknown/NaN/zero/over-limit duration: explicit `probe` errors (upload: 422 as before).
- `media.parse_probe`: every field type-checked; duration = container, else the first stream with one; `MediaInfo.frame_rate` from `avg_frame_rate`/`r_frame_rate` (`_rate`: `0/0`, `30/`, `a/b`, `1/2/3`, non-strings -> `None`, never an error). The frame rate is recorded only; nothing depends on it.
- Whisper result and scene list are shape-checked before unpacking; transcript words and cuts are validated (`_words`, `_cuts`); a malformed stored `asr` run is recomputed; a frame that is not PNG bytes is a `frame_extraction` error.
- Upload: a file whose name has no allowed extension is accepted when its first bytes are an MP4 (`ftyp`) or EBML (WebM/Matroska) signature; it is stored as `original.mp4`/`.webm`/`.mkv` and still must pass the probe. Any other content keeps the 415. A PDF or PPTX without its extension is still refused (unchanged).
- Tool or library missing and tool timeout are `retryable=yes`; file-content errors are `retryable=no`.

Not changed: the retry policy (the worker still retries every failure up to `max_attempts`; `retryable` is recorded, not enforced), terminal cleanup (`units.abandon` already retires units and removes links, artifact rows and derived files, keeps the upload, and clears the checkpoint; now also covered for the `IndexError` case), PDF/PPTX ingestion, voice transcription, the frontend, the database schema.

Files: `backend/app/ingest/media.py`, `backend/app/ingest/video.py`, `backend/app/sources.py`, `backend/tests/fakes.py` (`audio` key in the fake script), `backend/tests/test_video.py` (+14 tests), `backend/tests/test_media_providers.py` (+5 tests).

Exact local checks (Python 3.11.16, a scratch venv without torch/docling/FlagEmbedding/faster-whisper/scenedetect/PyAV, pgserver PostgreSQL; deterministic fakes only):
- `pytest tests/test_video.py tests/test_media_providers.py tests/test_upload.py tests/test_ingest.py tests/test_worker.py tests/test_figures.py tests/test_crosslink.py tests/test_slice4_demo.py tests/test_slice6_demo.py tests/test_serving.py` -> **113 passed** in 24 s.
- `pytest tests/test_video.py tests/test_media_providers.py` -> **41 passed** (22 before this change).
- `ruff check` on the 6 changed files -> `All checks passed!`. `python -m compileall` on the 3 changed modules and an import of `app.ingest.media`, `app.ingest.video`, `app.sources`, `app.ingest.jobs`, `app.worker` -> ok.
- Not run: the whole backend suite, frontend typecheck/build (no frontend change), any real `ffprobe`/`ffmpeg`/faster-whisper/PySceneDetect (none is installed here).

Pending: reproduction on the failing machine and validation with real media (NEEDED E8).

## Starter question bank, background expansion, no question written in a request (2026-10-13, uncommitted)

Question-bank status before this change: activation already moved the course straight to `ready` (migration 0017, on-demand
questions); `fill_bank` was a warm-up of `BANK_WARM_PER_SOURCE` single-correct questions per file; a diagnostic or a quiz with
`n`/`types` that found no candidate called `bank.generate_one` inside the request (a micro-check did not). `filling_bank` was not entered.

Changed (SPEC §10.1, §10.4):
- **Readiness rule**: unchanged lifecycle, `ready` at the first activation. No bank job changes the course state or blocks chat.
  New: `CourseOut.bank` / `AssessmentOut.bank` (`BankStatusOut`: `starter_ready`, `generating`, `concepts`, `covered`).
- **Starter bank** (`fill_bank`, phase `starter`, priority -10): one verified medium question per concept with evidence, first of
  `mcq`, `msq`, `numeric` that the concept supports and that verifies (numeric only with equations in the concept's units).
  Order: roots and prerequisites first, then syllabus order; optional cap `BANK_STARTER_CONCEPT_CAP`.
- **Expansion** (phase `expand`, priority -30, queued when the starter ends): concepts past the cap, then every
  concept × type × difficulty cell up to `BANK_QUESTIONS_PER_CELL`; one question per claim; waits while a higher-priority job is runnable.
- **Refill** (phase `refill`, priority 5, key `refill_bank:<concept>:<type>:<difficulty>`): queued by selection, own connection.
- **Selection** no longer generates: same concept other difficulty -> same concept other verified type -> verified direct
  prerequisite (adaptive quiz only) -> fewer questions. `bank.generate_one` has no request caller left.
- **Settings**: `BANK_FILL_MODE` (`starter` default, `dense`), `BANK_STARTER_PER_CONCEPT` (1), `BANK_STARTER_CONCEPT_CAP` (0 = all),
  `BANK_BACKGROUND_EXPANSION` (true), `BANK_REFILL_THRESHOLD` (1). `BANK_QUESTIONS_PER_CELL` is read again (expansion and dense
  target). `BANK_WARM_PER_SOURCE` is no longer read (kept so older `.env` files load).
- No migration: every phase is the existing `fill_bank` job kind with a `payload.phase`.
- Frontend: course page shows "Starter bank ready" / "additional questions generating"; the quiz shows the latter when a run has it.
- A quiz or exam with per-type `counts` is unchanged: it keeps the asked types and its `generate_questions` job writes what is missing.

Checks run (fake providers, PostgreSQL from the pgserver wheel; the full suites were NOT run):
- `ruff check` on the changed backend files and `test_bank.py`, `test_selection.py`: clean. Import of `app.main`, `app.worker`: ok.
- `tests/test_bank.py -k "starter or warm_up_off or failed_cell or infrastructure_failure"`: 5 passed. The focused flow is
  `test_course_is_ready_before_the_starter_bank_and_expansion_and_refills_run_behind_it`.
- Tests changed because the contract changed, each run alone and passing: `test_selection.py` (`only_verified...`,
  `empty_bank_writes_nothing_in_the_request_and_queues_one_refill`, `numeric_question_gets_fresh_parameters...`),
  `test_assessment_api.py::test_new_student_diagnostic_then_adaptive_quizzes_on_the_gold_course` (diagnostic from the starter bank).
- Frontend `npm run typecheck` and `npm run build`: ok.

Not verified:
- The rest of the backend suite and the frontend tests. Tests that relied on a question being written inside a diagnostic,
  micro-check or `n`/`types` quiz on an empty bank (for example in `test_slice*_demo.py`, `test_tutor_*`, `eval/simulate.py`) may fail.
- Real models: starter fill time per concept (with model swapping), share of concepts whose starter question verifies, expansion
  throughput and its effect on chat latency with more than one worker, refill latency after a short diagnostic.
- With `BANK_STARTER_CONCEPT_CAP` > 0 a diagnostic can reach a concept the starter has not covered yet: it is skipped and refilled.

## Benchmark profiles, drafting recovery and one finality gate (2026-10-12, uncommitted)

Offline evaluation tooling only (`eval/course_benchmark.py`, `eval/review_dataset.py`, `eval/ragas_adapter.py`, `eval/common.py`).
No tutor, retrieval, grounding, assessment, question-bank or learner code changed. Details: `docs/evaluation.md`, "Real-course benchmark".

- Profiles `smoke30` (10/4/4/4/8, never final) and `final100` (30/20/15/15/20) with the exact distribution stored in the manifest and
  enforced at draft, freeze, run and review. A manifest without a profile and with the smoke30 distribution is read as `smoke30`.
- Drafting keeps valid candidates and requests only the missing slots of a category again (new seed, accepted and rejected questions
  listed). Rejected: normalised duplicates, unknown unit ids, malformed references, wrong category, multi-source without useful
  evidence from two sources, diagram without a figure. Bounded (`ceil(count / 5) + 3` calls per category); exhaustion raises
  `DraftExhausted` with category, missing count, attempts and reasons. Drafts stay unreviewed.
- `review_dataset.py`: `EDIT` for question, reference answer and unit ids; gold locations derived from the indexed course
  (`--course-id`); off-material cases hold no units or locations; backup before the first change; `REVIEWED`, `SKIP`, `QUIT` kept.
- Human answer review sample from the profile: 20 for smoke30 (unchanged), 30 for final100 (9/6/5/5/5).
- RAGAS means carry a deterministic 95% bootstrap interval (seed 0, 1000 resamples) and valid/failed counts, overall and per category.
  A failed score is never a zero.
- `course_benchmark.finality()` is the single decision of the run result and the reviewed result.

Checks (Python 3.11 scratch environment, disposable PostgreSQL through `pgserver`, fake models):

- `pytest tests/test_course_benchmark.py tests/test_review_dataset.py tests/test_pilot_ragas.py tests/test_ragas_adapter.py tests/test_rag_eval.py`:
  41 passed, 1 skipped (`test_ragas_adapter.py`: the `ragas` package is not installed here).
- `ruff check` on the six changed Python files: passed.
- **Not run:** the full backend suite, the `ragas` package itself, any real model. **No benchmark result exists**: no course was
  drafted, reviewed, frozen or evaluated with either profile. `docs/track-d-release.md` still describes the 30-case commands only.

## Live course evaluation workflow (2026-10-11, uncommitted)

Upload → ask the tutor normally → select completed answers → optionally annotate → generate a downloadable system-evaluation report. The dataset evaluation,
`eval/run_all.py` and its command line are unchanged.

- Migration `0016_live_evaluation.sql`: `answers.latency_ms`, `evaluation_sessions`, `evaluation_items`, `evaluation_reports`. `schema.sql` regenerated with `pg_dump` (122 added lines, none removed).
- `backend/app/evaluation.py`: sessions, candidate answers, add / remove / ask / explicit rerun, annotation validation (evidence must be a source of the same course and fit its kind),
  snapshot and freeze at the first report, report generation in a thread with progress in `evaluation_reports`, stale `running` reports failed at startup.
- `backend/app/main.py`: 12 routes under `/courses/{id}/evaluation/...` and `/evaluation/...`; ownership through `auth.OWNED_PATHS`; report files are downloadable with the access cookie.
  `tutor.chat_turn` stores the wall time of the turn in `answers.latency_ms`.
- `eval/live_report.py`: diagnostic and formal scoring from frozen snapshots with `rag_eval.ragas / label_claims / score_answer / STATS`, the finality gate `integrity()`, Markdown, CSV, charts and ZIP
  through `eval/report.py`. Small changes for reuse: `report.model_checks` and `report.verdict` (extracted from `report.integrity`, same checks in the same order),
  `report.charts / provenance_row / thresholds_of` accept no simulation, `rag_eval.ragas(precision_without_gold=...)` (default off), `common.provenance(manifest=...)` (default: the gold manifest).
- Frontend: `Evaluation.tsx` (route `/evaluation`, "System evaluation" in the navigation), region drawing in `PdfView` (`onRegion`, `bbox.dragToBbox`), API client types and calls.
- Integrity: diagnostic never reads an annotation and is always `FINAL: NO`; formal is refused until every question is annotated and is `FINAL: YES` only when every check holds;
  missing judge, missing latency and missing simulation give "n/a" / "not included", never a value; every report is a new directory.

### Checks (2026-10-11; Python 3.11 scratch environment, disposable PostgreSQL 16 + pgvector in a local container, stand-in models only)

- `python -m py_compile` on `backend/app/{evaluation,main,tutor,auth}.py` and `eval/{live_report,report,rag_eval,common}.py`: passed. `import app.main` passed and lists the 12 evaluation routes.
- `python eval/live_report.py --self-check`: passed (rules listed in SPEC §13). `python eval/report.py --self-check`: still passes after the refactor.
- Fresh database: all 14 migrations applied; `backend/tests/schema_check.sql` printed `schema_check passed`; the regenerated `schema.sql` equals a fresh dump under the snapshot test's normalisation.
- Fake-provider report generation through the HTTP API (scratch script, not in the repository; bundled synthetic course, 3 questions): chat answer listed as a candidate with a latency; add, ask in session,
  explicit rerun; formal refused while unannotated (409); diagnostic report `FINAL: NO` with gold metrics `null`, personalization "not included" (no saved simulation), ZIP and JSON downloaded, path traversal 404;
  session frozen (ask and remove 409); annotation rejected for another course's source, a timestamp on a PDF and a review without a name (422); formal report `FINAL: NO` with failed checks
  `real_models`, `calibrated_thresholds`, `clean_commit` only; two distinct run directories; another user gets 404 for the session and the files.
- Frontend: `npm run typecheck` passed, `npm run build` passed, `vitest run src/bbox.test.ts` 6 passed.
- **Not run:** the backend and frontend test suites, Ruff, any real model, and the page in a browser (the annotator, region drawing and the download links were not exercised by hand). No pytest file was added for the new module.

## System-evaluation report pipeline (2026-10-10, uncommitted)

`python eval/run_all.py --provider real --output eval/results/<run-name>` now runs calibration, the heldout RAG evaluation and the simulated
students, then writes the report-ready set into that run directory: `system_evaluation.json`, `system_evaluation.md`, `rag_question_results.csv`,
`rag_summary.csv`, `personalization_results.csv`, `charts/{rag_metrics,retrieval_ablation,refusal,mastery_gain,repetition_rate}.svg`.

- New `eval/report.py`: exports, plain-SVG charts (no plotting dependency), the Markdown report and the finality gate `integrity()`. Scores are not
  recomputed differently: it uses `rag_eval.STATS`, `common.with_ci` and the simulate summary. New numbers are only per-category aggregates of every
  metric (refusal rate and accuracy per category) and the mastery gain per session (`simulate.policy_summary` → `gain_by_session`).
- `eval/run_all.py`: `--output` (alias `--out`), one directory per run, refusal of a directory that holds files, `--limit` for smoke runs, the report step.
- `eval/common.prior_heldout` also looks in sibling run directories, so "changed after heldout was seen" still works with per-run directories.
- `FINAL: YES` needs: real provider, independent judge, no provisional threshold, manifest hashes re-checked, human-reviewed claim labels, a manifest
  that declares `"synthetic": false`, the complete heldout split and a clean commit. With the bundled synthetic gold course the answer is always `FINAL: NO`.

### Checks (2026-10-10, system Python 3.14 with numpy only; no database, no model)

- `python -m py_compile eval/report.py eval/run_all.py eval/simulate.py eval/common.py`: passed.
- `python eval/report.py --self-check`: passed. It builds 14 dev questions x 4 modes with invented answers and 6 simulated-shape students x 3 policies, writes all
  ten files to a scratch directory, re-reads the JSON, the three CSV files and the five SVG files, and asserts `FINAL: NO`, the refusal to overwrite, the
  refusal to mix fake and real payloads, and that a real provider alone is not final on the bundled data. Three charts were rendered and looked at.
- **Not run:** `eval/run_all.py` end to end (this environment has no `psycopg`/`pydantic`), `backend/tests/test_slice5_demo.py` (it now also exercises the
  report step through `run_all.run_all`), Ruff, and any real model. No evaluation result exists from this change.

## Track D release update — 2026-10-10

The visualizer commit `c9b33d5` is integrated. Learner-aware tutoring, brief/deep response modes, independent course readiness flags, study-goal editing, and evaluation-only real RAGAS adapters are implemented. The real-course benchmark (profiles `smoke30` and `final100`) supports drafting with bounded recovery, mandatory human-labelled freezing, source-hash checks, and a separate human answer review (20 or 30 answers); no real-model benchmark result exists. Simulation reports actual served counts and bank exhaustion. Existing learner, verification, assessment and visual pipelines are retained.

Linux CI at code commit `31b8ad1` passes **809 backend tests**, including the numerical sandbox, deployment process checks, schema, assessment, ingestion queue, learner, grounding and actual RAGAS adapter regressions; frontend typecheck, **71 tests** and production build pass. [CI result](https://github.com/arywk40-hue/Multimodal-2026/actions/runs/38055857898). Tests use disposable PostgreSQL and fake model providers, not GPU model downloads. The Mac run passes 800 tests with eight Linux-specific failures (numerical resource limits and `/proc` checks); the target Linux run passes all checks. These results establish integration and output shape, not real-model quality.

Still required on the GPU: one coherent PDF/PPTX/video course, exact-location browser checks, weak/strong explanation comparison, an actual generated visual, timing measurements, frozen real-course benchmark and human review, simulated-policy results, and the 3–10 minute YouTube demo. No measured quality or adaptive superiority is claimed. Provisional thresholds remain disclosed. Accounts, cloud hosting and distributed inference remain post-demo work. See [release runbook](docs/track-d-release.md) and [system design](docs/system-design.md). Earlier sections below are historical records and may describe older commit states.


**Implementation is complete (Slices 1–6). External validation and release readiness are pending.**
All remaining work (real models/tools, calibration, human labels, browser, deployment, demo, release criteria) is tracked in [`NEEDED.md`](NEEDED.md).

## Status
- **S1A** (foundation: DB, migrations, lifecycle, durable jobs, worker): **COMPLETE**.
- **Slice 1** (SPEC §14): implementation complete with fake backends; real-model demo **PENDING** (see Deferred validation).
- **Slice 2** (taxonomy): implementation **COMPLETE** (code + automated checks pass with deterministic fakes). Real-model validation **PENDING**.
- **Slice 3** (learner model, question bank, numeric sandbox, grading, selection, report, students/intake, micro-checks, Quiz + Report screens):
  implementation **COMPLETE** (code + all automated checks pass with deterministic fakes). Real-model validation **PENDING** (deferred, not a blocker).
- **Slice 4** (figures, PPTX, video, cross-modal links, serving, viewer): implementation **COMPLETE** (code + all automated checks pass with deterministic fakes). Real Docling/LibreOffice/Whisper/SceneDetect/VLM validation **PENDING** (deferred, not a blocker).
- **Slice 5** (calibration, RAG eval, simulated students, versioned results): implementation **COMPLETE** (code + all automated checks pass with deterministic fakes).
  **Real-model evaluation PENDING**: every result produced so far is from the fake provider and is marked `PENDING real-model evaluation` (`final: false`).
- **Slice 6** (dashboard + schedule + exam planning, flashcards, Hindi, taxonomy review, docs, final navigation, end-to-end demo test): implementation **COMPLETE**
  (code + all automated checks pass with deterministic fakes). **External validation PENDING** (real models/tools, Hindi quality, browser, demo video; list below).
- Git: `78978b4` "slice 6" is committed (slices 1–6, HEAD of `master`). The **Stack task** below is uncommitted on top of it (not committed, per instruction).
  `SPEC.md`, `PROGRESS.md`, `NEEDED.md` are no longer gitignored.
- **Enriched tutor** (query categories, knowledge-enriched chat answers, Markdown + LaTeX, course diagrams; strict path kept): implemented and tested with fakes, uncommitted; then hardened (verified general knowledge, strict fallback on classification failure, LaTeX-safe JSON, generic exact-term protection, `tutor_answer.v2`). Real-model and browser validation **PENDING** (NEEDED I6, D4, L5).
- **Tutor lessons** (typed lesson model for enriched answers: optional parts, claim-level verification under section-level prose, post-verification repair, typed math blocks with KaTeX validation, diagram walkthroughs; SPEC §8.2): implemented and tested with fakes, uncommitted. Real-model and browser validation **PENDING** (NEEDED I6, D4, K5, L5, P20–P24).
- **Voice input for tutor chat** (2026-10-09, SPEC §10.7): implemented, uncommitted. Static checks only (compile, import, Ruff, typecheck, build, migration applied to an empty database). **No test was added or run, no microphone, browser or Whisper model was used**; that validation is PENDING (NEEDED L6, C5, M7).
- **Interactive visuals in chat** (2026-10-10, SPEC §8.3): implemented, uncommitted. Static checks only (compile, import, Ruff, typecheck, build, migrations applied in order to an empty database, a self-check with synthetic drafts, one scratch run with a fake provider). **No test was added or run, no real model and no browser was used**; that validation is PENDING (NEEDED I7, D5, L7, M8, P26).
- **Inference optimization** (2026-10-09): **planned, not implemented.** The plan is in [`INFERENCE.md`](INFERENCE.md). No code changed and nothing was benchmarked for it; its only measured numbers come from `taxonomy-diagnostics-20261005_190017/`.
- **Stack task** (Ollama test stack, structured-output capability handling, smoke command, bge-m3 readiness, pinned Python + lock, provisional-threshold default off): implemented and tested with fakes. **No real model was run**; real-stack validation is PENDING (`NEEDED.md`).

## Interactive visuals in chat (2026-10-10, uncommitted)

- What it does: after a chat answer is shown, the client asks for one optional interactive visual of that answer. The generator fills a typed specification for one of 13 approved components (or answers "none" / "static image only"); code validates it; a second model checks it against the answer's verified claims; the frontend renders it with a fixed component set. The static image path stays as a fallback only.
- Components: `labelled_diagram`, `flowchart`, `state_diagram`, `comparison_table`, `timeline`, `plot`, `truth_table`, `graph` (also circuits), `slider_demo`, `step_simulation` (play/pause), `toggle_comparison`, `expandable`, `source_figure`.
- Files:
  - new `backend/app/visuals.py` (limits, text and id checks, the expression compiler and evaluator, `build`, `as_text`, `create`, self-check), `backend/app/migrations/0010_interactive_visuals.sql` (`answer_visuals`, `verifications.target_kind = 'interactive_visual'`), `backend/app/prompts/interactive_visual.v1.txt`, `backend/app/prompts/verify_visual.v1.txt`, `frontend/src/visualSpec.ts` (browser-side validation, fixed expression interpreter), `frontend/src/InteractiveVisual.tsx` (the renderer);
  - `backend/app/models.py`: `DraftVisual` and its parts, `VisualVerdict`, `VisualSpec`, `VisualOut`, `Answer.interactive_visuals`; `backend/app/main.py`: `POST /answers/{id}/interactive-visual`, the flag on the chat answer; `backend/app/config.py`: `INTERACTIVE_VISUALS`, the two prompt names; `backend/app/registry.py`, `backend/app/structured.py`: the two prompts and their schemas (both pass the strict structured-output audit);
  - `backend/app/schema.sql` regenerated with `pg_dump` from a migrated empty database (the diff is `answer_visuals` and the changed CHECK only); `backend/tests/test_structured.py`: a sample for each new prompt, so the existing prompt/schema consistency tests still describe every prompt (not run);
  - `frontend/src/Chat.tsx` (`AnswerVisual`: request after render, static fallback only for `static_fallback`), `frontend/src/api.ts`, `frontend/src/styles.css`; `.env.example`, `.env.gpu.example` (`PROMPT_VERSIONS`, `INTERACTIVE_VISUALS`); `SPEC.md` §8.3, `README.md`, `NEEDED.md`, `docs/gpu-deployment.md`.
- Security boundary: the model output is data only. Closed Pydantic contract (extra properties and unknown types are invalid output); limits on every count, length, number and the total size; text with a tag, a script scheme or a URL is rejected; expressions are parsed (never executed) into a tree of approved operators that the server evaluates and the browser evaluates with a fixed interpreter (no `eval`, no `Function`); truth tables and plot ranges are computed by code; formulas go through KaTeX with `trust` off; the browser re-validates the whole spec and renders only through the approved component map, with text nodes, fixed class names, native controls, local state only and an error boundary. A visual that fails anywhere is not shown, or shown as its plain text version.
- Grounding: built only from shown `source` claims and `outside` claims that passed the enrichment check; `claim_ids` index `Answer.claims`; course-backed elements keep their citation chips, general knowledge is tagged and uncited; a trusted course figure is chosen by id from the answer's cited figure units and built into a `Citation` by code. One `verifications` row per checked visual; shown only when `supported` at `VERIFY_MIN_LEVEL`.
- Isolation: `visuals.py` writes `answer_visuals`, `model_runs` and `verifications`. No learner event, attempt, question or assessment is written or read; chat (`tutor.py`, `grounding.py`), retrieval and assessment code are unchanged.

### Checks (2026-10-10, this environment: a scratch Python 3.11 venv with the light dependencies only, PostgreSQL via pgserver, Node, no real model, no browser)

- `python -m compileall` on the changed backend modules: ok. `import app.main, app.visuals`: ok. `ruff check` on the changed backend files: clean.
- `python -m app.structured`: `interactive_visual` (`DraftVisual`) and `verify_visual` (`VisualVerdict`) are both `strict`.
- `python -m app.visuals`: 13 synthetic drafts build, 14 malformed ones are rejected.
- Migrations 1-10 apply in order to an empty database (`db.migrate` on pgserver); `schema.sql` regenerated from that database.
- Scratch run with a fake chat provider (script not in the repository): `visuals.create` returns and stores `ready` (verification level 3), `failed` for an unsupported verdict and for markup in a title, `none`, `static_fallback`; invalid JSON and an unknown component are not stored; a second call returns the stored row; no `learner_events` row is written.
- Frontend: `tsc -b` ok, `npm run build` ok.
- Not run: `pytest`, `vitest`, any real model, any browser.

### Limits and honest notes

- Nothing here has run against a real model or in a browser. Whether qwen3 fills the specification usefully, how often it answers "none", and how reliable the verifier's judgement of a visual is are unknown (NEEDED I7, D5).
- Identical question, claims and figures reuse the stored generator run (SPEC §2.1 reuse), so two answers with the same claims get the same draft.
- Each answered chat question now costs up to two more model calls after the answer is shown (P26).
- The visual is English also for a Hindi answer; the graph layout is a fixed ring; `source_figure` lists parts beside the image, it does not draw regions on it.
- A browser reload does not restore earlier chat turns, so a stored visual is re-served only when the same answer is requested again.

## Voice input for tutor chat (2026-10-09, uncommitted)

- What it does: *Speak* above the chat composer records a question (start, pause/resume, stop, re-record, cancel, playback), uploads it, a durable `transcribe_voice` job transcribes it with the configured faster-whisper model (`auto`, `en` or `hi`), and the transcript is appended to the normal chat input for editing. Nothing is sent until the learner presses Ask. Typed chat is unchanged.
- Files:
  - new `backend/app/voice.py` (upload checks, storage, pending/retry/close, job handler), `backend/app/migrations/0009_voice_transcription.sql`, `frontend/src/VoiceInput.tsx`;
  - `backend/app/ingest/media.py`: `WhisperTranscriber.transcribe(path, language=None, progress=None)` (video ingestion calls it as before) and `probe_audio` (duration from packets when the container has none);
  - `backend/app/main.py`: the six `/voice/...` routes, `ChatRequest.voice_transcription_id`, temp sweep at startup; `backend/app/tutor.py`: stores that id on the user message; `backend/app/worker.py`: registers the handler; `backend/app/config.py`: `VOICE_MAX_SECONDS`, `VOICE_MAX_MB`, `VOICE_DELETE_AUDIO`;
  - `backend/app/courses.py`, `backend/app/jobs.py`: `transcribe_voice` jobs are kept out of the course job list, the course busy checks and the dead-job course consequences (no change for the five pipeline kinds);
  - `backend/app/schema.sql` regenerated; `frontend/src/api.ts`, `frontend/src/Chat.tsx`, `frontend/src/styles.css`; `.env.example`, `.env.gpu.example`; `SPEC.md`, `README.md`, `NEEDED.md`.
- Routes: `GET /voice/config`, `POST /voice/transcriptions`, `GET /voice/transcriptions/pending`, `GET /voice/transcriptions/{id}`, `POST /voice/transcriptions/{id}/retry`, `DELETE /voice/transcriptions/{id}`; `POST /chat` accepts an optional `voice_transcription_id`.
- Checks run (this environment, a scratch virtualenv with the light dependencies; no model package installed):
  - `python -m py_compile` on the eight changed backend modules: ok; importing them, `app.main` included: ok, the six voice routes are registered;
  - `ruff check` on those eight files: `All checks passed!`;
  - `npm run typecheck`: clean; `npm run build`: ok (the existing chunk-size warning only);
  - migration: `db.load_migrations()` lists 1..9 in order; `db.migrate()` on an empty PostgreSQL (pgserver wheel, pgvector) applied `[1..9]` and `migrations_current` is true; `schema.sql` regenerated from that database (the diff to the old snapshot is the new table, column, constraints and the widened `jobs_kind_check`);
  - on that database, without a model or an audio file: one active job per student and course, the voice job is absent from `courses.active_jobs` and `CourseOut.jobs`, the chat-message provenance insert, retry of a dead job, cancel frees the dedupe key.
- Not run, on purpose (task instruction): the test suite (no test added, changed or run), any real model, `ffprobe`, a browser, a microphone.
- Known gaps in the existing tests, not touched: `tests/fakes.py`'s transcriber takes `path` only, so a future voice test needs a fake that accepts `language` and `progress`; `tests/test_schema.py` should pass with the regenerated snapshot but was not run.
- Decisions:
  - always a job, never an in-request transcription: the API process does not load Whisper, and a slow CPU transcription cannot time out a request;
  - a transcription's state is its job's state (no second status column to keep in step);
  - stop leads to a review step with playback, then *Transcribe*: a bad take costs no transcription;
  - the same `Transcriber` as video, so words are joined with spaces (word timestamps are computed and discarded);
  - routes take ids without ownership checks, like every other route (no auth, SPEC §15).

## Device policy (2026-10-06, uncommitted)

- Optional per-role device placement; a profile that sets no device behaves as before.
- Application code:
  - New `app/devices.py`: physical to process-visible device translation, nvidia-smi memory, the per-role assignment text and `violations()`. `python -m app.devices` prints the assignment.
  - `ModelSpec` has `device` (`cpu` or `cuda:N`, N physical), `base_url` (a role's own Ollama) and `compute_type` (ASR). All default to unset.
  - `OllamaChat` sends a role with `base_url` to that endpoint. The embedder, the reranker, Whisper and Docling are loaded with the role's device when it is set. A GPU that the process cannot see is an error.
  - The API and the worker log the assignment at start.
  - `app.smoke`: `--only`, nvidia-smi memory before and after every check, and the placement proof for each role that has a device (see `docs/development.md`). Results are printed as each check finishes.
- Tests: `tests/test_devices.py`. The smoke placement tests use a rig that stands in for two GPUs, two Ollama endpoints and nvidia-smi.
- No real model, GPU or Ollama was used. The library arguments (`devices=` in FlagEmbedding 1.4.2, `device`/`device_index`/`compute_type` in faster-whisper 1.2.1, `PdfFormatOption().pipeline_options.accelerator_options.device` in Docling 2.131.0) were read from the locked wheels, not executed.

## Taxonomy build failure fix (2026-10-05, uncommitted)

Evidence: `taxonomy-diagnostics-20261005_190017/` (real stack: qwen3:4b gen, gemma3:4b verify, bge-m3 embed, Ollama).

- **Failure:** build job 2 (course 1, taxonomy version 1) failed at prerequisite verification. Attempt 1 completed extract (8 runs), canonicalize, group_topics and propose_prereqs (11 runs). It then ran 8 `verify_prereqs` batches ok. The 9th failed: `LLMError: Ollama /api/chat returned 500: prediction aborted, token repeat limit reached` (model_runs 87, gemma3:4b, ~20 s). Attempts 2–5 reused the gen runs, re-embedded, re-ran the same 8 verifier batches (`fresh=True`) and failed on the same 9th batch (runs 101, 115, 129, 143). The job used `JOB_MAX_ATTEMPTS=5`, then died. The version stayed `building` with no concepts written; course 1 is `failed`.
- **Root cause:** Ollama aborts a generation when the model emits the same token repeatedly ("token repeat limit"). This is a degenerate model output. `OllamaChat` raised it as a transport `LLMError`. `_verify` fails closed only on `InvalidOutput`, so the error killed the attempt. The call is deterministic (temperature 0, seed 0), so every retry hit it again.
- **Fix:**
  - `llm.DegenerateOutput(InvalidOutput)` is raised for that Ollama error. `structured_call` records it as `invalid_output` and does not resend it. The batch is rejected (`verifier_invalid: ...`), a version warning names the batch, and the build continues. Gen steps already fall back on `InvalidOutput`.
  - `Models.complete(..., fresh=True, resume=True, job_id=...)` reuses an `ok` run of the same job only. `_verify` uses it, so a retried attempt does not repeat finished verifier batches and never replays another job's check.
  - LLM error messages name the role, model, prompt and prompt version. A failure that escapes a taxonomy step raises `TaxonomyError("taxonomy stage '<step>' failed: ...")` (verification includes `batch i/n`).
- Unchanged: one fenced write transaction (no partial version), the active version keeps serving when a rebuild dies, real transport failures still fail and retry the job.
- Tests: `test_taxonomy.py::test_looping_verifier_batch_fails_closed_and_the_build_completes`, `::test_dead_build_retry_keeps_finished_work_and_names_the_failing_stage`, `test_ollama.py::test_token_repeat_abort_is_invalid_output_naming_role_model_and_prompt`. All three fail on the previous code.
- Checks (pgserver PostgreSQL 16.2 + pgvector 0.6.2, minimal venv without torch/docling/FlagEmbedding/faster-whisper): focused 3 passed; `pytest` (whole backend) = **694 passed** in 451 s (0 failed, 0 skipped); `ruff check .` -> `All checks passed!`.
- Not validated: the real build after the fix (NEEDED F4).

## Tutor lessons (2026-10-03, uncommitted)

Problem: enriched answers were shown as small heading-plus-sentence blocks (one box per verified claim), did not teach a beginner coherently, never explained a course figure, and formulas were Markdown `$...$` written by the model, sometimes malformed. SPEC §8.2, §4, §11.2, §13. Everything is tested with the deterministic fakes; no real model was run and no browser was used.

- **Contracts** (`models.py`): `DraftLesson` (13 optional parts in reading order: direct answer, prerequisite bridge, intuition, core explanation, working steps, examples, equations, diagram walkthroughs, comparisons, limitations, common confusions, exam summary, next topics) with `DraftPoint`, `DraftMath`, `DraftDiagram`; repair outputs `RepairedLesson`, `RepairedMath`; API `Answer.lesson` = `Lesson` → `LessonSection` → `LessonBlock` / `MathBlock` / `DiagramWalkthrough`. A lesson holds no prose of its own: everything points at `Answer.claims`, which stays the flat list of shown claims. `Claim.section` is now the lesson part (was a free heading).
- **Claim-level inside, section-level outside** (`grounding._flatten`, `_lesson`): every point, equation and walkthrough is one claim; course-claim verification, the enrichment check, dispositions, the final category and the refusal rules run unchanged on them. Consecutive shown claims of one provenance in a part form one block, rendered as one paragraph. Parts with nothing shown are absent; nothing is added.
- **Provenance**: `source` blocks = verified course claims with their citations; `outside` blocks = claims that passed the enrichment check, uncited, in their own labelled box. Learner exposure, the micro-check, history, assessment and strict evaluation read what they read before (cited units / `source` claims); none reads the lesson.
- **Post-verification repair** (`grounding._repair`, prompt `repair_lesson.v1`): a prose part that lost a claim is reworded by one recorded `gen` run that sees only the accepted claims of the damaged parts. One text per accepted claim; a changed text must keep the claim's numbers and LaTeX tokens and carry no passage label, and is verified again (course claim against its own supporting units, general knowledge through the enrichment check; `verifications.generator_run_id` = the repair run). Accepted rewordings are stored in `answer_claims.shown_text` next to the generated `text`; anything unusable keeps the accepted claim as written. `answers.repair_run_id` / `Lesson.repair_run_id` record the run.
- **Typed math blocks** (`grounding._settle_math`, `app/mathcheck.py`, prompt `repair_equation.v1`): raw LaTeX, plain-language explanation, symbol definitions, inline/display mode. `llm._json_text` now also protects the whole string of a `"latex"` / `"symbol"` field (`\nabla`, `\theta`, `\frac` with single backslashes). KaTeX (the frontend's package, run through `node`, new setting `KATEX_DIR`) validates before verification; an invalid formula gets one isolated repair run; still invalid = `latex: null` and the explanation is the claim. No node or package = `unchecked`, validated by the browser. The verifier sees the final formula.
- **Diagram walkthroughs** (`grounding._figures`, `_flatten`): the generator is offered the figure units of the retrieved set that have a stored image, each with its description and the course text of the same page / slide / segment, and may return components, flow and a takeaway for a listed id. Unlisted id, no component, no takeaway or a word-for-word copy of the description = dropped. A kept walkthrough is a `source` claim citing the figure and that text, verified like any course claim, and is never offered as general knowledge.
- **Prompts**: `tutor_answer.v3` (pinned; v1, v2 kept on disk), `repair_lesson.v1`, `repair_equation.v1`. `PROMPT_NAMES` + the two new names: an existing `.env` must set `"tutor_answer":3,"repair_lesson":1,"repair_equation":1` in `PROMPT_VERSIONS` (`.env.example` updated).
- **Schema**: migration `0007_tutor_lesson.sql` (`answers.lesson`, `answers.repair_run_id`, `answer_claims.shown_text` + CHECK); `schema.sql` regenerated; `schema_check.sql` extended.
- **Frontend**: `Lesson.tsx` (`LessonView`, `MathView`, walkthrough beside its figure, `Chip` and `Diagram` moved here), `answerView.ts` (`SECTION_LABELS`, `prose`, `otherDiagrams`), `api.ts` types, styles. Math blocks are rendered with `katex` directly (`throwOnError`, `trust` off) and fall back to the explanation. Strict answers keep the previous four-block view. No new dependency.
- **Unchanged on purpose**: query classification, strict / enriched policies, the verification prompts and rules, course isolation, assessment grounding, `answer.v1` and the strict path (`rag_eval`, `calibrate`).
- **Behaviour changes to know**: `Claim.section` values; `tutor_answer` output schema (`DraftLesson`); a formula inside a point's text is no longer asked for (still rendered if a model writes one); a chat turn may make extra `gen` / `verify` calls (equation repair, lesson repair and its re-check).
- **Docs**: SPEC §1, §2.2, §3.5, §4, §8.1, §8.2 (new), §11, §13; README (intro, prerequisites, `KATEX_DIR`, first use, troubleshooting); NEEDED (header, B3, D1/D2 tables, D4, I6, K5, L5, P20–P24, Q).

### Checks (2026-10-03, this environment: Python 3.11 venv with the light dependencies only, PostgreSQL 16 + pgvector via pgserver, Node 24.18, fakes)
- Backend `pytest` (whole suite, run on the final code) = **691 passed, 0 failed, 0 skipped** (7 min 52 s), including `schema_check.sql`, the schema snapshot and the migration list with `0007`. 644 before. New: `tests/test_tutor_lesson.py` (37 cases: lesson structure, narrow answers, optional parts, prompt rules, repair and 8 unusable-repair cases, LaTeX round trip, equation repair and fallback, real KaTeX, walkthroughs, isolation); `test_structured.py` covers `DraftLesson`, `RepairedLesson`, `RepairedMath`. Existing expectations changed only where the contract changed: `Claim.section` values and the `DraftLesson` schema name in `test_tutor_enrichment.py` / `test_grounding.py` (its two answer-structure tests moved to the new file), the migration list, and the structured-output samples. `test_real_katex_decides_what_is_valid` runs only with node and `frontend/node_modules/katex` (present here, so it ran).
- `ruff check . ../eval`: All checks passed. `python -m app.learner`: self-check passed. `python eval/gold/build.py verify`: ok (no gold or heldout file touched). `python -m app.structured`: `tutor_answer` / `DraftLesson`, `repair_lesson`, `repair_equation` are `strict`. `python -m app.mathcheck` with real KaTeX: `\frac{a}{b}` ok, `\frac{a}{` invalid.
- Frontend: `npm run typecheck` clean, `npm test` **68 passed** (59 before; 10 files; new `lessonView.test.tsx`, 9), `npm run build` ok (chunk-size warning only).
- Mutation checks (each applied, the lesson tests run, file restored and diffed), each fails at least one test. Backend: repair accepted without the re-check; a walkthrough allowed to become general knowledge; the `latex` field not protected in JSON; the description-copy guard removed; the repair shown dropped claims; the number guard removed; invalid LaTeX kept instead of the fallback; an unlisted figure id accepted. Frontend: KaTeX errors not thrown (no fallback); KaTeX `trust` on; additional knowledge not boxed; the explanation rendered as HTML.
- Not run: any real model, Ollama, a browser. `.env` does not exist in this checkout, so no local configuration was changed.

### Pending real-model validation (not blockers for this change; NEEDED I6, D4, K5, L5, P20–P24)
- Whether `tutor_answer.v3` makes qwen3 teach a beginner coherently, keep narrow answers short, leave unused parts empty and keep formulas out of point texts. The tests prove the contract and the plumbing, not what a model writes.
- Whether the strict `DraftLesson` schema (the largest in the app) is accepted by the installed Ollama and decoded in time (D1).
- Repair quality: meaning preserved, coherence restored, how often code or the re-check rejects a rewording.
- Real LaTeX: fallback rate, repair success rate, multi-line formulas with single backslashes.
- Walkthrough quality on real figures and real VLM descriptions; relevance of the same-page context.
- Browser rendering of lessons, math blocks and walkthroughs (no browser here); Hindi lessons (typed fields stay English).
- Latency of the extra calls.

## Enriched tutor: verification and hardening (2026-10-03, uncommitted)

Five gaps of the enriched tutor below were closed. SPEC §7.1, §8.1, §11.2, §13. Everything is tested with the deterministic fakes; no real model was installed or run.

- **Enriched-claim verification** (`grounding._check_enrichment`, prompt `verify_enrichment.v1` → `FactVerdicts`): every general-knowledge block (proposed `outside`, or a `source` block the course check did not support) goes through a separate, fresh `verify` call. Only a block with exactly one `supported` verdict from a run at or above `VERIFY_MIN_LEVEL` is shown. `contradicted`, `unsupported`, missing, duplicated or unknown verdicts, invalid JSON and a failed or timed-out call drop it; the course blocks are still shown. Stored: `answer_claims.enrichment_verdict`, `answer_claims.enrichment_verification_id` → `verifications` (`target_kind='enriched_claims'`, run ids, `level`); a CHECK forbids showing a claim whose enrichment verdict is not `supported`. API: `Claim.verification_level`. Enriched claims stay uncited and in their own box, which now says "checked by a second model (verification level N)". An `outside` block that repeats a shown block word for word is dropped before the check.
- **Isolation, now tested end to end:** a verified general-knowledge answer changes no row in `questions`, `question_sources`, `question_concepts`, `misconceptions`, `assessments`, `attempts`, `learner_events`, `student_concepts`, `content_units`, `unit_concepts`; with both kinds in one answer, passive exposure and the micro-check use the cited concepts only; the bank build and `rag_eval.run_question` make no classification or enrichment call and store no category.
- **Fail-safe classification** (`retrieval.search`): a `classify_query` call that times out, fails, returns invalid JSON or a class outside the schema makes the retrieval strict: no category, no protected units, the yes/no sufficiency check, `evidence.classification='failed'`. The answer is then course-only (§8) and an uncovered question is refused. Behaviour change: before, such a failure was a 503 for the whole chat request.
- **LaTeX** (`llm._json_text`): backslashes are made safe once, before JSON parsing, instead of repaired afterwards. Inside `$...$` a single backslash before exactly a LaTeX command name starting with `b f n r t` is doubled (`\nabla`, `\neq`, `\nu`, `\theta`, `\rho`, `\frac`, `\beta`); a `\n` before anything else stays a line break; text outside math is not touched; prices (`$5`) are not math. `grounding.fix_latex` (control-character replacement on parsed text) was removed. Frontend `Markdown.tsx` rewrites nothing, shows unparsable math as source text (`.katex-error`) and falls back to plain text if rendering throws; raw HTML and Markdown images stay blocked.
- **Generic exact-term protection** (`retrieval._exact_units`, `norm`): next to taxonomy names and aliases, strong evidence is now also an exact FTS phrase of the query (quoted, or 2–5 words between content words), a heading line (short, on at most 3 units) and a source title. Matching is normalised (NFKC, case, punctuation, spacing). No subject, concept or topic is named in code; stop words come from PostgreSQL's `english` dictionary. Every lookup uses the shared eligibility filter, so retired, unready, out-of-scope and other-course units are never protected. `retrievals.evidence.exact_terms` records the matched terms.
- **Answer quality** (`tutor_answer.v2`, pinned by `config.DEFAULT_PROMPT_VERSIONS`; v1 kept on disk): depth follows the question, sections only when they help, no fixed number of blocks, sections or bullets, complete explanations, no filler, `outside` blocks never restate `source` blocks, display equations on their own lines, the dollar sign only for mathematics.
- **Config / schema:** `PROMPT_NAMES` + `verify_enrichment`; an existing `.env` must add `"verify_enrichment":1` and set `"tutor_answer":2` in `PROMPT_VERSIONS` (`.env.example` updated). Migration `0006_enrichment_verification.sql`; `schema.sql` regenerated; `schema_check.sql` extended.
- **Docs:** SPEC §2.2, §3.5, §4, §7.1, §8.1, §11, §13, §15; NEEDED (D2/D3 tables, D4, I6, P15–P18); README; `docs/demo.md`.

### Checks (2026-10-03, same environment as below: Python 3.11 venv, PostgreSQL 16 + pgvector via pgserver, fakes)
- Backend `pytest` (whole suite, run on the final code) = **644 passed, 0 failed, 0 skipped** (6 min 26 s), including `schema_check.sql`, the schema snapshot and the migration list with `0006`. 620 before; +24: `tests/test_tutor_enrichment.py` 9 → 21 functions (27 cases with parameters), `test_structured.py` covers `verify_enrichment`. Existing expectations changed only for the migration list and the removed `fix_latex`.
- `ruff check . ../eval`: All checks passed. `python -m app.learner`: self-check passed. `python eval/gold/build.py verify`: ok. `python -m app.structured`: `verify_enrichment` / `FactVerdicts` is `strict`.
- Frontend: `npm run typecheck` clean, `npm test` **59 passed** (55 before; 9 files), `npm run build` ok (chunk-size warning only).
- Mutation checks (each applied, `test_tutor_enrichment.py` run, file restored), each fails at least one test: enrichment shown without a `supported` verdict; strict fallback keeping protected units; classification failure mapped to `course_related`; the LaTeX pass removed; the phrase lookup without the eligibility filter.

### Pending real-model validation (not blockers for this change; NEEDED I6, D4, K5, L5)
- `verify_enrichment.v1`: how often a wrong general-knowledge block passes and a correct one is dropped (the fake confirms everything unless a test says otherwise).
- `classify_query.v1` accuracy, and how often the classification fails on the real stack.
- `tutor_answer.v2`: depth, padding, repetition between course and additional blocks, completeness. The tests prove the prompt text and the plumbing, not what a model writes.
- LaTeX as qwen3 actually emits it (single or doubled backslashes under strict decoding, commands outside `$...$`).
- Exact-term protection on a real course: wrong protections from common phrases, missed single words.
- Browser rendering (KaTeX fonts, error display, fallback block) and Hindi translation of enriched blocks.
- Latency of the extra verifier calls.

## Enriched tutor (2026-10-03, uncommitted)

Superseded in part by "Enriched tutor: verification and hardening" above: `grounding.fix_latex` is gone and `\n...` commands are handled; general-knowledge blocks are verified; exact-term protection is wider; the tutor prompt is v2; the check counts below are the earlier ones.

Goal: the tutor was strictly source-limited (refuse unless the passages answer the question). It is now course-grounded and knowledge-enriched for chat, with the strict path kept for evaluation and available for chat by a flag. SPEC §7.1, §8.1.

- **Categories** (`retrieval.search(..., enrich=True)`): `course_supported | course_mentioned | course_related | off_topic`. One `verify` run (`classify_query.v1` → `QueryClass {coverage: full|brief|none, related}`) replaces the yes/no sufficiency check; code maps it, keeps the reranker gate, and never lets exact-term evidence be "no coverage". Stored: `retrievals.category`, `retrievals.evidence`, `answers.category`.
- **Retrieval**: concepts whose name or alias occurs in the query seed the graph expansion and bring their units of every role and modality (across pages, slides, video); units that state such a name stay in the final 8 at any rerank score (`STRONG_KEEP` 4). No subject-specific word list: names come from the course taxonomy.
- **Answer policy** (`grounding.answer`, prompt `tutor_answer.v1`): supported = grounded teaching explanation; mentioned = course blocks first, then general knowledge; related = general knowledge only (no passage reaches the generator), labelled; off_topic = refused without generation. Blocks carry a `section` heading; text is Markdown + LaTeX (`$...$`, `$$...$$`).
- **Provenance**: source blocks pass the unchanged per-claim verification; everything else is an uncited `outside` claim; a `contradicted` block is now always dropped (also in the strict path with `ALLOW_OUTSIDE_KNOWLEDGE=true`: behaviour change, previously shown as outside); an answer with no supported block is downgraded to `course_related`. Learner exposure, micro-check and history still read cited units / `source` claims only: no code there changed.
- **Diagrams**: `Answer.diagrams` = figure units of the retrieved set with a stored image that are cited, strong, or share an accepted concept with a cited unit; built by code as `Citation`s.
- **LaTeX in JSON**: `llm._json_text` doubles invalid escapes (all prompts; valid JSON unchanged); `grounding.fix_latex` restores swallowed `\f`, `\b`, and `\t`, `\r` inside `$...$`. A swallowed `\n` is not repaired.
- **Config**: `TUTOR_ENRICHMENT` (default `true`); `PROMPT_NAMES` + `classify_query`, `tutor_answer` (an older `.env` must add both to `PROMPT_VERSIONS`; `.env.example` updated). `answer.v1`, `sufficiency.v1` and the strict path are untouched, so `rag_eval` / `calibrate` behave as before.
- **Migration** `0005_tutor_enrichment.sql` (`retrievals.category`, `retrievals.evidence`, `answers.category`, `answer_claims.section`); `schema.sql` regenerated; `schema_check.sql` extended.
- **Frontend**: `react-markdown` + `remark-math` + `rehype-katex` + `katex` (new dependencies); `Markdown.tsx` (raw HTML dropped, images not rendered, unsafe URLs filtered); `answerView.ts` (section grouping, one block per claim); Chat shows "From your course material", "Additional explanation", "Outside course scope", "Course diagrams and citations"; equations, tables and code scroll inside their own box.
- **Docs**: SPEC §3.5, §4, §7.1, §8, §8.1, §10.5, §11, §13, §15; README; NEEDED (D4, I6, K5, L5, P15–P19); `docs/demo.md`, `docs/evaluation.md` (scope note).

### Checks (2026-10-03, this environment: Python 3.11 venv with the light dependencies only, PostgreSQL 16 + pgvector 0.6.2 via pgserver, fakes)
- Backend `pytest` (whole suite) = **620 passed, 0 failed, 0 skipped** (6 min 41 s), including `schema_check.sql` and the schema snapshot. New: `tests/test_tutor_enrichment.py` (9); `test_structured.py` covers the two new prompts; `test_figures.py` checks the returned diagram. Existing expectations changed only for the migration list (`test_migrations.py`). The 9 enrichment tests and `test_grounding.py` / `test_figures.py` were re-run after the last one-line simplification; the whole suite was not.
- `ruff check . ../eval`: All checks passed. `python -m app.learner`: self-check passed. `python eval/gold/build.py verify`: ok. `python -m app.structured`: both new schemas `strict`.
- Frontend: `npm run typecheck` clean, `npm test` **55 passed** (50 before; `answerView.test.tsx` 5), `npm run build` ok (chunk-size warning; the bundle grew with KaTeX).
- Mutation checks (each applied, enrichment tests run, file restored): contradicted shown as outside, strong units not kept, strong-evidence upgrade removed, tutor always enriched: each fails one test. A fifth (citations allowed for `course_related`) failed nothing because the line was redundant; it was removed.

### Limits and honest notes
- **Nothing here ran against a real model.** The fake classifier is lexical; category quality, the two new prompts, answer structure, enrichment correctness and LaTeX output of qwen3 are unknown (NEEDED I6, D4).
- **No browser run** (none installed): the renderer is tested in node via `react-dom/server`; layout, KaTeX fonts, small-screen overflow, dark mode and diagram display are unverified (NEEDED L5).
- No metric covers the enriched path: evaluation is strict on purpose (`docs/evaluation.md`).
- General-knowledge blocks are verified by nothing; they are only labelled (P18). Enriched chat makes one more verifier call per question (P17).
- Exact-term protection covers taxonomy names and aliases only (P15). Diagrams need extracted figure units that reached the final set (P19).
- Hindi: `translate.v1` now receives Markdown blocks; guards unchanged and fail closed to English; untested beyond the existing fake tests (K5).
- `Citation.modality` has no value for equations, truth tables or circuits: such content is retrieved as the text, table or figure unit it was ingested as. No new modality was added.

## Ollama native chat (2026-10-02, uncommitted)

Problem (confirmed by hand): qwen3:4b works through Ollama's native API, but `/v1/chat/completions` ignores `/no_think`, spends the output budget on reasoning, returns empty content and caused taxonomy timeouts.
- `app/llm.py` `OllamaChat`: native `POST /api/chat`, `stream=false`, `options` (temperature, seed, `num_ctx`, `num_predict`). A call with a `response_format` sends the JSON schema (strict form) through `format` (`"json"` in JSON mode) and `think=false`. `/api/show` capabilities are read once per model: no `completion` or (for images) no `vision` fails the call; `think` is only sent when the model lists `thinking`; Ollama without `capabilities` skips the checks. Images go as native `images` (base64).
- Empty or reasoning-only `message.content` raises `LLMError` (recorded as an `error` run, not retried as invalid JSON). HTTP errors carry Ollama's message. Timeouts surface as `LLMError` as before.
- Config: `LLM_PROVIDER` (`ollama` default | `openai`), `LLM_NUM_CTX` (8192), `LLM_NUM_PREDICT` (4096), `LLM_TIMEOUT_SECONDS`; per role `<ROLE>__TIMEOUT_SECONDS`, `__NUM_CTX`, `__NUM_PREDICT` (`ModelSpec`, optional). The OpenAI-compatible path (`OpenAIChat`) is unchanged and used for `LLM_PROVIDER=openai`; per-role limits apply to Ollama only. `httpx` is now a direct dependency (already locked). `smoke` uses `make_chat`.
- Model-run reuse is untouched (`Models.complete` key = messages + params incl. `mode`): a retried build replays completed runs, only the timed-out call repeats. No taxonomy logic changed.
- Tests: `backend/tests/test_ollama.py` (15: native structured `format`, JSON mode, plain call, `think` only with capability, capability caching, unsupported completion / vision, reasoning-only and empty replies, HTTP error text, per-role limits, timeout then recovery, retry reuse, provider selection) against an `httpx.MockTransport`.
- Checks: `ruff check .` clean; backend suite 598 passed + `test_schema.py` 2 passed (needs `pg_dump`; run with pgserver's on PATH). **No real Ollama run**: live validation is NEEDED D1b.

## Course management fix (2026-10-02, uncommitted)

Problem: after `docker compose down -v` the frontend kept an old `courseId`; Upload showed "course not found" with no way to create or select a course.
- Backend: `GET /courses` (`courses.list_courses`, `CourseSummary {id, name, state}`, newest first; SPEC §11 table updated). No other API change; `POST /courses` and 404 `course not found` unchanged. No auto-created or hardcoded course.
- Frontend: `courseLogic.ts` (validated load/save of the saved id, `reconcile` against the server list, `isCourseGone` = 404), `CourseBar` (course picker, separate from `StudentBar`; student id and storage key untouched), `App` loads the list at start and drops a saved id the server no longer lists (with a notice), `Upload` shows loading / error+Retry / empty state ("No courses yet") / "choose or create", a "New course" form is always reachable, a 404 while polling clears the id, a created course is selected and saved.
- Tests: `backend/tests/test_course_list.py` (6: empty DB, first course, select among several, stale id, deleted course, volume reset against a fresh database); `frontend/src/courseLogic.test.ts` (12: same scenarios plus storage failure, student key untouched).
- Checks: backend `pytest tests/test_course_list.py tests/test_courses.py tests/test_main.py` 23 passed; `ruff check . ../eval` clean; frontend `npm run typecheck` clean, `npm test` 50 passed (38 before), `npm run build` ok. Full backend suite not re-run. No browser run (no UI component tests: vitest runs in node, no jsdom); the React wiring is covered by typecheck only.
- No delete endpoint exists; the "deleted course" test deletes the row in SQL.

## Stack task (2026-10-01, uncommitted on top of `78978b4`)

Test stack, every role configurable: provider Ollama; gen `qwen3:4b` (family qwen); verify `gemma3:4b` (gemma); vlm `qwen2.5vl:7b` (qwen); embed `bge-m3` via the endpoint (bge, 1024-d);
rerank `BAAI/bge-reranker-v2-m3` in-process; asr faster-whisper `large-v3`; judge **not configured** (separate; judge-based final evaluation stays PENDING). Ollama loads and unloads models on demand: nothing requires them resident together.

Changes (checklist items 1–13):
1. `.env.example` is the stack above with explicit kind/name/family/version per role. Versions are assumed Ollama default quants (`q4_K_M`, bge-m3 `f16`): **unconfirmed** until `ollama show` is run (NEEDED A2). New settings: `LLM_TIMEOUT_SECONDS` (300, cold model loads), `STRUCTURED_OUTPUT` (`auto`|`json`), `EMBED_BACKEND` (`endpoint`|`local`).
   `.env.example` `PROMPT_VERSIONS` was missing `judge_relevance` (a copied `.env` failed startup): fixed; a test now parses `.env.example` into `Settings`.
2. ASR name: `large-v3`; `ModelSpec` rejects an ASR name that is not a faster-whisper size, a local path or `owner/repo` (the old `faster-whisper-large-v3` fails at startup).
3. Schema audit (`app/structured.py`, `python -m app.structured`): 13 of 15 prompt schemas are in the supported subset (strict); `GeneratedQuestion` (`NumericSpec.params` = `dict[str, tuple[float,float,float]]`: free-form object + `prefixItems`) and `FigureDescription` (`maxLength=4000`, grammar-size risk) fall back to JSON mode.
   Strict form: all properties required, `additionalProperties: false`, defaults removed (nullable fields stay nullable). The audit is static and conservative; it is not a live check of any Ollama version.
4. Capability handling (`app/llm.py` `structured_call`): strict `json_schema` when supported, else `json_object` + schema appended to the prompt; Pydantic validates every reply; one retry showing the validation error; then `InvalidOutput` (callers fail closed). Transport errors are not retried. `<think>…</think>` and code fences are stripped before parsing. The mode is part of the recorded run params and run-reuse key.
5. Contract tests `tests/test_structured.py` (103): every prompt/schema pair (and every `.complete()` call site, by AST) × `auto` and `json` × valid reply / retry once / fail closed; Pydantic-only constraints (`confidence ≤ 1`) enforced in both modes; fences/think tolerated; transport failure fails closed; mode in the run key.
   Under `auto` 13 prompts exercise strict mode and 2 exercise the fallback; under `json` all 15 exercise the fallback. Strict mode for `gen_question`/`describe_figure` is unavailable by design.
6. `python -m app.smoke [--audio PATH] [--json]` (no database): ollama, models, generator, verifier (family must differ), vision (generated chart), embedding (1024-d), reranker, asr. Tested with fakes and a fake endpoint (`tests/test_stack.py`, 14 smoke/readiness tests).
   Run here against the real defaults (no Ollama, no FlagEmbedding installed): all 8 checks FAILED with clear reasons, exit 1. Real-stack pass: PENDING.
7. bge-m3: `EndpointEmbedder` (Ollama `/v1/embeddings`, normalised) with `status()`; `/ready` returns 503 `embedding: model 'bge-m3' is not installed on the endpoint (Ollama: ollama pull bge-m3)` plus `components`/`warnings`; the worker logs it at start; smoke reports it. The check reads the model list only (loads nothing).
   `EMBED_BACKEND=local` keeps in-process FlagEmbedding. `/ready` body changed (`status`, `components`, `warnings`).
8. No change required for on-demand loading beyond a configurable request timeout; no code path assumes residency, and readiness/smoke check *installed*, not loaded. Bank-fill time with model swapping is unmeasured (NEEDED A1).
9. `judge` is optional (`ModelSpec | None`): registry skips it, provenance records `judge: null`, `complete("judge", …)` raises `the judge role is not configured`, `rag_eval` refuses (`no judge model configured`) so no judge-based result can be produced without one. `llama3.3:70b` no longer appears in the example.
10. Python pinned `>=3.11,<3.13` (3.11 tested; `backend/.python-version`); dependency ranges in `pyproject.toml` (`scenedetect` without the removed `[opencv]` extra; unused `ragas`/`scipy`/`pandas` extra removed); `backend/requirements.lock` by `uv pip compile --generate-hashes` (175 pins, Linux x86-64, Python 3.11, `dev` extra).
    The lock resolves and `uv pip install --dry-run --require-hashes` plans an install; it was **not installed** and the app was not run on it.
11. `ALLOW_PROVISIONAL_THRESHOLDS=false` in `.env.example` (code default already false). When true: `Settings.warnings()` shows in `/ready.warnings`, API and worker logs, evaluation provenance (`warnings`, `allow_provisional_thresholds`) and the Markdown banner of every result.
12. This file and `NEEDED.md` updated; `SPEC.md`/`PROGRESS.md` removed from `.gitignore` (`NEEDED.md` was never ignored).
13. `NEEDED.md`: old ≥ 48 GB VRAM / 70B-judge plan replaced by the Ollama stack; two tracks (normal application validation vs judge-based final evaluation); A0 = bge-m3 first prerequisite; fixed items marked; real model, parser, media, calibration and human-review items stay pending.

Not done on purpose: no model downloaded or run, no gold or heldout data touched (`build.py verify` ok), no threshold calibrated, no new feature beyond the items above, no real-model validation claimed.

### Stack task checks (2026-10-01, this environment, Python 3.11.16 venv, PostgreSQL 16.2 via pgserver)
- `pytest` (backend, whole suite) = **578 passed, 0 failed, 0 skipped** (7 min 11 s; 448 before + 103 `test_structured.py` + 27 `test_stack.py`; run with `TEST_DATABASE_URL`, `PGHOST=/tmp/claude-1000/pgdata`, `PGUSER=postgres`, `PG_DUMP=<pgserver pg_dump>`). Existing tests changed only where the contract changed: `FakeChat` reads the schema name from the JSON-mode prompt, `test_bank` uses that helper, `test_main` injects a fake embedder (`/ready` now checks embedding and has a new body), `conftest`/`eval.common` ASR name `large-v3`.
- `ruff check . ../eval`: All checks passed. `python -m app.learner`: self-check passed. `python eval/gold/build.py verify`: ok (no gold or heldout file touched; `git status` shows none).
- Frontend (unchanged): `npm run typecheck` clean, `npm test` 38 passed, `npm run build` ok (chunk-size warning only).
- Mutation checks (each temporarily applied, the targeted tests failed, file restored and diffed): `mode_for` always strict, retry removed, `/ready` ignoring embedding, ASR validator off, `strict_form` not requiring properties.
- `python -m app.smoke` against `.env.example` defaults in this environment: Ollama unreachable, `FlagEmbedding` not installed, no `--audio` → all 8 checks `FAIL` with reasons, exit 1. This is the expected result without the real stack, **not** a validation.
- `uv pip compile … --generate-hashes` produced the lock; `uv pip install --dry-run --require-hashes -r requirements.lock` printed an install plan. Not installed.
- Not run (unavailable here): Ollama and every model, FlagEmbedding, faster-whisper, Docling, browser.

### README status (2026-10-01)
- `README.md` rewritten as a setup and run guide for the real stack only (Ollama stack, `.env`, locked install, media tools, smoke test, run, first-use flow, calibration/evaluation, troubleshooting, links); the fake-provider test/evaluation sections were removed from it (developer tests stay in `docs/development.md`).
- Every step is labelled **[checked]** (run here) or **[not checked]** / **[pending validation]**. Checked here: `docker compose config`; API started from the repository root with a root `.env` (migrations applied on a fresh database, `/health` 200, `/ready` 503 with the embedding reason because Ollama is absent); worker start and its embedding error log; `npm ci --dry-run`; `npm run dev` + `/api` proxy; `python -m app.smoke` (fails without the stack); editable install with `uv`; lock dry-run.
- Not checked: `docker compose up`, every `ollama` command, `pip install --require-hashes` of the full lock, Docling/LibreOffice/FFmpeg conversions (`ffmpeg`/`ffprobe` are not installed here), real calibration/evaluation commands, the first-use UI flow with real models.
- Stale items fixed while verifying: `.env` is read from the working directory, so the old `cp .env.example .env` followed by `cd backend` read no `.env` (commands now run from the repository root); README sections on fake providers; `.env.example` and NEEDED A2 listed several models in one `ollama pull` (one model per command); with `ALLOW_PROVISIONAL_THRESHOLDS=false` a first run needs calibration or the development flag (documented).

### Stack task limits and honest notes
- Contracts are tested against fakes that return queued replies; they prove request shape, validation, retry and fail-closed behaviour, not that qwen3/gemma/qwen-vl produce valid output or that Ollama accepts the strict schemas.
- In JSON mode a reply with missing optional keys can validate (`UnitConcepts` with `{}` means "no concepts"); strict mode forces the key. Accepted: an empty extraction is a valid state.
- qwen3 is a reasoning model: the app now uses native `/api/chat` with `think=false` for structured calls (superseded the `/v1` behaviour); not yet run through the app on the real stack (NEEDED D1b). Plain (schema-less) calls keep the model's default thinking.
- Embeddings from Ollama's bge-m3 are not bit-identical to in-process FlagEmbedding; thresholds are calibrated per embedder, so none carries over (Phase G).
- A judge on the same `LLM_BASE_URL` is the only option today; a separate judge endpoint needs a per-role base URL (NEEDED A3).
- `frontend/tsconfig.tsbuildinfo` is still tracked (NEEDED P10); the frontend was not changed.

## Slice 6 implemented (see README.md, docs/demo.md, docs/development.md "Slice 6")
- No migration (schema unchanged; `answers.translation_run_id`, `students.exam_date/language`, `concept_migrations.evidence` already existed). `schema.sql` unchanged and still equal to a fresh dump.
- `app/dashboard.py` + `GET /students/{id}/dashboard?course_id=&daily_minutes=`: read-only mastery/confidence per topic and concept (stored state or the prior a missing row would get, nothing written),
  `learner.schedule` (SPEC §9: due when R = 0.7, lowest mastery first; with an exam date spread over the remaining days, at most `daily_minutes/4` a day), `exam_plan.over_capacity` (true when concepts > days x cap or the date has passed), status new/review/overdue, recent finished reports.
- `PATCH /students/{id}` (goals, exam date, language; explicit `null` clears the exam date). Never touches learner state.
- `app/flashcards.py` + `GET /students/{id}/flashcards`: only `bank.servable_sql` questions (verified, passed, level >= `VERIFY_MIN_LEVEL`) with at least one live source/derived evidence unit; no model call, no write, deterministic (numeric uses the first grid value); <= 2 per concept, concepts in schedule order; citations from `question_sources`.
- `app/translate.py` + prompt `translate.v1` (now required at startup): Hindi after grounding, learner update and micro-check; one translation per shown claim by idx, Devanagari present, no `[U<id>]`, all numbers kept; otherwise (or on a model error) fails closed to English with `translation_failed`.
  `Claim.original_text` holds the English; `answer_claims`, citations, retrieval, learner events, history and grading stay English/unchanged; `answers.translation_run_id` records the run.
- `app/taxonomy_review.py` + `POST /courses/{id}/taxonomy/review`, `.../taxonomy/{v}/activate|reject`, `GET .../concepts/{cid}/units`: rename / merge / split / delete / tag decisions against the active version -> next version as `candidate` (reviewer in `config.review` and in every migration row's evidence),
  accepted edges remapped (cycles stored `rejected_cycle`), migration table written from the edits; `taxonomy_migration._activate` uses stored rows for a reviewed version (otherwise unchanged compute path), then the normal atomic activation.
  `TaxonomyOut` gained `versions` and `pending_version`.
- Frontend: Dashboard (plan/language form, mastery by topic, schedule by day, recent reports, embedded course map), Flashcards, TaxonomyReview, Hindi marker + "Show English" in Chat, language in the student form, nav: Upload, Chat, Quiz, Dashboard, Flashcards, Course map, Review. Pure logic `dashboardLogic.ts`, `reviewLogic.ts` (+13 tests).
- Docs: `README.md` (overview, reproducible setup incl. no-Docker pgserver path, validation commands, API summary, design rules, status), `docs/demo.md` (demo flow + final checklist), `docs/development.md` Slice 6 section.

## Slice 6 checks (2026-10-01, this environment)
- Pre-check before starting: Slice 5 recorded 420 passed; Slice 5 stays COMPLETE.
- `pytest` (backend, whole suite) = **448 passed, 0 failed, 0 skipped** (6 min 48 s; real PostgreSQL 16.2 + pgvector 0.6.2 via pgserver; run with `PGHOST=/tmp/claude-1000/pgdata PGUSER=postgres PG_DUMP=<pgserver pg_dump>` so the snapshot test reaches the server).
  420 before Slice 6; +28: `test_slice6.py` 27 (patch student, dashboard read-only/prior/practice/errors, exam plan + overflow, schedule order/status, flashcards verified-only/unverified/level-1/retired/unbacked/scope/order/errors, Hindi translates-and-changes-nothing,
  refusal not translated, language switch, 6 bad-translation cases fail closed, Devanagari digits, model outage, review rename/merge/split/delete/tag, validation writes nothing, candidate lifecycle, failed activation keeps v1 serving, versions/pending/concept units) and `test_slice6_demo.py` 1 (PDF + PPTX + video end to end).
  `schema_check.sql` and the schema snapshot test pass inside this run (no migration needed).
- `ruff check . ../eval`: All checks passed. `python -m app.learner`: self-check passed. `python eval/gold/build.py verify`: ok.
- Frontend: `npm run typecheck` clean, `npm test` **38 passed** (25 before, 6 files), `npm run build` ok (chunk-size warning only).
- Evaluation CLI path re-run (fake provider, reduced scale, scratch DB, output in a temp dir, nothing written to `eval/results/`): `python eval/run_all.py --provider fake --students 6 --sessions 2 --per-session 6 --n-boot 100` exit 0, wrote `rag_*` and `simulate_*` (heldout), both `PENDING real-model evaluation` (`final: false`). Not a replacement for the Slice 5 full run below.
- Mutation checks (temporarily broken, each fails a test, file restored and diffed): translation number check removed, flashcards `servable_sql` removed, flashcards retired-unit filter removed, activation using stored review migrations disabled, translation call removed from the tutor.
- Browser: no Chromium/playwright here; UI not run in a browser (typecheck + unit tests + build only).

## Slice 6 limits and honest notes
- Fake translation is "हिंदी: " + English; it proves the checks and the fallbacks, not Hindi quality. The numbers/Devanagari/label checks are conservative guards, not a faithfulness verifier (a fluent but wrong Hindi sentence with the same numbers passes). Real quality is a pending human check.
- Review limits: reviewer edits live in their version only; a later automatic rebuild starts from the units and drops them. Not carried: edges that were never accepted, `rejected` tags of a split concept. A split needs its `needs_review` tags resolved first. Topics can be renamed or deleted (only when empty), not created, moved or merged.
- `create_review` calls the embedder (recomputing embeddings of renamed/merged/split concepts) while holding the course row lock in the request transaction; fine for a handful of concepts, would need restructuring for bulk edits.
- Schedule covers every concept of the course; unpracticed concepts are `new` and due today. With an exam date they are spread evenly, so the plan is not weighted toward weak concepts beyond the (due, mastery) order.
- Flashcards: MCQ cards show the options on the front (a stem like "which of the following" needs them); at most 2 cards per concept; a question appears under its highest-weight concept only.
- Dashboard `daily_minutes` is a query parameter (no column to store it; no migration).
- Observed in the reduced `run_all` log: `job 1: heartbeat found lease lost` (worker harness message at job end); results were written and the run exited 0.
- The recorded Slice 5 result is unchanged and still stands as found: with the fake provider the adaptive policy did **not** beat random/syllabus on true mastery gain (0.004 vs 0.009 per session, CIs do not overlap), its AUC of p equals random, repetition rate 0.000 vs 0.958 / 0.333, served 35.1 of 75 questions per student. No heldout result was used for tuning; no evaluation data or gold file was modified (`build.py verify` ok).

## Deferred external validation (PENDING, none is a blocker for implementation)
- Real Docling/LibreOffice/ffmpeg/faster-whisper/PySceneDetect/Qwen-VL/bge-m3/Qwen/Gemma stack end to end (all earlier slice lists still apply).
- JSON-schema decoding of every prompt with real models, including `translate`; Hindi translation quality read by a Hindi speaker (idiom, terminology, whether numbers/definitions were preserved in meaning).
- Question quality, blind-verification agreement, real bank fill time; calibration files with real data for all six thresholds; `eval/run_all.py --provider real` (no provisional threshold), human `claims.jsonl` labels, judge family check.
- Browser run of every screen (Dashboard, Flashcards, Review, Hindi rendering, split/merge forms) and the recorded demo video.
- Manual scan for duplicate synonyms and the prerequisite DAG on a real course.

## Final validation checklist (Slice 6)
- [x] Backend suite: 448 passed (includes `schema_check.sql`, schema snapshot, migrations, jobs, learner replay, selection, grounding, taxonomy, evaluation plumbing, slice 6).
- [x] `ruff check . ../eval`; `python -m app.learner`; `python eval/gold/build.py verify`.
- [x] Frontend typecheck, 38 unit tests, production build.
- [x] End-to-end demo with fakes (PDF + PPTX + video; covered/off-material; diagnostic; distractor lowers mastery and appears in the report; second quiz repeats nothing; Hindi keeps citations; dashboard/schedule/flashcards; review -> activate -> state carried; replay equals projection): `test_slice6_demo.py`.
- [x] Fake-provider evaluation chain runs and stays labelled non-final; recorded adaptive-policy result preserved.
- [ ] Real-model/tool validation items above (pending, recorded as external).
- [ ] Slice 6 committed as `78978b4`; the Stack task is uncommitted (per instruction).

## Slice 5 implemented (see docs/evaluation.md)
- Pre-check (2026-10-01): full backend suite re-run before starting: **388 passed** (the one failure in the first attempt was `pg_dump` not finding the socket because `PGHOST`/`PGUSER` were unset;
  with `PGHOST=<pgdata dir> PGUSER=postgres` the schema snapshot test passes). Ruff, gold verify, frontend typecheck/tests(25)/build all passed. Slice 4 stays COMPLETE.
- Gold splits (`eval/gold/build.py build5|freeze5|verify`): `calibration/{rag 51, synonyms 66, prereqs 24, crosslinks 25, dedup 40}.jsonl`, `heldout/{synonyms 58, prereqs 14, claims 40}.jsonl`.
  `MANIFEST.json` v2 hashes the corpus and every split file (dev, calibration, heldout); `check_manifest()` stops on a modified file or an unlisted split file; `freeze5` refuses to change an existing entry.
  Original entries (`corpus/intro_ml.pdf`, `heldout/rag.jsonl`) unchanged. The slice-5 files were regenerated once, before any heldout evaluation, because the first synonym wording was too hard for the lexical fake embedder.
- `eval/calibrate.py`: added `sufficiency` (max refusal F1 on top reranker scores of the production `full` retrieval, rolled-back scoring, `--course-id`) and `dedup_stem_cosine`; all six SPEC §2.3 thresholds now calibratable; `run_calibration()` shared with `run_all`; refuses heldout, modified frozen and unlisted split files.
- `eval/rag_eval.py`: modes vector|hybrid|rerank|full; citation precision/recall (micro+macro, page/time and region), top-1 location accuracy (source/page/region), refusal P/R/F1, per-type, bootstrap CIs, claim-support accuracy (+ judge kappa),
  shipped-claim support rate, judge-scale support, RAGAS-style faithfulness/answer relevancy/context precision/context recall (judge role; new prompt `judge_relevance.v1`), taxonomy metrics. `--tune` refused on heldout; calibration split refused.
  Refuses a heldout result with provisional thresholds unless `--allow-provisional`; notes earlier heldout reports from a different commit.
- `eval/simulate.py`: SPEC §12.3 students; adaptive (real `selection` + `grading` + `learner`), random, syllabus; all metrics with bootstrap CIs, paired adaptive-minus-baseline, AUC by session, calibration curve, heldout seeds 10000+.
- `eval/common.py` (provenance: commit/dirty, manifest hashes, models, prompt sha, thresholds with provisional flags, learner params, seeds; versioned JSON + Markdown; fake/real stack), `eval/run_all.py` (calibrate -> build course -> sufficiency -> rag_eval -> simulate).
- Backend: `grounding.verify_batch` (public, `role=` param, reused by eval; `_judge_batch` unchanged in behaviour), `judge_relevance` prompt + `RelevanceVerdicts` contract (required at startup), FakeChat `_RelevanceVerdicts`; fake MCQ/short stems now vary per variant (otherwise calibrated dedup rejects nearly the whole fake bank).
- Tests added: `test_rag_eval` (matcher page/IoU/+-15 s, P/R arithmetic, kappa, refusal to tune on heldout, modified frozen split), `test_simulate` (profile, 3PL, learning/forgetting, AUC/RMSE/curve, baselines, seeds), `test_calibrate` (+dedup, refusal threshold, sufficiency scoring/storage, manifest refusal),
  `test_gold` (+every split hash-checked, freeze5 rules), `test_slice5_demo` (whole chain at small scale: provenance, no provisional thresholds, PENDING status, all modes/metrics, policy comparison).

## Slice 5 checks (2026-10-01)
- `pytest` = **420 passed** (0 failed, 0 skipped) in 6 min; real PostgreSQL 16.2 + pgvector 0.6.2 (pgserver; run with `PGHOST`/`PGUSER` set for the pg_dump snapshot test). 388 before Slice 5; +32 (rag_eval 10, simulate 9, calibrate +5, gold +3, slice5 demo 5).
- `ruff check . ../eval`: all passed. `schema_check.sql` + snapshot test pass (inside pytest; no migration was needed). Gold `build.py verify`: ok (also confirms regenerated slice-5 files equal the frozen hashes).
- Frontend: `npm run typecheck` clean, `npm test` 25 passed, `npm run build` ok (no frontend change in Slice 5).
- Full fake chain, real CLI path: `python eval/run_all.py --provider fake --database-url <scratch db> --n-boot 300` (30 heldout students x 3 policies x 5 sessions x 15, 72 heldout questions x 4 modes, ~25 min):
  wrote `rag_*.json/.md` and `simulate_*.json/.md`, status `PENDING real-model evaluation`, 0 provisional thresholds (6 calibrated rows, each from its calibration file sha).
  Fake simulation outcome as found: adaptive served 35.1 of 75 questions per student (bank ran dry under the calibrated dedup threshold), repetition 0.000 vs random 0.958 / syllabus 0.333, but lower true mastery gain per session (0.004 vs 0.009, CIs do not overlap)
  and worse `m` error; AUC of p equal to random (+0.002 [-0.039, 0.042]) and below syllabus. Not a finding about the real system.
- Result files live in `eval/results/` only when generated locally (gitignored); the run above wrote to a scratch directory.

## Slice 5 limits and honest notes
- Fake-provider numbers are plumbing checks only. The lexical fake pipeline refuses all multi_source/diagram/prerequisite questions (its sufficiency verifier needs every query word in the passages) - not a finding about the system.
- Fake simulation is dominated by a small, sparse fake bank (112 mcq/numeric questions, many cells below target): adaptive often serves fewer questions than the baselines and shows worse mastery gain, repetition and `m` error. Reported as found; it says nothing about the real bank or learner.
- `claims.jsonl` labels are constructed, not human. Heldout prerequisite pairs are few (14). Shipped-claim support rate needs claims that equal labelled ones; the labelled share is reported next to it.
- Calibration and heldout share one corpus (disjoint topics/questions, same PDF). Gold questions are templated.
- Sufficiency is calibrated on reranker scores only; the verifier check is applied on top, as in production.
- RAGAS is re-implemented in simplified form with the judge role (no `ragas` package).

## Slice 4 implemented
- Migration `0004_media_slice4.sql`: `source_artifacts` (crop/slide/keyframe/converted PDF, unique per `(source, kind, ingest_key)`), `unit_links_b` index, trigger `unit_links_guard`
  (same course, keyframe -> page/slide unit). `schema.sql` regenerated; `schema_check.sql` extended.
- `ingest/media.py` providers (soffice, ffprobe/ffmpeg, faster-whisper, PySceneDetect; lazy, arg lists, timeouts) injected via `Models(media=)`; `ingest/figures.py` (plan, 150 dpi crops, slide renders, VLM);
  `ingest/units.py` (one fenced publish per group, abandon on terminal failure); `ingest/jobs.py` (pdf/pptx flow, conversion); `ingest/video.py` (segments, transcript + keyframe units);
  `ingest/crosslink.py` (job + `link_course`); `taxonomy.after_source_ready` queues `crosslink` only when a ready video and ready page/slide units exist, else advances directly.
- `sources.py`: `.pptx` (OOXML zip safety checks), `.mp4/.webm/.mkv` (magic + probe), per-type caps. Routes: `/sources/{id}/file` (PDF, converted deck, video; Range), `GET /units/{id}/image`; `Citation` gained `modality`, `image_kind`; `linked` now only eligible units.
- Prompt `describe_figure.v1` (required at startup), `FigureDescription` contract, settings `EXTRACT_FIGURES`, `MAX_VIDEO_SECONDS`, `CONVERSION_TIMEOUT_SECONDS`, `ctx.fence()`.
- `eval/calibrate.py crosslink_cosine` (`crosslinks.jsonl`: keyframe text, page text, linked). Frontend: `citation.ts`, `VideoView`, linked-chip switching in `CitationPanel`, AI label by image kind, uploads accept pptx/video.

## Checks run (2026-10-01, Slice 4, this environment)
- `pytest` = **388 passed** (0 failed, 0 skipped), real PostgreSQL 16.2 + pgvector 0.6.2 (pgserver). 332 before Slice 4; new: figures 18, video 14, crosslink 9, serving 4, media providers 6, slice4 demo 1, calibrate +1, plus schema/migration updates.
- `ruff check . ../eval`: all passed. `schema_check.sql` + snapshot test pass (inside pytest). Gold `build.py verify`: ok.
- Frontend: `npm run typecheck` clean, `npm test` 25 passed (14 before), `npm run build` ok. No browser run (no Chromium here).
- Mutation checks (copy of the tree): threshold compare, retired/unready link filter, course filter (DB guard fires), `ctx.fence()`, abandon retire, checkpoint reset, asr reuse, derived provenance: each breaks a test.
- Demo as tests: diagram-only query retrieves the derived figure (origin derived, image served); slide citation = `pptx` page N and the served PDF page N holds the text; video citation `t_start` within 15 s of the spoken time, Range 206;
  slide -> keyframe -> slide links (modality switches, `linked` resolvable); corrupt media / conversion failure / terminal failure / lease loss leave no retrievable units, artifact rows, links, or files; retries reuse rows, asr run, conversion; only ready non-retired units retrieved.

## Deferred validation (PENDING, not blockers) - Slice 4
- Never run for real: Docling picture detection, `soffice` conversion of real decks, ffprobe/ffmpeg, faster-whisper word timestamps, PySceneDetect, Qwen2.5-VL descriptions (prompt + JSON schema), bge-m3 cosine on keyframe vs slide text.
- `crosslink_cosine` 0.80 is provisional; `calibration/crosslinks.jsonl` does not exist (calibrate function tested on synthetic pairs). Browser check of the slide/video viewer and linked chips not done.
- PyMuPDF figure heuristic (vector-drawing clusters, 40 pt / 1 % / 90 % filters) untested on real PDFs; Docling path untested.

## Decisions / deviations (Slice 4)
- Gold corpus has a plotted figure on pages 2-21, so ingest now adds 20 derived units there (`test_e2e`, `test_ingest` expectations updated; fake VLM names no concept, so they stay untagged).
- Keys: full-slide unit `p{page}:slide`, keyframe `k{n}`, transcript `s{n}`. Keyframe unit's `parent_unit_id` = its transcript unit.
- Scene cuts live in the `asr` run output (no separate run role). `model_runs` from VLM/asr calls are written unfenced by design (immutable audit), after a `ctx.fence()` check.
- Terminal failure retires (never deletes) units, deletes links/artifacts/files, resets checkpoint: a retry restarts and upserts the same rows.
- `crosslink` is skipped when no video+page/slide pair exists; a late source queues it without changing course state. The job fails loudly without a threshold.
- Units of sources that never became ready hold no data after failure; partial groups before a transient failure stay (source not ready, invisible) and resume.

## Remaining blockers
- None for implementation.

## Next
1. On a machine with the tools/models: the pending external validation list above (real stack, `eval/run_all.py --provider real`, human claim labels, Hindi review, browser run, demo video).
2. Slices 1-6 are implemented with fakes; nothing else is planned in SPEC §14.

## Slice 3 implemented
- Migration `0003_assessment_slice3.sql`: learner/item columns -> `double precision` (replay must be exact), `questions.reason` + `dedup_threshold_id`
  (rejected needs a reason), `attempts.selection` (concept asked, prerequisite check), indexes. `schema.sql` regenerated; `schema_check.sql` extended.
- `app/learner.py`: full SPEC §9 (forgetting, uncertainty growth, EKF multi-concept update, bounded half-life, prior, passive, `due_at`/`schedule`),
  the only writer of `student_concepts` (event + projection in one savepoint), `replay` / `replay_mismatches`, `__main__` self-check.
- `app/assessment/`: `bank.py` (generate, blind verify, dedup, servable_sql, `fill_bank` job, `generate_one`), `numeric.py` + `numeric_runner.py`
  (AST allowlist + `python -I -S` subprocess, rlimits, 3 s kill), `selection.py` (adaptive / exam / diagnostic / microcheck, prerequisite-first,
  repeat prevention), `grading.py`, `report.py`. `app/students.py` (students, intake). `tutor.py`: passive exposure + micro-check.
- Pipeline: activation queues `fill_bank`; first build `filling_bank -> ready` when the fill ends; `catch_up` (late sources) now runs after the fill.
- Routes: `POST/GET /students`, `POST /students/{id}/intake`, `POST /assessments`, `POST /attempts/{id}`, `GET /assessments/{id}/report`; chat returns `micro_check`.
  `RequestValidationError` handler no longer echoes `input` (NaN in a body was a 500).
- Prompts v1: `gen_question`, `blind_answer`, `mark_keypoints`, `pick_misconception` (required at startup). Settings: `BANK_QUESTIONS_PER_CELL`, `BANK_MAX_TRIES`, `DIAGNOSTIC_MAX_QUESTIONS`.
- Frontend: student bar (pick/create/intake), Quiz (kind, scope, type mix, runner, feedback, chips, verification level), Report (+ "Practice these"), inline micro-check in Chat.

## Checks run (2026-10-01, this environment)
- `pytest` = **332 passed in 251 s (0 failed, 0 skipped)**. Real PostgreSQL 16.2 + pgvector 0.6.2 (pgserver wheel). 188 before Slice 3; new: numeric 42, learner 20, bank 18, selection 25, grading 22, assessment_api 17 (incl. the gold-course demo).
- `ruff check . ../eval`: all passed. `schema_check.sql` + snapshot test pass (inside pytest). `python -m app.learner`: self-check passed. Gold `build.py verify`: ok.
- Frontend: `npm run typecheck` clean, `npm test` 14 passed (7 before), `npm run build` ok. No browser run this time (no Chromium/playwright here).
- Demo as tests (`test_assessment_api.py`):
  - gold course end to end: upload -> ingest -> taxonomy -> bank (mcq/short/numeric) -> new student -> diagnostic (branching, roots first, <= 10, distinct concepts, medium) -> adaptive quiz
    with a deliberate misconception distractor (mastery falls below 0.5, misconception in the report) -> second quiz repeats no question (numeric re-asked only with new parameters) -> replay = projection.
  - prerequisite-first substitution (selection tests, thresholds 0.5 both sides, one level only, outside scope, not in exams/micro-checks).
  - replay reproduces `student_concepts` bit for bit after 24 observations + passive + self-rating; tampering with the projection is caught; events cannot be updated.
  - failed grading (bad marks, model outage, solver failure, injected learner failure) leaves no attempt/event/projection/item change, and the attempt can be answered afterwards.
  - taxonomy v2: assessments, attempts, reports, learner rows and misconception ids stay in their own version; carried question served in v2 with v2 concept; v1 row untouched.
  - only `verified` questions at level >= `VERIFY_MIN_LEVEL` are served (mutation-checked: removing the level test fails two tests); pending/rejected/retired/level-1 never served.

## Deferred validation (PENDING, not blockers)
- Everything in the Slice 1/2 list below still applies. Additionally never run with real models: JSON-schema decoding of the four new prompts, question quality
  (distractor plausibility, rubric quality, numeric solver correctness written by a real gen model), blind-verification agreement rate, short-answer marking and
  misconception picking quality, real bank fill time (30-80 concepts x up to 18 questions), `dedup_stem_cosine` 0.92 (provisional, uncalibrated), learner constants
  (params v1 never tuned; simulation is slice 5), and the Docling/bge-m3 stack.
- The lexical fakes cannot always make 2 distinct questions per cell; the gold-course test therefore only requires >= 4 per concept and type on average.

## Decisions / deviations (Slice 3)
- Micro-check and `exam` never substitute prerequisites (the micro-check is "on the main answered concept"). Main concept = most accepted-tag weight on the cited units, then a definition role beats a mention.
- Prerequisite-first is one level (SPEC: replace c with p), weakest prerequisite wins.
- `next_concepts` ranks the whole course (scope-limited would give 1 item for a 1-concept quiz); `weak_topics` stays scope-limited plus the concepts actually asked.
- Short answer counts as "wrong" for misconception picking below score 0.5.
- Diagnostic is stateless (frontier from the assessment's attempts); a concept with a wrong prerequisite is not asked, a passed concept's prerequisites are skipped. Concepts with no servable question are listed in `selection_params.unavailable`.
- Replay = chain check (`before` equals the previous `after`) + snapshot fold, compared bit for bit with the projection; it does not recompute the EKF (inputs are stored in the observation event for audit).
- Dedup runs at store time, after verification (SPEC order); a dedup loser is stored `rejected` with its reason and the threshold id. Structural failures store nothing (no verification row exists).
- `schedule()` is implemented as a pure function (no UI, no route; dashboard is slice 6).
- Pool: grading and the on-demand fallback use a second pool connection while the request holds one (same pattern as chat); pool max is 10.
- No auth: any caller can answer any attempt (SPEC §15).
- SPEC's API list says nothing about how the diagnostic continues; `Graded.next_question` / `assessment_done` were added.

## Remaining blockers
- None for implementation. Real-model runs (Slice 1, 2 and 3 demos) need a machine with the models.

## Next (written at Slice 3, superseded)
1. On a machine with models: Slice 1 demo, Slice 2 manual scan + calibration files + `eval/calibrate.py`, then a real Slice 3 run (bank fill, diagnostic, quiz, report) and read the rejected-question reasons.
2. Slice 4: figures, PPTX, video, crosslink (+ crosslink calibration). Do not start before the above is decided.

## Slice 2 implemented
- Migration `0002_taxonomy_slice2.sql`: no-evidence rejected edges allowed (`concept_edges_verdict_check`), one pending version per course,
  deferred weights-sum-to-1 trigger on `concept_migrations`, carried-misconception uniqueness, `learner_params` v1 seed, edge indexes.
  `schema.sql` regenerated; `schema_check.sql` extended.
- `app/taxonomy.py`: `start_build`, `after_source_ready` (ingest -> building_taxonomy + build job, atomic), build pipeline (extract, canonicalize
  with own average-linkage clustering, advisory size warnings, topics, tags accepted/needs_review/untagged, structural+semantic+LLM candidates,
  evidence packs, batched fresh verification, fail-closed verdict checks, cycle -> `rejected_cycle` with path). One atomic write; candidate + activate job.
- `app/taxonomy_migration.py`: `compute_mappings`, atomic `activate_taxonomy` (migrations, student state carry via `learner_events`, questions,
  misconceptions, pointer, course state), catch-up rebuild for sources that arrived mid-build. `BANK_STAGE=False`: first activation goes
  filling_bank -> ready until slice 3.
- `app/learner.py`: params loader, mastery/confidence display, merge/split carry math only (no updates; slice 3).
- `app/retrieval.py`: mode `full` (default) = graph expansion before rerank (`via='graph'`, `graph_path`), scopes `concept_ids`/`topic_ids`, version recorded.
- API: `POST /courses/{id}/rebuild-taxonomy`, `GET /courses/{id}/taxonomy`, `GET /courses/{id}/graph`. Jobs: retry of a failed version refused (409).
- Prompts v1: extract_concepts, canonicalize, group_topics, propose_prereqs, verify_prereqs (required at startup). Contracts in `models.py`.
- `eval/calibrate.py`: cluster_distance, tag_min_cosine, edge_confidence; refuses heldout/modified frozen files; stores per model.
- Frontend: Course map (cytoscape) with warnings, counts, review/untagged outlines, migration table, review tags, rebuild button.
- Changed Slice 1 behaviour: chat needs serving state (the "ingesting with a ready source may chat" deviation is removed).
  Removed unused scikit-learn dependency (clustering is numpy).

## Slice 2 checks (2026-09-30, historical)
- `pytest` = **188 passed** (154 before; new: taxonomy 26, graph retrieval 3, calibrate 5). Real PostgreSQL 16.2 + pgvector 0.6.2 (pgserver).
- `ruff check . ../eval`: all passed. `schema_check.sql` + snapshot test pass. Gold `build.py verify`: ok.
- Frontend: `npm run typecheck` clean, `npm test` 7 passed, `npm run build` ok.
- Automated demo (`test_e2e`): upload -> ingest -> build -> activate -> ready; chat cites right page; off-material refused; taxonomy (20 concepts, size warning,
  1 untagged) and graph (edges = gold prerequisites) served. Also tested: rebuild creates v2 with migration table and carries student state; failed
  rebuild keeps v1 serving; activation atomic (injected failure leaves no rows); transient retry; first-build failure + retry; cycles; fail-closed verdicts.

## Deferred validation (PENDING, not blockers)
- Real Docling / bge-m3 / reranker / Qwen+Gemma stack never run (as in Slice 1). Unverified with real models: extraction quality, cluster
  threshold 0.25, tag threshold 0.60, edge threshold 0.70 (all provisional), JSON-schema decoding of the five new prompts, real-corpus concept
  count (size warnings expected on small corpora), "no duplicate synonyms on a manual scan", DAG on real graphs (DAG is DB-enforced).
- Calibration data (`calibration/synonyms.jsonl`, `prereqs.jsonl`) does not exist; calibrate.py tested on tiny synthetic files only.
- Spec-mandated mapping rule (Jaccard >= 0.3) can produce spurious `split`s when concepts share most units on tiny corpora; revisit with real data.

## Decisions / deviations
- Singleton clusters skip the canonicalize LLM call. Proposal names match concept/alias case-insensitively.
- Needs-review tags get weight 1/len(tags); only accepted tags carry meaning (weight of accepted = 1/n accepted).
- Rejected-without-evidence edges are stored with no verification (needs migration 0002 rule). Failed first-build version stays `building` so retry resumes it.
- Migrated questions keep referencing old-version misconception ids in `options`; copies exist with `migrated_from_id` (slice 3 must map).
- Taxonomy review screen (rename/merge/split) is slice 6; `POST /students`, dashboard slice 3+.

## Next (written at Slice 2, superseded by the Next above)
1. On a machine with models: run Slice 1 demo + Slice 2 manual scan (upload real PDF, check duplicate synonyms, DAG, counts, warnings), write calibration files and run `eval/calibrate.py`.

## How to run
`docker compose up -d db; cd backend; pytest` (set `PG_DUMP` if no local `pg_dump`; see `docs/development.md`). Frontend: `cd frontend && npm install && npm run dev|typecheck|test|build`. Gold: `python eval/gold/build.py verify`.
In this environment Postgres came from the `pgserver` wheel: `TEST_DATABASE_URL="postgresql://postgres:@/postgres?host=/tmp/claude-1000/pgdata"`.

## Implemented (Slice 1)
- `registry.py`: upserts `model_configs` (family/kind conflict fails startup) and `prompts` (edited template without version bump fails; missing required template fails). Templates `answer`, `verify_claims`, `sufficiency` v1 in `app/prompts/`.
- `llm.py`: `Models.complete(role, prompt, vars, schema, fresh=)` with JSON-schema output, one validation retry, `model_runs` row per call, reuse by (model, prompt, input hash), verifier always `fresh=True`. `embed` (batches of 32, 1024-d checked) and `rerank` record runs. Real backends (`OpenAIChat`, `BgeM3Embedder`, `BgeReranker`) load lazily; tests inject fakes.
- `sources.py`: `.pdf` only, magic bytes, 200 MB cap enforced while streaming, parse-open check (encrypted/corrupt/page count), generated storage path, display-name sanitising, per-course sha256 duplicate returns existing source, file moved before commit and removed on rollback.
- `ingest/pdf.py`: PyMuPDF parser (text blocks + `find_tables` to Markdown) and Docling parser (selected by `PARSER__NAME`, no silent fallback); page-bounded chunks (~350 tokens, union bbox, tables alone, oversize blocks split on sentences), deterministic `ingest_key = p{page}:b{n}`.
- `ingest/jobs.py` `ingest_source`: parse run recorded once (reused by hash), units upserted by `(source_id, ingest_key)`, embeddings in groups of >=32 chunks committed with the checkpoint in one fenced transaction, final commit retires leftovers + marks source ready + finishes job. Source `failed` on the last attempt. `worker.main` registers the handler.
- `retrieval.py`: FTS top 50 + vector top 50 -> RRF (k=60) top 30 -> rerank -> top 8 -> sufficiency (calibrated/provisional reranker threshold AND verifier yes). Modes `vector|hybrid|rerank` (`full` raises: needs slice 2). Eligibility: course, source/derived, not retired, source `ready`. Every candidate persisted in `retrieval_results`.
- `grounding.py`: sufficiency refusal; citation ids outside the retrieved set stripped; uncited source claim unsupported without verifier call; batched fresh verification; exactly one valid verdict per index else unsupported; invalid verifier output fails closed; level < `VERIFY_MIN_LEVEL` refuses; outside claims shown only when enabled, never cited; all claims/verdicts/citations persisted.
- `tutor.py` + `main.py` routes: `POST/GET /courses`, `POST /courses/{id}/archive`, `POST /courses/{id}/sources`, `GET /sources/{id}/file` (Range, path confined to DATA_DIR, nosniff), `POST /jobs/{id}/retry`, `POST /chat`, `GET /units/{id}` (optional `course_id` isolation check), `/health`, `/ready`.
- `frontend/` (Vite + React + TS): Upload (create course, drop PDF, progress polled every 2 s, retry, state badge) and Chat (claims + chips, refusal with nearest material, outside box, AI-description label, PDF.js page with bbox overlay).
- Gold: `eval/gold/build.py` generates `corpus/intro_ml.pdf` (21 pages) and `dev/rag.jsonl` (48) and `heldout/rag.jsonl` (72); `MANIFEST.json` freezes corpus + heldout hashes; `verify` checks strata, gold bbox text and hashes.
- No new migration was needed: `0001_initial.sql` already holds every Slice 1 table.

## Validation (exact, run 2026-09-30 in this environment)
- Fresh DB: `db.migrate()` on an empty database applied `[1]`; `psql -v ON_ERROR_STOP=1 -f tests/schema_check.sql` printed `schema_check passed`.
- Backend: `pytest` = **154 passed** in 46 s (0 failed, 0 skipped). Real PostgreSQL 16.2 + pgvector 0.6.2 (pgserver wheel), one cloned DB per test. Per file: config 5, courses 13, e2e 1, gold 4, grounding 20, ingest 7, jobs 38, main 4, migrations 12, pdf 6, registry_llm 12, retrieval 8, schema 2, upload 10, worker 12. 68 new since S1A (86).
- Ruff: `ruff check .` -> `All checks passed!`.
- Frontend: `npm run typecheck` clean, `npm test` 5 passed (bbox math), `npm run build` ok.
- Gold: `python eval/gold/build.py verify` -> `ok`.
- **Slice 1 demo, automated** (fake models, PyMuPDF parser, 21-page synthetic course PDF):
  - `test_e2e::test_upload_to_answer`: upload -> worker -> "What is gradient descent?" cites page 4 with a bbox inside the page containing the definition; "Who won the 1966 FIFA World Cup?" refused (`insufficient_evidence`); `/units/{id}` and ranged `/sources/{id}/file` (206) work; wrong `course_id` gives 404.
  - `test_ingest::test_sigkill_then_restart_resumes_without_duplicate_units`: a separate worker process is SIGKILLed after its first commit (0 < units < 200, job still `running`), lease expires, a second worker finishes: 200 units, 200 distinct keys, attempts `[lease_expired, succeeded]`, committed pages not re-embedded.
  - Also: resume from checkpoint after an exception, idempotent re-run (same row ids, stale unit retired, one parse run), dead job -> source/course `failed` -> `POST /jobs/{id}/retry` recovers, lease lost mid-ingest writes nothing.
- **Browser check** (headless Chromium via playwright-core, dev API with fakes + real worker thread, not part of the repo): create course, upload PDF, progress bar reached 100, `ready` badge, chat answer with chip, click opened PDF.js page 4 (canvas 650x920) with the highlight at left 78.7 px = 72 pt x 1.09 scale and aligned with the merged chunk; off-material question showed "Not covered by your course material". Screenshots were inspected by eye.

## Deviations and decisions to review
- Slice 1 has no taxonomy stage, so a course whose first source is `ready` stays in `ingesting`; `can_chat` allows chat in `ingesting` when a source is `ready` (SPEC table says ingesting = no chat). Revisit when slice 2 adds `building_taxonomy`/`filling_bank`.
- `POST /chat` without `student_id` uses one shared "Demo student" row because `chat_messages.student_id` is NOT NULL and `/students` is a slice 3 route.
- `full` retrieval mode raises; `concept_ids` scope rejected (slice 2). Uploads accept `.pdf` only (pptx/video slice 4).
- Only the three Slice 1 prompts are required at startup; other pinned prompts load if a template exists (SPEC says every pinned template must exist).
- `answers.verification_id` holds the lowest-level batch verification when several batches were needed (one slot, one row per batch exists).
- Merged chunks mean a citation bbox is the union of a page's merged blocks (often most of the page), as SPEC §5.1 prescribes; region-level match will be coarse.
- HNSW with filters: sets `hnsw.ef_search=200` and tries `hnsw.iterative_scan=relaxed_order` (effective only on pgvector >= 0.8; this environment has 0.6.2).


## Earlier notes (S1A, unchanged)
- Lease fencing: every leased write needs matching `lease_token`, `status='running'` and `lease_expires_at > clock_timestamp()`; expired-but-unreclaimed workers get `LeaseLost` and write nothing.
- Fence = `SELECT ... FOR UPDATE` on the job row (also blocks the reaper until commit). Times use the PostgreSQL clock.
- Ruff config in `backend/pyproject.toml` (`E4,E7,E9,F,I,UP,BLE,SIM,C4,RUF`, line length 120). `SPEC.md`, `plan.md`, `PROGRESS.md` are gitignored.
