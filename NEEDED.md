# NEEDED — remaining work to a validated, reproducible, demo-ready release

## Track D release update — 2026-10-10

The visualizer commit `c9b33d5` is integrated. Learner-aware tutoring, brief/deep response modes, independent course readiness flags, study-goal editing, and evaluation-only real RAGAS adapters are implemented. The 30-case benchmark supports drafting, mandatory human-labelled freezing, source-hash checks, and a separate 20-answer human review. Simulation reports actual served counts and bank exhaustion. Existing learner, verification, assessment and visual pipelines are retained.

Linux CI at code commit `31b8ad1` passes **809 backend tests**, including the numerical sandbox, deployment process checks, schema, assessment, ingestion queue, learner, grounding and actual RAGAS adapter regressions; frontend typecheck, **71 tests** and production build pass. [CI result](https://github.com/arywk40-hue/Multimodal-2026/actions/runs/38055857898). Tests use disposable PostgreSQL and fake model providers, not GPU model downloads. The Mac run passes 800 tests with eight Linux-specific failures (numerical resource limits and `/proc` checks); the target Linux run passes all checks. These results establish integration and output shape, not real-model quality.

Still required on the GPU: one coherent PDF/PPTX/video course, exact-location browser checks, weak/strong explanation comparison, an actual generated visual, timing measurements, frozen real-course benchmark and human review, simulated-policy results, and the 3–10 minute YouTube demo. No measured quality or adaptive superiority is claimed. Provisional thresholds remain disclosed. Accounts, cloud hosting and distributed inference remain post-demo work. See [release runbook](docs/track-d-release.md) and [system design](docs/system-design.md). Earlier sections below are historical records and may describe older commit states.


Single source of truth for everything still required after Slices 1–6. Written 2026-10-01 from an audit of `plan.md`, `SPEC.md`,
`PROGRESS.md`, `README.md`, `docs/`, the code, tests, migrations, prompts, `eval/` and git history (HEAD `78978b4`, "slice 6").
**Updated 2026-10-01 (uncommitted, on top of `78978b4`) for the Ollama test stack** ("Stack task" below): the old 48 GB VRAM plan is gone, repository issues fixed by that task are marked **FIXED**.
**Updated 2026-10-03 (uncommitted) for the enriched tutor** (SPEC §7.1, §8.1; `PROGRESS.md` → "Enriched tutor"): chat now classifies each question and may add general knowledge. New items: D4, I6, K5, L5, P15–P19; D1/D2 tables, B1 and B3 updated. Everything in it is tested with fakes only.

**Updated again 2026-10-03 (uncommitted), "Enriched tutor: verification and hardening"** (`PROGRESS.md`): general-knowledge claims are now verified before they are shown (P18 closed in code, quality pending in I6), a failed classification falls back to strict mode, LaTeX backslashes including `\nabla` / `\neq` / `\nu` survive JSON (P16 closed in code, D4 still pending on real models), exact-term protection also covers exact phrases, headings and source titles (P15 narrowed), and the tutor prompt is `tutor_answer.v2`. New prompt `verify_enrichment.v1`, migration `0006`. Still fakes only: every real-model item below stays pending.
**Updated again 2026-10-03 (uncommitted), "Tutor lessons"** (`PROGRESS.md`; SPEC §8.2): an enriched answer is now a typed lesson (optional parts, claim-level verification under section-level prose, post-verification repair, typed math blocks validated with KaTeX, diagram walkthroughs on trusted figure units). Prompt `tutor_answer.v3`, new prompts `repair_lesson.v1` and `repair_equation.v1`, migration `0007`, new setting `KATEX_DIR`. New items: P20–P24; D1/D2 tables, D4, I6, K5, L5, B3 updated. Fakes only: whether a real model writes a coherent beginner lesson, valid LaTeX or a useful walkthrough is **unknown** and stays pending (I6, D4, L5).

Follow the phases in order. Each item can be executed without reading chat history.

## System-evaluation report — what a `FINAL: YES` run still needs (2026-10-10)

The command exists: `python eval/run_all.py --provider real --database-url <disposable database> --output eval/results/<run-name>` (README section 9).
It has not been run end to end after the report step was added, and never with real models. `eval/report.py` marks the report `FINAL: NO` until every item holds:

| Check in the report | What is missing | Item |
|---|---|---|
| `real_models` | the real generator, verifier, embedder and reranker running on the GPU machine | A1, A2, C1 |
| `independent_judge` | `JUDGE__*` set to a model of a family other than the generator's and verifier's | A3 |
| `calibrated_thresholds` | all six thresholds calibrated with the real models (`run_all` does this on the bundled calibration split) | Phase G |
| `human_reviewed_labels` | every `eval/gold/heldout/claims.jsonl` row with `"human_reviewed": true` and `"reviewed_by"`; today the 40 labels are constructed | I1 · human |
| `real_course_data` | a real-course gold set, frozen, whose `MANIFEST.json` declares `"synthetic": false`; `run_all` builds only the bundled synthetic course today, so pointing it at a real course is a code change in `common.build_course` / `gold/build.py` | G1, G2 · human + code |
| `manifest_hashes_match`, `complete_heldout_split`, `clean_commit` | run from a committed tree, without `--limit`, without touching `eval/gold` | Phase Q item 4 |

Also open: run `backend/tests/test_slice5_demo.py` on the CI stack (it now covers the report step); a human reads the first real `system_evaluation.md` before any number is quoted.
The RAGAS-style metrics stay simplified judge-based definitions (P9); the `ragas` package is used only by `eval/course_benchmark.py`.

## Live course evaluation — what is still open (2026-10-11)

The workflow exists (README section 9, SPEC §12.4) and was exercised only with stand-in models. No live report from real models exists.

| Open item | Detail | Who |
|---|---|---|
| First real diagnostic report | Real stack up, `JUDGE__*` set to a model of another family, upload a real course, ask 20+ questions, generate a diagnostic report. Check the judge verdicts by hand on a sample before reading the numbers | A1–A3, C1 · human |
| First formal report | A reviewer annotates every selected question in the app (label, category, reference answer, pages / slides / regions / timestamps) and ticks the human review with a name. Include off-material questions, or refusal precision/recall are n/a | human |
| `FINAL: YES` conditions | real models, independent judge, calibrated thresholds for the models in use (Phase G), a committed tree, answers generated by the configured generator, no failed judge call | Phase G, Phase Q |
| Second reviewer | One name in `reviewed_by` is accepted. No inter-annotator agreement is measured | human, optional |
| Browser pass | The System evaluation page was typechecked and built, not used in a browser: annotator, region drawing on a PDF page, slide and video locations, progress polling, download links (they need the access cookie, which lasts 30 minutes between API calls) | Phase L · human |
| Automated tests | No pytest or vitest file covers `evaluation.py` or `Evaluation.tsx`; the checks are `eval/live_report.py --self-check` and a scratch API script (PROGRESS). Add `backend/tests/test_evaluation.py` before release | code |
| Report runner | Reports run in a thread of the API process; a restart fails a running report and it must be generated again. Move to the job queue if this matters | code, optional |
| Enriched answers | General-knowledge blocks of a tutor answer are not scored by any live metric (same gap as I6) | I6 |
| Personalization in a live report | It attaches the gold-course simulation, which says nothing about the evaluated course, and makes a formal report non-final unless that simulation is itself final and from the same commit | J · decision |
| Deployment | The API imports `eval/` from the repository checkout; a packaged backend without `eval/` answers 503 on the evaluation routes | Phase N |

## Test stack and the two validation tracks

Test stack (every role stays configurable in `.env`; `.env.example` holds exactly this):

| Role | Model | Family | Where | Notes |
|---|---|---|---|---|
| gen | `qwen3:4b` | qwen | Ollama | structured output; thinking blocks stripped from replies |
| verify | `gemma3:4b` | gemma | Ollama | another family than gen (cross-family, level 3 reachable) |
| vlm | `qwen2.5vl:7b` | qwen | Ollama | figure/keyframe descriptions |
| embed | `bge-m3` | bge | Ollama (`EMBED_BACKEND=endpoint`), 1024-d | **first external prerequisite** |
| rerank | `BAAI/bge-reranker-v2-m3` | bge | in-process (FlagEmbedding) | |
| asr | `large-v3` | whisper | in-process (faster-whisper) | `Systran/faster-whisper-large-v3` also valid |
| judge | not configured | — | — | separate, see Track 2 |

Ollama loads/unloads models on demand; nothing requires them to be resident together (memory need = largest single model plus the in-process reranker/Whisper/Docling).
Versions in `.env.example` are the assumed Ollama default quants (`q4_K_M`; bge-m3 `f16`): **unconfirmed** until A2 records `ollama show` / digests.

- **Track 1 — normal application validation** (needs only the stack above, no judge): Phases A–H, J, K–O and I5. Done when the real stack runs the app end to end (smoke test, real ingest, taxonomy, bank, chat, quiz, Hindi, browser, demo).
- **Track 2 — judge-based final evaluation** (needs an independent judge): I2–I4 (judge metrics, `eval/rag_eval.py` / `eval/run_all.py --provider real`) and Phase Q item 4. **PENDING** until a suitable independent model or endpoint (family other than qwen and gemma; not required to fit this machine) is selected (A3). `rag_eval` refuses to run with a judge role unset (`refused: no judge model configured`) and results stay `PENDING real-model evaluation`.
  No `llama3.3:70b` or other large judge is required for Track 1.

Rules for whoever works through this file:

- Do **not** tick an item until its evidence exists and is linked or pasted under the item.
- Do **not** modify `eval/gold/heldout/*` or existing `MANIFEST.json` entries. New gold files go in through `eval/gold/build.py freeze5`.
- Do **not** quote any number from a `PENDING` or fake-provider result as model performance.
- A change to application code made to fix something found here needs its own regression test and a re-run of Phase B.

## Legend

**Priority:** `blocker` = release cannot happen without it; `required` = needed for a validated, honest, demo-ready release; `optional` = improvement.

**Needs:** `code` = code or config change, `infra` = external hardware/services/tools, `human` = human review or labelling.

**Status values:** `done-auto` (implemented and covered by automated tests with fakes), `unvalidated` (implemented, never run for real),
`missing` (not implemented or no data), `open` (decision or procedure not yet performed).

Item format: **ID — title** · priority · needs · status, then *Why*, *Prereqs*, *Procedure*, *Evidence*, *Done when*.

---

## 0. Status snapshot

### 0.1 Implemented and automatically tested (fake models, real PostgreSQL)

Recorded in `PROGRESS.md` (last full run 2026-10-01, a different environment from the audit machine; not re-run during this audit):
backend `pytest` 448 passed / 0 failed / 0 skipped; `ruff check . ../eval` clean; `python -m app.learner` self-check; `eval/gold/build.py verify` ok;
frontend typecheck, 38 vitest tests, production build. Covered: migrations + `schema_check.sql` + snapshot, durable jobs/leases/fencing/SIGKILL resume,
PDF/PPTX/video ingest plumbing, figures, crosslinks, taxonomy build/migration/activation/review, hybrid + graph retrieval, sufficiency, grounding
fail-closed rules, learner EKF + replay, numeric sandbox, bank/verification/dedup, selection/diagnostic, grading, report, dashboard/schedule,
flashcards, Hindi fallback guards, evaluation plumbing (calibrate, rag_eval, simulate, run_all) and the end-to-end demo with fakes (`test_slice6_demo.py`).

### 0.2 Implemented but externally unvalidated

Every path that touches a real model or tool: `OpenAIChat` (JSON-schema decoding of all 15 prompts), `BgeM3Embedder`, `BgeReranker`, Docling parser,
`soffice`, `ffprobe`/`ffmpeg`, faster-whisper, PySceneDetect, VLM figure/keyframe descriptions, all six thresholds (provisional values only),
interactive visuals in chat (real generator and verifier output, every component in a browser; I7, D5, L7, M8),
voice input in chat (microphone capture in a browser, `ffprobe` on a MediaRecorder file, faster-whisper on a spoken English and Hindi question; L6, C5, M7),
question quality and blind-verification agreement, Hindi quality, every UI screen in a real browser since Slice 1, deployment on a fresh machine.

### 0.3 Incomplete or missing

Real-model calibration data, real-course gold set, human claim labels, any real-model evaluation result, a final (non-PENDING) results file,
dependency lock / pinned Python, an API/worker deployment recipe, the demo video, and decisions on the known limitations in Phase P.

### 0.4 Optional future improvements

Listed in Phase R. None is required for release.

---

## 1. Critical issues found in this audit

| # | Issue | Effect | Item |
|---|---|---|---|
| C1 **FIXED** | `.env.example` sets `ASR__NAME=faster-whisper-large-v3`, and `WhisperTranscriber` passes the name straight to `WhisperModel(name)`. faster-whisper only accepts a size name (`large-v3`), a local path, or a Hugging Face repo id containing `/` (`Systran/faster-whisper-large-v3`). | Every real video ingest fails at transcription with "Invalid model size". | A6 |
| C2 **MITIGATED** (live check pending) | Structured output is sent as `json_schema` with `strict: True` built from `model_json_schema()`. Several contracts are not strict-compatible (fields with defaults are not `required`, `NumericSpec.params` is `dict[str, tuple[float,float,float]]` → `additionalProperties` + `prefixItems`, `$defs`/`$ref`). Never tested against Ollama or vLLM. | Constrained decoding may be rejected by the server or silently ignored; `gen_question` (numeric) is the most likely to fail. | D1–D2 |
| C3 **SUPERSEDED** by the Ollama stack (judge pending, Track 2) | The judge in `.env.example` is `llama3.3:70b` (~40 GB at q4). The audit machine has 23 GB RAM and its NVIDIA driver is not loaded (`nvidia-smi` fails). | Real models cannot run on the audit machine as configured; the judge needs a remote endpoint or a smaller model of a 4th family. | A1–A3 |
| C4 **FIXED** (fresh install pending) | No dependency lock and no Python upper bound (`requires-python = ">=3.11"`); the audit machine's default `python3` is 3.14. torch / ctranslate2 / docling wheels may not exist for 3.14. | Install is not reproducible and may fail. | A4, N1 |
| C5 **PENDING** | All gold, calibration and claim-label data are templated from one synthetic 21-page PDF (`intro_ml.pdf`); `claims.jsonl` labels are constructed, not human; `crosslinks.jsonl` keyframe texts are synthetic, not VLM output. | Calibrating real models on this data and reporting heldout numbers from it would measure the template, not the system. | G1–G3, I1 |
| C6 **FIXED** | `.env.example` has `ALLOW_PROVISIONAL_THRESHOLDS=true`. | If copied to production/demo `.env`, uncalibrated thresholds are used silently in the product (eval refuses them; the app does not). | G5 |
| C7 **PARTLY FIXED** (PROGRESS fixed; tsbuildinfo pending) | `PROGRESS.md` says "Slice 6 is uncommitted"; git shows `78978b4 slice 6` committed and a clean tree. `frontend/tsconfig.tsbuildinfo` (build artefact) is tracked. | Stale record; noisy diffs. | P10 |
| C8 **PENDING** | Recorded fake-provider simulation: adaptive policy did **not** beat random/syllabus on true mastery gain (0.004 vs 0.009, CIs disjoint) and served 35.1/75 questions (bank ran dry). | If it repeats with the real bank, the personalisation claim (20 % of the score) is unsupported. | J1–J4 |

### Repository issues fixed by the Stack task (2026-10-01, uncommitted; evidence in `PROGRESS.md` → "Stack task")

- C1 ASR name: `.env.example` `ASR__NAME=large-v3`; `ModelSpec` rejects an ASR name that is not a faster-whisper size, a local path or a repo id (`tests/test_stack.py`).
- C2 structured output: `app/structured.py` audit + strict/JSON modes + one validated retry + fail closed; contract tests for all 15 prompts × both modes (`tests/test_structured.py`). Live acceptance by Ollama is still **unvalidated** (D1).
- C3 `.env.example` no longer names `llama3.3:70b`; the judge is optional and unset.
- C4 `requires-python = ">=3.11,<3.13"`, `backend/.python-version` = 3.11, ranges in `pyproject.toml`, `backend/requirements.lock` (hashes). The lock resolves and a dry-run install plans; it was **not installed** (multi-GB torch).
- C6 `ALLOW_PROVISIONAL_THRESHOLDS=false` in `.env.example` (default was already false in code); warning in `/ready`, logs, evaluation provenance and result banner.
- C7 `PROGRESS.md` records `78978b4`; `SPEC.md`, `PROGRESS.md`, `NEEDED.md` are no longer gitignored (staged, not committed).
- Found and fixed while testing: `.env.example` `PROMPT_VERSIONS` lacked `judge_relevance`, so a copy of it failed startup; `[eval]` extra listed unused `ragas`, `scipy`, `pandas` (removed).
- bge-m3 readiness (A0): `/ready` reports embedding unavailable (503 + reason) when the model is not installed; worker logs it at start; smoke test reports it.
- Judge optional (`JUDGE__*` unset): registry, provenance and `rag_eval` handle it; `complete("judge", …)` raises a clear `LLMError`.

---

## Phase A — Environment and infrastructure

**A0 — Install bge-m3 (first external prerequisite)** · blocker · infra · open
- *Why:* ingestion, retrieval, taxonomy, dedup and cross-links all embed text with bge-m3 (1024-d). Without it `/ready` returns 503 `embedding: model 'bge-m3' is not installed on the endpoint (Ollama: ollama pull bge-m3)`, `python -m app.smoke` fails `models` and `embedding`, and the worker logs an error at start.
- *Prereqs:* Ollama running at `LLM_BASE_URL` (`http://localhost:11434/v1`).
- *Procedure:* `ollama pull bge-m3`; confirm `curl -s localhost:11434/v1/models` lists `bge-m3:latest`; `curl -s localhost:11434/v1/embeddings -d '{"model":"bge-m3","input":"gradient descent"}'` returns a 1024-length vector (check length and norm ≈ 1; the code re-normalises). Record digest/size. Alternative: `EMBED_BACKEND=local` runs `BAAI/bge-m3` in-process (then `EMBED__NAME=BAAI/bge-m3`, FlagEmbedding installed).
- *Evidence:* `ollama list` line for `bge-m3`; `curl :8000/ready` showing `"embedding": "ok"`.
- *Done when:* `/ready` is 200 with embedding `ok`. Thresholds are calibrated per embedder (SPEC §2.3): changing the embedder or backend invalidates calibration (Phase G).

**A1 — Provision the Ollama host** · blocker · infra · open
- *Why:* the test stack (table above) must run on one machine. Replaces the old plan (gen 14B + verify 12B + 70B judge, ≥ 48 GB VRAM), which is no longer required.
- *Prereqs:* none.
- *Procedure:* install Ollama; a GPU is optional for functionality (slower on CPU). Disk for the four Ollama models + reranker + Whisper + Docling models: record the real sizes (`ollama list`, `du -sh $HF_HOME`). Memory: the largest single Ollama model plus in-process reranker (~2.3 GB), Whisper `large-v3` (~3 GB) and, in workers, Docling; Ollama swaps Ollama models in and out, so they need not fit together (record peak with `ollama ps`). Set `OLLAMA_MAX_LOADED_MODELS` as the hardware allows; role switches (gen ↔ verify during bank fill) cost a model load when only one fits, so measure bank-fill time.
- *Evidence:* hardware summary, `ollama --version`, `curl $LLM_BASE_URL/models`.
- *Done when:* the host is reachable from the API and worker machine.

**A2 — Pull and pin the Ollama models** · blocker · infra · open
- *Why:* SPEC §2.1 records name + version per role; results must name exact weights.
- *Prereqs:* A0, A1.
- *Procedure:* `ollama pull qwen3:4b`, `ollama pull gemma3:4b`, `ollama pull qwen2.5vl:7b` (one pull per name). `ollama show <name>` for each: confirm the quantisation matches `GEN__VERSION`/`VERIFY__VERSION`/`VLM__VERSION` (`q4_K_M` is an assumption), `EMBED__VERSION` (`f16` assumed), and record each digest here. Fix the example if different.
- *Evidence:* `ollama list` and `ollama show` output pasted here.
- *Done when:* each role's `NAME`/`VERSION` in `.env` matches a pulled artefact.

**A3 — Select the judge (Track 2 only)** · required for final evaluation, not for app validation · infra · open
- *Why:* judge-based final evaluation needs a model independent of the generator (qwen) and verifier (gemma) families (SPEC §2, §12). It is configured separately (`JUDGE__*`, commented out in `.env.example`) and nothing in the app uses it.
- *Prereqs:* none for Track 1.
- *Procedure:* choose an independent model or endpoint (a hosted or remote OpenAI-compatible endpoint, or any local non-qwen/non-gemma model that fits); the judge uses the same `LLM_BASE_URL` today, so a different endpoint needs a code change (`llm.py`: per-role base URL). A weaker judge lowers metric reliability and must be stated in results. Set `JUDGE__KIND/NAME/FAMILY/VERSION`; run one judge call.
- *Evidence:* `JUDGE__*` values; one successful `judge_relevance` call; family differs from gen and verify (`rag_eval` provenance `shares_family_with` is empty).
- *Done when:* a judge is chosen and reachable. **Until then every judge-based metric stays PENDING.**

**A4 — Python environment** · blocker · infra · open (lock generated, never installed)
- *Why:* C4 (fixed in the repository; install not yet verified).
- *Prereqs:* none.
- *Procedure:* Python 3.11 (3.12 allowed, untested; never 3.13+/3.14 until torch, ctranslate2, docling, onnxruntime publish wheels): `cd backend && python3.11 -m venv .venv && . .venv/bin/activate && pip install --require-hashes -r requirements.lock && pip install --no-deps -e .` (or `uv pip install`, see `docs/development.md`). Confirm `python -c "import docling, FlagEmbedding, faster_whisper, scenedetect, fitz, torch; print(torch.cuda.is_available())"`. After a dependency change regenerate the lock with `uv pip compile` on the target platform and re-run Phase B.
- *Evidence:* `pip freeze` equals `requirements.lock`; import line output.
- *Done when:* all imports succeed; CUDA true on a GPU host (or CPU explicitly accepted).

**A5 — System packages** · blocker · infra · open (audit machine: `soffice` present; `ffmpeg`, `ffprobe`, `psql`, `pg_dump`, Chromium missing)
- *Why:* PPTX conversion, video probe/frames, schema snapshot test, browser tests.
- *Procedure (Fedora):* `sudo dnf install ffmpeg libreoffice-impress postgresql chromium` (ffmpeg from RPM Fusion). Fonts for Hindi: `sudo dnf install google-noto-sans-devanagari-fonts`. Debian/Ubuntu: `apt install ffmpeg libreoffice-impress postgresql-client chromium fonts-noto`.
- *Evidence:* `soffice --version; ffmpeg -version | head -1; ffprobe -version | head -1; pg_dump --version; chromium --version`.
- *Done when:* every command prints a version on both the dev and the demo machine.

**A6 — ASR model name** · blocker · code (config) · **FIXED in repository; real load pending**
- *Why:* C1.
- *Done in repository:* `ASR__NAME=large-v3`; `ModelSpec` rejects invalid ASR names at startup; test `test_invalid_whisper_names_fail_at_startup`; smoke test `asr` check.
- *Pending procedure:* `python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3')"` loads (downloads ~3 GB, on CPU use `compute_type="int8"`: `WhisperTranscriber` does not pass `device`/`compute_type` yet — code change if the default fails); E3 transcribes a real video.
- *Evidence:* load output; smoke `asr` line.
- *Done when:* the smoke `asr` check passes with a real speech clip and E3 transcribes a real video.

**A7 — Database** · blocker · infra · open
- *Procedure:* `docker compose up -d db` (pgvector/pgvector:pg16), or `pgserver` per README. Prefer pgvector ≥ 0.8 for `hnsw.iterative_scan` (0.6.2 was used in tests; filtered HNSW recall unverified).
- *Evidence:* `psql $DATABASE_URL -c "select extversion from pg_extension where extname='vector'"`; `curl :8000/ready`.
- *Done when:* `/ready` returns ok with migrations applied.

**A8 — `.env` for real runs** · blocker · code (config) · open
- *Procedure:* `cp .env.example .env` (it is the Ollama stack); set `DATABASE_URL`, `PARSER__NAME` (`docling` or `pymupdf`), confirm A2 versions; keep `ALLOW_PROVISIONAL_THRESHOLDS=false` (if set true for early development, `/ready`, logs and every evaluation result carry a warning; revert before Phase G); `VERIFY_MIN_LEVEL=2` (3 is reachable: qwen vs gemma).
- *Done when:* `uvicorn app.main:app` starts (startup fails loudly on family conflict, missing prompt or invalid ASR name) and `/ready` is 200.

**A9 — Model downloads and cache** · required · infra · open
- *Why:* the reranker (~2.3 GB), Whisper large-v3 (~3 GB) and Docling layout models download on first use; Ollama models are pulled in A0/A2. A demo must not download live.
- *Procedure:* pre-warm: `python -c "from FlagEmbedding import FlagReranker; FlagReranker('BAAI/bge-reranker-v2-m3')"`, Whisper as in A6, `python -c "from docling.document_converter import DocumentConverter; DocumentConverter()"` then convert one PDF. Record `HF_HOME`.
- *Done when:* a second run with network disabled (`HF_HUB_OFFLINE=1`) still works.

**A10 — Memory budget per process** · required · infra · open
- *Why:* the API and every worker load bge-m3 + reranker in-process (and Whisper/Docling in workers). Two workers + API ≈ 3 copies.
- *Procedure:* start API + 1 worker, ingest one PDF, record RSS (`ps -o rss,cmd -C python`); decide worker count.
- *Done when:* worker count and RAM/VRAM need recorded in README.

## Phase B — Baseline automated checks on the target machine

**B1 — Backend suite** · blocker · infra · done-auto (recorded elsewhere; re-run required here)
- *Procedure:* `cd backend && TEST_DATABASE_URL=... PGHOST=... PGUSER=postgres pytest -q`.
- *Evidence:* summary line. *Done when:* the count recorded in `PROGRESS.md` → "Tutor lessons" (691, or more) passed, 0 failed. One test (`test_real_katex_decides_what_is_valid`) is skipped when node or `frontend/node_modules/katex` is missing: run `npm ci` in `frontend/` first so that 0 are skipped.

**B2 — Lint, learner self-check, gold verify** · blocker · infra · done-auto
- *Procedure:* `ruff check . ../eval && python -m app.learner && python ../eval/gold/build.py verify`.
- *Done when:* `All checks passed!`, self-check passed, `ok`.

**B3 — Frontend checks** · blocker · infra · done-auto
- *Procedure:* `cd frontend && npm ci && npm run typecheck && npm test && npm run build`.
- *Done when:* clean, 68+ tests pass, build ok. `frontend/node_modules/katex` must exist for the server-side formula check (`python -m app.mathcheck '\frac{a}{b}'` from `backend/` prints `ok`).

## Phase C — Model and tool smoke tests

**C0 — Real-stack smoke test** · blocker · infra · **command implemented (tested with fakes); real run pending**
- *Procedure:* `cd backend && python -m app.smoke --audio <short speech clip>` (`--json` for a machine-readable record). Checks: Ollama reachable; gen, verify, vlm, embed installed (judge not required); reranker/Whisper packages importable; one structured generator response (`extract_concepts`); one verifier response with a family different from the generator's (`sufficiency`); one vision description (`describe_figure`, generated chart); one embedding with 1024 dimensions; one rerank (relevant above irrelevant); one Whisper transcription.
- *Evidence:* the printed table (or JSON) pasted here. Run in this environment (no Ollama, no FlagEmbedding): every check FAILED with a clear reason, exit 1 — see `PROGRESS.md`.
- *Done when:* exit 0 on the real stack. It proves plumbing and output shape only, not quality.

**C1 — Endpoint reachability per role** · blocker · infra · unvalidated (covered by C0 `ollama`, `models`, `generator`, `verifier`, `vision`)
**C2 — Embedder and reranker** · blocker · infra · unvalidated (covered by C0 `embedding`, `reranker`; the Hindi ranking check is still manual)
- *Procedure:* `python -c "from app.llm import BgeReranker, EndpointEmbedder, openai_client; from app.config import Settings; s=Settings(); e=EndpointEmbedder(openai_client(s),'bge-m3'); v=e.embed(['gradient descent','GD']); print(len(v[0])); r=BgeReranker('BAAI/bge-reranker-v2-m3'); print(r.score('what is GD?',['Gradient descent minimises loss.','Paris is in France.']))"`.
- *Done when:* dim 1024; relevant passage scores higher; Hindi query (`'ग्रेडिएंट डिसेंट क्या है'`) also ranks the right passage first.

**C3 — VLM image input** · blocker · infra · unvalidated
- *Why:* images are sent as `data:image/png;base64` parts; Ollama/vLLM support differs.
- *Procedure:* one `Models.complete("vlm","describe_figure",…, FigureDescription, images=[png])` on a real chart crop.
- *Done when:* valid `FigureDescription` naming axes/labels visible in the image.

**C4 — Tools** · blocker · infra · unvalidated
- *Procedure:* `soffice --headless --convert-to pdf deck.pptx`; `ffprobe -show_format lecture.mp4`; `ffmpeg -ss 10 -i lecture.mp4 -frames:v 1 f.png`; `scenedetect -i lecture.mp4 detect-content list-scenes`; Whisper on 60 s of audio.
- *Done when:* each produces output; record times.

**C5 — Voice transcription with faster-whisper** · required · infra + human · unvalidated (2026-10-09)
- *Procedure:* upload real MediaRecorder files (from L6) of a 5 s, a 60 s and a 180 s question in English and in Hindi. Record: `ffprobe` accepts each container and the measured duration is right; the worker log shows one `transcribe_voice` job each; time from upload to transcript on the target hardware (CPU `int8` and GPU); the transcript and `detected_language` (`auto` on Hindi, on English, on a mixed sentence); a silent recording gives "No speech was detected".
- *Check the rows:* `voice_transcriptions` has `asr_model_id`, `duration_seconds`, `sha256`, and `audio_deleted_at` set with the file gone (`VOICE_DELETE_AUDIO=true`) or the file present (`false`); the sent message has `chat_messages.voice_transcription_id`; `learner_events` has no row from the transcription itself.
- *Done when:* transcripts are usable without heavy editing in both languages and the latency is recorded (M4).

## Phase D — Prompts and structured JSON output

**D1 — Strict-schema compatibility** · blocker · code + infra · **implemented and tested statically; live acceptance pending**
- *Done in repository:* every prompt's schema is audited against the subset Ollama's grammar converter handles (`python -m app.structured`; `app/structured.py`). Strict mode (`response_format=json_schema`, every property required, `additionalProperties: false`, defaults removed) is used when the audit passes; otherwise `json_object` mode with the schema appended to the prompt. Both modes validate with Pydantic, retry once with the validation error, and fail closed (`InvalidOutput`). `STRUCTURED_OUTPUT=json` forces the fallback. Contract tests: `tests/test_structured.py` (103 tests: 15 prompts × both modes × valid / retry / fail-closed, run key includes the mode).
- *Audit result (static, conservative):*

| Prompt | Schema | Mode (`auto`) | Reason |
|---|---|---|---|
| extract_concepts | UnitConcepts | strict | `concepts` default `[]` made required |
| canonicalize | CanonicalConcept | strict | |
| group_topics | TopicGroups | strict | |
| propose_prereqs | PrereqProposals | strict | property named `items` is safe |
| verify_prereqs | EdgeVerdicts | strict | `confidence` 0–1 is advisory in the grammar, enforced by Pydantic |
| answer | DraftAnswer | strict | |
| verify_claims | ClaimVerdicts | strict | |
| sufficiency | SufficiencyCheck | strict | |
| gen_question | GeneratedQuestion | **json** | `NumericSpec.params` is `dict[str, tuple[float,float,float]]`: free-form object + `prefixItems` |
| blind_answer | BlindAnswer | strict | |
| mark_keypoints | KeyPointMarks | strict | |
| pick_misconception | MisconceptionPick | strict | nullable int |
| describe_figure | FigureDescription | **json** | `maxLength=4000` (a bound above 1000 is treated as a grammar-size risk) |
| translate | TranslatedClaims | strict | |
| judge_relevance | RelevanceVerdicts | strict | |
| classify_query | QueryClass | strict | enum + boolean |
| tutor_answer | DraftLesson | strict | 13 required arrays, three item types via `$defs`; the largest schema of the app, so the most likely to hit a grammar limit; LaTeX backslashes: see D4 |
| verify_enrichment | FactVerdicts | strict | idx + enum |
| repair_lesson | RepairedLesson | strict | idx + text |
| repair_equation | RepairedMath | strict | one string |

- *Not verified:* that a real Ollama version accepts each strict schema, enforces `minLength`/`maxItems`/`minimum`, or ignores `strict`; that the 1000 bound is right; qwen3 behaviour with native `format` + `think=false` on the real stack (**FIXED in code 2026-10-02**: Ollama chat uses native `/api/chat`, `think=false`, schema in `format`; the earlier `/v1` path was confirmed to ignore `/no_think` and return empty content; the live re-run through the app is still **unvalidated** — see D1b).
- *Procedure:* for each schema run the smoke test or one `Models.complete`; record accepted? first-try valid? per mode; if Ollama rejects a strict schema, add it to the fallback (tighten `unsupported()`), or set `STRUCTURED_OUTPUT=json`.
- *Done when:* every schema decodes on the real stack in the chosen mode, with the table above updated from real runs.

**D1b — Ollama native chat on the real stack** · blocker · unvalidated (code done 2026-10-02, tested with a mocked HTTP server only)
- *Why:* `/v1/chat/completions` ignored `/no_think`; qwen3:4b spent the output budget on reasoning, returned empty content and the taxonomy build timed out. Native `/api/chat` with `think=false` is confirmed to work by hand.
- *Procedure:* `python -m app.smoke`; then a taxonomy build on a real course. Confirm: `ollama show qwen3:4b` lists `thinking`; no `reasoning only` / `empty content` errors; a deliberately short `GEN__TIMEOUT_SECONDS` build that times out is retried and does not redo completed `model_runs`. Record per-role `NUM_CTX` / `NUM_PREDICT` / timeout that suffice (taxonomy prompts are the largest) and the Ollama version.
- *Not verified:* that `format` schemas of every prompt are accepted by the installed Ollama version; that `think=false` is accepted by gemma3 / qwen2.5vl (it is only sent to models whose `/api/show` capabilities include `thinking`); that 8192 / 4096 defaults fit the taxonomy prompts.

**D2 — Per-prompt validation with real models** · blocker · human + infra · unvalidated
- *Procedure:* run each prompt on ≥ 10 real inputs from the real course (E1–E4). Query `model_runs` for status: `SELECT p.name, r.status, count(*) FROM model_runs r JOIN prompts p ON p.id=r.prompt_id GROUP BY 1,2`. A human reads ≥ 10 outputs per prompt.
- *Done when:* invalid-after-retry rate < 2 % per prompt and the reviewer accepts the content; any template change bumps the version (`*.v2.txt` + `PROMPT_VERSIONS`).

| Prompt | Role | Output schema | What the reviewer checks |
|---|---|---|---|
| `extract_concepts` | gen | `UnitConcepts` | 0–5 real concepts, correct role, no boilerplate concepts |
| `canonicalize` | gen | `CanonicalConcept` | picks a member name, definition faithful |
| `group_topics` | gen | `TopicGroups` | every concept placed once, sensible topics |
| `propose_prereqs` | gen | `PrereqProposals` | names match concepts/aliases exactly |
| `verify_prereqs` | verify | `EdgeVerdicts` | one verdict per idx, direction right, evidence ids from pack |
| `answer` | gen | `DraftAnswer` | claims cite `[U<id>]` from context only; outside flag respected |
| `verify_claims` | verify (judge in eval) | `ClaimVerdicts` | one verdict per idx; supporting ids ⊆ citations |
| `sufficiency` | verify | `SufficiencyCheck` | says no for off-material |
| `gen_question` | gen | `GeneratedQuestion` | MCQ 4 options/1 correct/named misconceptions; rubric cited; numeric solver passes sandbox |
| `blind_answer` | verify | `BlindAnswer` | answers without the key; honest "not answerable" |
| `mark_keypoints` | verify | `KeyPointMarks` | marks match a human marker |
| `pick_misconception` | verify | `MisconceptionPick` | null when none fits |
| `describe_figure` | vlm | `FigureDescription` | no hallucinated values |
| `translate` | gen | `TranslatedClaims` | see Phase K |
| `judge_relevance` | judge | `RelevanceVerdicts` | agreement with a human on 20 items |
| `classify_query` | verify | `QueryClass` | see I6: `full` / `brief` / `none` and `related` against a human label |
| `tutor_answer` (v3) | gen | `DraftLesson` | see I6: a narrow question stays short, a broad one is taught from first principles, unused parts are empty, the points of a part read as one explanation, no formula inside a point, `outside` points do not repeat `source` points, `source` points cite real passages, equations valid with every symbol explained, walkthroughs use listed figure ids and do not paraphrase the description |
| `repair_lesson` | gen | `RepairedLesson` | one text per idx, nothing added or removed, only links and references changed |
| `repair_equation` | gen | `RepairedMath` | the same formula, valid in KaTeX, raw LaTeX without delimiters |
| `verify_enrichment` | verify | `FactVerdicts` | see I6: wrong general-knowledge blocks are rejected, correct ones are not; one verdict per idx |

**D3 — Determinism and reuse** · required · infra · unvalidated
- *Why:* SPEC §2.1 run reuse assumes temperature 0 + seed gives stable output; some servers ignore `seed`.
- *Procedure:* run the same taxonomy build twice; compare concept sets; confirm second run reuses `model_runs` (`reused=True`).
- *Done when:* variance recorded and accepted.

**D4 — LaTeX through JSON with real models** · required · infra + human · unvalidated (the JSON handling is tested with fakes only)
- *Why:* tutor answers carry LaTeX inside JSON strings. A model that writes `\frac` instead of `\\frac` produces an invalid escape or, for commands starting with `b f n r t`, a valid one that parses to a control character. `llm._json_text` handles both before parsing: inside `$...$` a single backslash followed by exactly a known LaTeX command name is doubled (`\nabla`, `\neq`, `\nu`, `\theta`, `\rho`, `\frac`, `\beta`), and any invalid escape is doubled anywhere. Nothing is repaired after parsing. Known limits: a command outside `$...$` that starts with `b f n r t` is not protected; a real line break inside math directly followed by a word that spells a command (`$$a\nu = 1$$` meant as a break + `u`) is read as the command; the command list is finite. Whether strict (grammar-constrained) decoding makes qwen3 double its backslashes is unknown.
- *Typed math blocks (SPEC §8.2):* formulas are now `latex` / `symbol` fields of the lesson, protected by the same pass over the whole field (no `$` needed), validated with KaTeX on the server (`KATEX_DIR`, node) and again in the browser, repaired once (`repair_equation`), else replaced by the explanation. Unknown on real models: how often qwen3 still writes a formula inside a point's text (then the old `$...$` path applies), how often the repair succeeds, whether the "explanation" is really understandable without the formula, and whether a multi-line formula (`\\` line breaks, `aligned`) survives a model that writes single backslashes (`\\` then parses to one backslash).
- *Procedure:* 30 real chat answers that need equations (fractions, Greek letters, matrices, `\nabla`, `\neq`, an aligned derivation); read the raw `model_runs.output` and the rendered answer. From `answers.lesson` count the `status` of every math block (`valid`, `repaired`, `fallback`, `unchecked`), formulas left inside point texts, and visibly broken formulas.
- *Done when:* the fallback rate and the broken-formula rate are recorded and accepted, or the handling / prompt (`tutor_answer.v4`, `repair_equation.v2`) is changed with a test. `unchecked` must be 0 on the demo machine (node and `frontend/node_modules/katex` present).

**D5 — Interactive visual prompts with real models** · required · infra + human · unvalidated (2026-10-10: static checks and a fake provider only)
- *Why:* `interactive_visual` asks for one large object (`DraftVisual`, sent as a strict JSON schema: an `anyOf` for the nullable parts, 13 enum values). Whether Ollama's grammar accepts it, how long it takes, and whether qwen3 keeps to the approved operators and ids is unknown.
- *Procedure:* `python -m app.structured` (both prompts `strict`); then 30 real chat answers of mixed kinds. From `model_runs` count for `interactive_visual`: invalid output after the retry, `decision` values, component types; from `answer_visuals`: `status` and `reason`.
- *Done when:* the invalid-output rate, the code-rejection reasons and the latency are recorded and accepted, or the prompt is changed (`interactive_visual.v2`) or `STRUCTURED_OUTPUT=json` is needed for it and noted.

## Phase E — Real ingestion

Prepare one real course: a textbook/lecture-notes PDF (≥ 50 pages, with figures and tables), a PPTX deck (≥ 20 slides, with diagrams), a lecture video
(10–40 min, slides visible) and at least one image-heavy page. Content must be licensed for use and redistribution in the demo. Record the files and sha256 here.

**E0 — Select and license the real course material** · blocker · human · missing

**E1 — Textbook PDF via Docling** · blocker · infra + human · unvalidated
- *Procedure:* upload via UI or `curl -F file=@book.pdf :8000/courses/<id>/sources`; run `python -m app.worker`.
- *Evidence:* ingest time, unit count, table units, `SELECT modality, origin, count(*) FROM content_units WHERE source_id=… GROUP BY 1,2`; 20 random citations opened, bbox checked by eye.
- *Done when:* ≥ 18/20 bboxes cover the right text; tables render as Markdown; no page lost (`page_count` equals PDF pages).

**E2 — PPTX via LibreOffice** · blocker · infra + human · unvalidated
- *Done when:* converted PDF page N = slide N for every slide; slide-render descriptions exist for diagram slides, skipped for text-only slides; fonts render (no tofu).

**E3 — Video via ffmpeg + Whisper + SceneDetect** · blocker · infra + human · unvalidated
- *Prereqs:* A6.
- *Done when:* segments follow slide changes (spot-check 10), no segment > 120 s, 10 random transcript citations seek within ±15 s of the spoken words, keyframe descriptions match the frame.

**E4 — Figures and images** · required · infra + human · unvalidated
- *Procedure:* compare Docling picture boxes and the PyMuPDF heuristic (40 pt / 1 % / 90 % filters) on the real PDF; read 20 VLM descriptions.
- *Done when:* recall of real figures ≥ 80 % on a hand count; no hallucinated numbers in sampled descriptions; a diagram-only question retrieves a figure unit.

**E5 — Cross-modal links** · required · infra + human · unvalidated
- *Prereqs:* G (crosslink threshold).
- *Done when:* ≥ 80 % of sampled keyframe→slide links point at the right slide; linked chip switches modality in the UI.

**E6 — Ingest failure paths with real tools** · required · infra · unvalidated
- *Procedure:* corrupt PDF, password PDF, PPTX that `soffice` cannot convert, truncated MP4, video > `MAX_VIDEO_SECONDS`.
- *Done when:* each ends `failed` with a readable `last_error`, no retrievable units, retry works after fixing.

**E7 — Ingest timing** · required · infra · unvalidated
- *Done when:* wall time per page, per slide and per video minute recorded; total for the demo course known (used for O2).

**E8 — Video ingestion: reproduce the remote `IndexError` and validate the defensive handling with real media** · required · infra · unvalidated (2026-10-13: deterministic fakes only; the root cause is not proven)
- *Why:* a video upload on another machine failed with `IndexError: tuple index out of range`. The local audit (PROGRESS → "Video ingestion: defensive media handling") found that a video without an audio track was still sent to faster-whisper, and added a typed `MediaError` with a stage. No real tool ran locally.
- *Procedure on the failing machine, with the same file:*
  1. Deploy this change, upload the file again. Record the course-page text and `sources.error`: it must end with `[stage=...; retryable=...; source=N; ...]`. If a `cause=Type@file.py:line` is present, copy it and the worker traceback (`job N (ingest_source) failed`) here.
  2. `ffprobe -v error -print_format json -show_format -show_streams <file>`: record the streams (`codec_type`, `avg_frame_rate`, `disposition.attached_pic`) and `format.duration`. Confirm or reject the "no audio track" explanation.
  3. If the stage is `scene_detection` or `frame_extraction`, record the PySceneDetect and OpenCV versions and the ffmpeg version.
- *Real-media matrix (real ffprobe, ffmpeg, faster-whisper, PySceneDetect):* MP4 and WebM with audio and picture; a silent screen recording (expected: ready, keyframe units only, no Whisper call in the log); an audio-only `.mp4` and a song with cover art (expected: 422 at upload); a MediaRecorder WebM without a container duration (expected: accepted through a stream duration, or a clear 422); a truncated MP4 (expected: 422, or a `probe`/`transcription` error with a stage); a video with an audio track that contains no speech (expected: ready, keyframes only); a variable-frame-rate phone recording; a valid MP4 and a valid WebM renamed without an extension (expected: accepted, plays in the viewer).
- *Evidence:* the table of file, expected, observed, stored error text. No path and no raw exception message in any stored error.
- *Open by design:* `retryable=no` does not stop the automatic retries; the file picker still filters by extension (drag-and-drop or "All files" is needed for a file without one); a PDF or PPTX without its extension is still refused; a failed frame still fails the whole video.

## Phase F — Real taxonomy

**F1 — Build on the real course and manual scan** · blocker · human · unvalidated (SPEC §14 slice 2 "done when")
- *Procedure:* `GET /courses/{id}/taxonomy`; reviewer lists duplicate synonyms, wrong concepts, wrong topics, wrong prerequisite edges.
- *Done when:* no duplicate synonyms; DAG holds (DB-enforced); untagged/needs-review fractions and size warnings recorded; reviewer notes saved.

**F2 — Rebuild after adding a source** · required · infra · unvalidated
- *Done when:* version 2 with a migration table; a student's mastery carries over; spurious `split`s from the Jaccard ≥ 0.3 rule checked (known risk, P3).

**F3 — Review screen round trip on real data** · required · human · unvalidated
- *Done when:* rename/merge/split/delete/tag edits produce a candidate, activation carries state, failed activation keeps old version serving.

**F4 — Retry the failed first build (2026-10-05 diagnostics)** · blocker · infra · unvalidated
- *Context:* build job 2 (course 1, version 1) died after 5 attempts. On each attempt, one `verify_prereqs` batch on gemma3:4b failed with `Ollama /api/chat returned 500: prediction aborted, token repeat limit reached`. Fixed in code (`PROGRESS.md` → "Taxonomy build failure fix"): that batch now fails closed.
- *Procedure:* first confirm the job row, which the bundle does not contain: `SELECT id, kind, course_id, taxonomy_version_id, status, attempts, last_error FROM jobs WHERE id = 2` must show `build_taxonomy`, course 1, version 1, `dead`. Restart the worker and the API on the fixed code. Then run `POST /jobs/2/retry`. No re-upload: the sources and ingested units are kept. Watch `GET /courses/1` until the state is `ready`.
- *Done when:* job 2 `succeeded`; version 1 `activated`; course 1 `ready`. Record the version warning that names the failed batch, and the count of `verify` runs with status `invalid_output`.
- *Also record:* how many batches loop. If many batches loop, the verifier model or prompt needs attention: those batches lose all their candidate edges. The repeated token is unknown, because no Ollama log was collected (`journalctl --since=60m` failed: use `--since "-60m"`). The diagnostics script queries non-existent columns (`jobs.stage`, `job_attempts.id`, `sources.status`, `ce.id`), so `jobs.last_error` and the attempt log are not in the bundle: fix the queries.
- *Open:* embedding runs are not reused by input hash, so each retry re-embeds (6 runs, ~5 s). This is cheap; it is not changed.

## Phase G — Calibration (real models)

Current calibration files are synthetic (C5). The calibrate tool and splits are correct; the data is not representative.

**G1 — Real calibration data** · blocker · human · missing
- *Why:* thresholds depend on the real score distributions.
- *Procedure:* from the real course (not used for heldout): `rag.jsonl` ≥ 50 (≈ 20 % off-material), `synonyms.jsonl` (synonym pairs + hard negatives + candidate→canonical matches from F1), `prereqs.jsonl` (≥ 40 labelled pairs), `crosslinks.jsonl` (real VLM keyframe text vs real slide text, ≥ 40 pairs), `dedup.jsonl` (real bank paraphrases vs distinct stems, ≥ 40). Written by a human or human-reviewed. Add as new files (e.g. `eval/gold/real/calibration/…`) and freeze with `build.py freeze5` (extend `build.py` for the new path — code change).
- *Done when:* files exist, are frozen in `MANIFEST.json`, and the labeller is recorded.

**G2 — Real-course heldout split** · blocker · human · missing
- *Procedure:* before any tuning on the real course: `heldout/rag.jsonl` ≥ 60 (≥ 8 per type, ~20 % off-material) with gold page/slide/timestamp (+ bbox where possible), `prereqs.jsonl`, `synonyms.jsonl`. Freeze immediately.
- *Done when:* frozen; written before G4 runs.

**G3 — Keep the synthetic corpus as plumbing only** · required · human · open
- *Done when:* decision recorded: synthetic `intro_ml` results are reported as a secondary, clearly-labelled sanity set or not at all.

**G4 — Run calibration for all six thresholds** · blocker · infra · missing
- *Procedure:* `python eval/calibrate.py cluster_distance <synonyms>`, `tag_min_cosine <synonyms>`, `edge_confidence <prereqs>`, `crosslink_cosine <crosslinks>`, `dedup_stem_cosine <dedup>`, `sufficiency <rag> --course-id <real calibration course>`.
- *Evidence:* `SELECT name, model_id, value, method, metrics FROM thresholds WHERE active`.
- *Done when:* six active `calibrated` rows for the configured models; quantile distributions show separation (record if they do not).

**G5 — Provisional thresholds off** · blocker · code (config) · **FIXED default; calibrated rebuild pending**
- *Done in repository:* `ALLOW_PROVISIONAL_THRESHOLDS=false` in `.env.example` and by default in code; when set true, `/ready` (`warnings`), API/worker logs, evaluation provenance (`warnings`, `allow_provisional_thresholds`) and the result banner all show `ALLOW_PROVISIONAL_THRESHOLDS=true: …` (tests in `tests/test_stack.py`).
- *Pending procedure:* with the flag false and no calibrated rows, features that need a threshold fail loudly (SPEC §2.3): calibrate (G4) before building a real course; rebuild taxonomy and bank under calibrated values.
- *Done when:* the app runs with the flag false on the real stack; no decision row references a provisional threshold id.

## Phase H — Assessment with real models

**H1 — Real bank fill** · blocker · infra · unvalidated
- *Done when:* fill completes; time recorded (30–80 concepts × up to 18 cells); counts per type/difficulty; % cells reaching `BANK_QUESTIONS_PER_CELL`.

**H2 — Question quality review** · blocker · human · unvalidated
- *Procedure:* a subject reviewer rates ≥ 50 verified questions (≥ 15 per type): correct key, plausible distractors, named misconception makes sense, rubric cited and fair, numeric solver correct (check 3 variants by hand), source citation correct.
- *Done when:* ≥ 90 % of served questions acceptable; rejected-question reasons (`questions.reason`) read and summarised.

**H3 — Blind-verification agreement** · required · human · unvalidated
- *Done when:* verifier pass/fail compared with H2 human verdicts; false-pass rate recorded.

**H4 — Short-answer marking** · required · human · unvalidated
- *Procedure:* 30 student-style answers marked by a human and by `mark_keypoints`.
- *Done when:* agreement (κ or accuracy) recorded; misconception picks spot-checked.

**H5 — Numeric sandbox with real generator output** · required · infra · unvalidated
- *Done when:* sandbox rejection rate and reasons recorded; no escape (reviewer reads 20 solvers).

## Phase I — RAG, grounding, citation and refusal evaluation

**I1 — Human claim labels** · blocker · human · missing
- *Why:* current `claims.jsonl` is constructed (C5); SPEC §12.1 requires human labels of real system claims, labelled blind to the system verdict.
- *Procedure:* run the system on the real heldout questions; sample ≥ 150 shown + dropped claims; two labellers label supported/partial/unsupported/contradicted without seeing verdicts; adjudicate; record inter-annotator κ. Save as a new frozen file (do not edit the existing heldout file).
- *Done when:* file frozen, labeller ids and κ recorded.

**I2 — Real heldout evaluation run** · blocker · infra · missing (**Track 2: needs the judge, A3**; without one `rag_eval` refuses and nothing is written)
- *Prereqs:* G4, G5, I1, H1, A3.
- *Procedure:* `python eval/run_all.py --provider real` (extend `run_all`/`common.build_course` to ingest the real course instead of `intro_ml.pdf` — code change).
- *Evidence:* `eval/results/rag_*.json/.md`, `simulate_*.json/.md` with `status` not PENDING, provenance (commit, manifest hashes, models, thresholds, seeds).
- *Done when:* results exist with no provisional thresholds, split heldout, provider real, clean git tree.

**I3 — Ablations and refusal** · required · infra · missing
- *Done when:* vector/hybrid/rerank/full table with CIs; refusal P/R/F1; per-type breakdown; weak results reported as found.

**I4 — Judge validity** · required · human · missing (Track 2, A3)
- *Done when:* judge-vs-human κ on the labelled subset reported; judge family flagged if shared.

**I5 — Manual grounding spot-check** · required · human · unvalidated
- *Done when:* 30 real answers read: every shown claim supported by its chips; no outside knowledge leaks with the flag off; refusals justified.

**I6 — Enriched tutor validation** · blocker for the tutor claim · human + infra · missing
- *Why:* `POST /chat` now runs the enriched path (SPEC §7.1, §8.1). No evaluation measures it: `rag_eval` and calibration use the strict path on purpose, so I2–I4 say nothing about categories or enrichment. Fake models prove plumbing only.
- *Prereqs:* E, F, G4 (the `sufficiency` threshold still gates coverage).
- *Procedure:* on the real course write ≥ 60 questions with a human category label (≥ 12 per category; `course_mentioned` = the material names the topic in one or two places). Run chat; record the confusion matrix of `retrievals.category` and of the final `answers.category`. A subject reviewer reads ≥ 40 answers: every `source` block backed by its chips; every `outside` block correct and really absent from the material; equations right and symbols explained; no course citation on general knowledge; diagrams belong to the answer. Record how often strong exact-term evidence overrode the verifier (`evidence.coverage = 'none'` with `category = 'course_mentioned'`) and whether that was right. **Enriched-claim check:** for every general-knowledge block the generator wrote, a subject reviewer labels it correct / wrong; record the `verify_enrichment` confusion matrix (wrong blocks shown, correct blocks dropped) from `answer_claims.enrichment_verdict`, and how often the check failed closed (`enrichment_verification_id IS NULL`). **Classification failures:** count `retrievals.evidence->>'classification' = 'failed'` and confirm each was answered strictly. **Exact terms:** for `evidence.exact_terms`, record how often a phrase / heading / title match was right, and how often a common phrase protected irrelevant units. **Lesson quality (SPEC §8.2):** on ≥ 20 broad and ≥ 20 narrow questions the reviewer marks: a narrow question answered with more than it needs; a broad one that skips a prerequisite, uses a term before defining it or misses a step; parts filled for show; points that do not read as one explanation when joined; additional knowledge that repeats course points. **Repair:** for every answer with `answers.repair_run_id`, read `answer_claims.text` against `shown_text`: did the rewording add or lose meaning (the re-check is the verifier's judgement, P20), and does the part read coherently now; count repairs ignored by code and why (API log `lesson repair`). **Walkthroughs:** for ≥ 15 answers with a course figure: the walkthrough matches the image, adds something to the stored description, and the cited surrounding text is really about that figure; count walkthroughs dropped by code (unlisted id, copied description) and by the verifier.
- *Evidence:* the labelled file (frozen like other gold), the confusion matrices, the reviewer's sheet.
- *Done when:* off-topic recall and `course_related`-vs-`course_mentioned` accuracy recorded; no general-knowledge block shown as course material in the sample; wrong `outside` blocks counted and the rate accepted or the prompt bumped. The rate of wrong general-knowledge blocks that passed `verify_enrichment` is recorded and accepted, or the prompt is bumped.

**I7 — Interactive visual validation** · required · human + infra · missing
- *Why:* a visual is shown when code validates it and the verifier calls it `supported`. Neither says that it is useful or right; the verifier's check is a model's judgement.
- *Procedure:* on the real course, >= 40 answered questions (narrow facts, processes, comparisons, formulas with a parameter, state machines, questions with a course figure). A subject reviewer marks each shown visual: every label, relation, value and formula correct and present in the answer; the component fits; it adds something the text does not; course parts carry the right chips and general knowledge is tagged; the text version says the same. Record: visuals shown for questions that did not need one, `none` for questions that did, `static_fallback` decisions that an approved component could have shown, a trusted course figure ignored in favour of a new drawing, and the `verify_visual` confusion matrix (wrong visuals shown, right ones rejected) from `verifications` with `target_kind = 'interactive_visual'`.
- *Done when:* the rates are recorded and accepted, or the prompts or rules are changed.

## Phase J — Learner model and adaptive policy

**J1 — Simulation on the real bank** · blocker · infra · missing
- *Procedure:* part of I2 (`simulate_*`), 30+ students × 5 sessions × 15 questions, heldout seeds.
- *Done when:* adaptive vs random vs syllabus with paired CIs reported, whatever the outcome.

**J2 — Investigate the fake-provider negative result** · required · code (maybe) + human · open
- *Why:* C8; adaptive served fewer questions because the bank ran dry under dedup.
- *Procedure:* on dev seeds 0–999 only, check bank depth per concept, `dedup_stem_cosine`, and the selection priority. Any learner/policy change → new `learner_params` version, tuned on dev seeds only.
- *Done when:* cause written down; any change documented as made before (not after) the heldout run, or the report states it.

**J3 — Learner parameter sanity** · required · human · open
- *Done when:* params v1 kept or replaced by a dev-seed-tuned v2 with rationale; `python -m app.learner` still passes.

**J4 — Live learner walkthrough** · required · human · unvalidated
- *Done when:* real diagnostic branches from roots; distractor lowers mastery and shows misconception in report; second quiz repeats nothing; `replay` equals projection on the real DB (`learner.replay_mismatches`).

**J5 — Optional LLM-persona students** · optional · code · missing (SPEC §12.3 optional).

## Phase K — Hindi

**K1 — Translation quality review** · required · human · unvalidated
- *Procedure:* a fluent Hindi reader reviews ≥ 30 translated answers against English: meaning, technical terminology, numbers, units, definitions, register.
- *Done when:* ≥ 90 % faithful; failures listed; prompt bumped to v2 if needed.

**K2 — Faithfulness guard limits** · required · human · open
- *Why:* current checks (Devanagari present, numbers kept, no `[U<id>]`) do not detect wrong meaning.
- *Done when:* accepted as a known limitation in the release notes, or a back-translation/verify check added (code).

**K3 — Hindi queries** · optional · human · unvalidated
- *Done when:* 10 Hindi questions retrieve the right English passages (bge-m3 is multilingual).

**K5 — Hindi with enriched answers** · required · human · unvalidated
- *Why:* `translate.v1` was written for one-sentence course claims. It now receives multi-line Markdown blocks with LaTeX, including general-knowledge blocks. The guards (Devanagari present, numbers kept, no labels) still apply and fail closed to English; nothing checks that LaTeX survived.
- *Lesson model:* translation is still per shown claim, so lesson prose is translated and the lesson structure is unchanged. The typed fields of a math block (explanation, symbol meanings) and of a diagram walkthrough (components, flow, takeaway) are **not** translated: a Hindi lesson shows them in English (P23).
- *Done when:* 20 enriched answers translated on the real stack: formulas intact, parts readable; or the translate prompt is bumped (v2), the typed fields are translated too, or enriched blocks are left in English.

**K4 — Rendering** · required · infra · unvalidated
- *Done when:* Devanagari renders in the browser and in the demo recording (fonts from A5).

## Phase L — Browser and UI

Last browser run was Slice 1 only. Screens since then were checked by typecheck, unit tests and build.

**L1 — Every screen with the real stack** · blocker · infra + human · unvalidated
- *Procedure:* Chromium + playwright (or manual): Upload (progress, retry, warnings), Chat (chips per modality, PDF bbox, slide, video seek, AI-description label, linked chip, refusal, micro-check), Quiz, Report ("Practice these"), Dashboard (schedule, exam warning, map), Flashcards, Course map, Review (split/merge forms), Hindi + "Show English", student bar/intake.
- *Evidence:* screenshots per screen, console free of errors.
- *Done when:* all flows of `docs/demo.md` work by hand.

**L5 — Tutor rendering in a browser** · blocker · infra + human · unvalidated (node tests of the renderer only; no browser was available)
- *Lesson rendering (SPEC §11.2):* one narrow and one broad question per category. Check: part headings in reading order; each block is one paragraph; the "Additional knowledge" box inside a part and its level; chips under course paragraphs open the citation panel; numbered working steps; a display and an inline math block, its explanation and symbol list; a block with `status: fallback` shows only the explanation; a diagram walkthrough beside its figure at 1280 px and stacked at 360 px; the figure opens the citation panel and is not repeated in "Course diagrams and citations"; the outside-scope box for a `course_related` lesson.
- *Procedure:* in Chrome and Firefox, ask one question per category. Check: the four blocks and their labels (strict answers); section headings; inline and display KaTeX; a long display equation, a wide matrix, a table and a code block at 360 px width (each scrolls inside its box, the page does not scroll sideways); KaTeX fonts load (`katex.min.css` is bundled); a diagram shows its image, file and page, and its "AI description" label, and opens the citation panel; dark mode contrast; Hindi + "Show English" on a Markdown answer; an answer containing `<script>` or a Markdown image shows neither.
- *Done when:* screenshots per case, console free of errors.

**L6 — Voice input with a real microphone and browser** · required · infra + human · unvalidated (2026-10-09: compile, typecheck and build only; no test exists)
- *Why:* `VoiceInput.tsx` has never run in a browser, and `MediaRecorder` output differs per browser (WebM/Opus in Chrome and Firefox, MP4/AAC in Safari, no duration in the header).
- *Prereqs:* API, worker with the `ASR__*` model loaded (A6, C5), `ffprobe` on the API host, a page on `localhost` or `https`.
- *Procedure:* in Chrome, Firefox and Safari: (1) *Speak*, deny permission: the blocked-microphone message; allow and repeat. (2) Record, pause, resume, stop: the timer excludes the pause; playback works. (3) Re-record during recording and after stop; cancel in each state: the browser's microphone indicator goes off every time. (4) *Transcribe* an English and a Hindi question with *Detect language*, then with the language chosen: queued, running with a percentage, transcript appended to the box, focus in the box, nothing sent. Edit, press Ask: a normal answer. (5) During "Transcribing…" go to another screen and come back, reload the page, and switch the network off and on: the transcription is restored each time and delivered once. (6) Record to the time limit: automatic stop. (7) No microphone attached; an `http://<lan-ip>` page: the two error messages. (8) Stop the worker, transcribe: "Waiting for the transcriber…", then start it. (9) Keyboard only and a screen reader: every control is reachable and named.
- *Evidence:* per browser, the recorded container (`voice_transcriptions.mime`), measured duration against a stopwatch, screenshots of each state, console free of errors.
- *Done when:* all nine steps pass in Chrome and Firefox; Safari passes or is listed in Phase P.

**L7 — Interactive visuals in a browser** · required · infra + human · unvalidated (2026-10-10: typecheck and build only; no test exists)
- *Why:* `InteractiveVisual.tsx` has never been rendered. Layout, SVG sizing, focus order and live-region announcements can only be checked in a browser.
- *Procedure:* in Chrome and Firefox, one stored visual of each of the 13 types (real answers, or rows inserted into `answer_visuals` from `python -m app.visuals` examples). Check: the answer text appears first and "Preparing an interactive visual…" after it; every control with the mouse and with the keyboard only (Tab, Space, arrow keys on sliders and radio buttons); a screen reader names every control and announces changed readouts and steps; Play stops at the last step and Pause works; sliders move the curve and the readouts; the truth-table row follows the toggles; a transition button changes the state; "Text version" opens; chips open the citation panel; the course figure opens its page; 360 px width (tables scroll in their box, no sideways page scroll); dark mode contrast. Then a tampered spec (unknown `type`, an extra property, `"ast": ["constructor"]`, a `<script>` in a label): only the text version, or nothing, is shown and the chat keeps working. With `status = static_fallback` and an image model configured, "Generate visual" appears; otherwise it does not.
- *Done when:* screenshots per type, console free of errors.

**L2 — Automated browser smoke test** · required · code · missing
- *Procedure:* add a playwright script (not CI-blocking if no browser) covering upload → chat → chip → quiz.
- *Done when:* script runs green against the demo stack.

**L3 — Browser compatibility, responsiveness, accessibility basics** · required · human · unvalidated
- *Done when:* Chrome + Firefox checked; keyboard navigation and labels on forms; layout usable at 1280 px and on the recording resolution.

**L4 — Long-running UX** · required · human · unvalidated
- *Done when:* UI behaves during a 20+ minute real ingest/bank fill (polling, no timeouts; `OpenAIChat` timeout 180 s acceptable for chat latency).

## Phase M — Concurrency, recovery, performance, security

**M1 — Crash recovery with real tools** · required · infra · unvalidated
- *Procedure:* `kill -9` the worker during real Docling parse, Whisper, and bank fill; restart.
- *Done when:* jobs resume, no duplicate units/questions, model runs reused.

**M2 — Concurrent workers** · required · infra · unvalidated
- *Done when:* two workers on PDF + video + PPTX at once finish correctly; no deadlocks; one `build_taxonomy` queued.

**M3 — Concurrent users** · required · infra · unvalidated
- *Procedure:* 5–10 simultaneous chat/quiz sessions (e.g. `hey`/`locust`).
- *Done when:* p50/p95 chat latency recorded; DB pool (max 10) not exhausted; no 500s.

**M4 — Performance budget** · required · infra · unvalidated
- *Done when:* chat answer time, quiz question time, bank `generate_one` fallback time recorded and acceptable for the demo.

**M5 — Security review** · required · code + human · open
- *Items:* no auth (accepted for local demo only; never expose publicly — SPEC §15); upload limits (200 MB / 2 GB) and magic bytes; OOXML zip-bomb checks; path confinement of `/sources/{id}/file`; numeric sandbox (Linux rlimits; confirm on target OS); prompt injection from course material into `answer`/`gen_question` (grounding verifier limits impact — test 3 injected documents); `soffice`/`ffmpeg` on untrusted files (run worker as an unprivileged user); secrets only in `.env`.
- *Done when:* `/security-review` or manual review done; findings fixed or accepted in Phase P.

**M7 — Voice input: automated tests, recovery and security** · required · code + infra · missing (2026-10-09: no test was written, by instruction)
- *Tests to add:* upload checks (type allow-list, magic bytes, size, video track, duration bounds, missing `ffprobe`), duplicate bytes and second recording while one is active, pending/restore, retry of a dead job, cancel while queued and while running (worker writes nothing), audio deletion on and off, chat provenance column, no `learner_events` row, a voice job does not appear in `CourseOut.jobs` or block source removal. `tests/fakes.py` needs a transcriber that accepts `language` and `progress`; run `tests/test_schema.py` against the regenerated `schema.sql`.
- *Recovery:* `kill -9` the worker during a real transcription: the lease expires, the job is retried once, the transcript arrives. Queue a voice job behind a running video ingest: priority 10 claims it next, but one worker still finishes its current job first (record the wait; a second worker removes it).
- *Security (with M5):* a renamed non-audio file, a video file, an oversized body, a truncated file and a crafted container are rejected with no file left under `DATA_DIR`; raw audio is not served by any route; there is no rate limit on uploads and no ownership check on `/voice/transcriptions/{id}` (no auth, SPEC §15).

**M8 — Interactive visuals: automated tests** · required · code · missing (2026-10-10: no test was written, by instruction)
- *Why:* the validation rules have only the `python -m app.visuals` self-check; `visuals.create`, the route and the renderer have no test.
- *Procedure:* add `test_visuals.py` with fakes (each status; fail closed on unsupported, contradicted, invalid and timed-out verdicts and on a level below `VERIFY_MIN_LEVEL`; unusable unchecked outside claims; trusted-figure rule; one row per answer under concurrent requests; no learner, question or assessment row changes) and a vitest file for `validateVisual` / `evalAst` (every limit, unknown keys, operator names such as `constructor`, parity of `evalAst` with `visuals.evaluate` on sample trees) and for the fallback rendering.
- *Done when:* the tests pass in Phase B.

**M6 — Backup and data reset** · optional · infra · open (`pg_dump` + `data/` copy; reset script for demo rehearsals).

## Phase N — Deployment and fresh-machine reproducibility

**N1 — Pin dependencies** · blocker · code · **FIXED in repository; fresh install pending**
- *Done in repository:* `requires-python = ">=3.11,<3.13"`, `backend/.python-version` 3.11, dependency ranges in `pyproject.toml`, `backend/requirements.lock` (uv, hashes, Linux x86-64, 3.11, `dev` extra; 175 pins incl. torch 2.14.1, docling 2.131.0, FlagEmbedding 1.4.2, faster-whisper 1.2.1), regeneration workflow in `docs/development.md`. `uv pip install --dry-run --require-hashes -r requirements.lock` plans an install; the lock was not installed (multi-GB) and the app was not run on it. `frontend/package-lock.json` unchanged.
- *Pending procedure:* install from the lock on the target machine (A4), run Phase B on it.
- *Done when:* fresh install from the lock reproduces the tested versions and B1–B3 pass.

**N2 — Deployment recipe for API, worker and frontend** · required · code · missing
- *Why:* `docker-compose.yml` runs only Postgres.
- *Procedure:* either add `api`, `worker` services (+ model cache volume) and a static frontend build, or document systemd/`tmux` commands. Include `npm run build` served by the API or `vite preview`.
- *Done when:* one documented command sequence starts the full stack.

**N3 — Fresh-machine run** · blocker · infra · missing
- *Procedure:* on a clean machine (or VM), follow README only: clone, install, `.env`, DB, models, B1–B3, ingest the demo course, run the demo flow.
- *Evidence:* timed log; every deviation fixed in README.
- *Done when:* a second person completes it without help.

**N4 — Offline demo mode** · required · infra · open
- *Done when:* demo machine runs with network off (A9) or the network dependency is stated.

## Phase O — Demo preparation and recording

**O1 — Demo course loaded and verified** · blocker · infra + human · missing
- *Prereqs:* E, F, G, H.
- *Done when:* course `ready`, bank filled, demo questions pre-tested (covered, off-material, diagram-only, video, linked chip).

**O2 — Script and rehearsal** · blocker · human · open
- *Procedure:* follow `docs/demo.md`; pre-ingest everything; show the worker kill/resume on a small file; time each step.
- *Done when:* two clean rehearsals within the time limit.

**O3 — Recording** · blocker · human · missing
- *Procedure:* screen recording at ≥ 1080p with audio; show citations per modality, refusal, quiz misconception, report, dashboard, Hindi, review, evaluation table (real numbers from I2/J1 only).
- *Done when:* video file and link recorded here; reviewed by a second person.

**O4 — Fallback plan** · required · human · open
- *Done when:* a pre-recorded backup and a DB snapshot of the ready demo course exist.

## Phase P — Known limitations: fix or explicitly accept

Each needs a decision (fix with code + test, or accept and document in README "Limitations"). Status: all `open`.

| ID | Limitation (source) | Priority | Needs |
|---|---|---|---|
| P1 | No authentication; any caller can answer any attempt (SPEC §15) | required (accept for demo) | human |
| P2 | Merged chunks make citation bboxes coarse (union of page blocks) → region-level accuracy low (Slice 1 notes) | required | human/code |
| P3 | Jaccard ≥ 0.3 mapping can create spurious `split`s on small corpora (Slice 2) | required | human/code |
| P4 | Reviewer edits are lost on the next automatic rebuild (Slice 6) | required | human/code |
| P5 | `create_review` embeds while holding the course row lock (Slice 6) | optional | code |
| P6 | Schedule is not weighted toward weak concepts beyond (due, mastery) order; `daily_minutes` not stored (Slice 6) | optional | code |
| P7 | Hindi guard is not a faithfulness verifier (Slice 6) | required | human (K2) |
| P8 | Simulation uses MCQ/numeric only; short answers excluded (evaluation.md) | required (accept) | human |
| P9 | Calibration and heldout share one synthetic corpus; RAGAS is re-implemented, not the `ragas` package (unused `[eval]` extras **removed**) | required | human |
| P10 | `PROGRESS.md` commit note stale (**FIXED**); `frontend/tsconfig.tsbuildinfo` (build artefact) still tracked: `git rm --cached` it and gitignore it | required | code (housekeeping) |
| P11 | pgvector 0.6.2 has no iterative HNSW scan; filtered vector search may return < 50 candidates on large multi-course DBs | required | infra (A7) |
| P12 | `POST /chat` without `student_id` uses a shared demo student | optional | human |
| P13 | Heartbeat "lease lost" message at job end seen in reduced `run_all` (Slice 6 notes) | required | code (investigate) |
| P14 | Video keyframe = middle frame only; slide changes inside a segment are missed | optional | human |

| P15 | Exact-term protection (SPEC §7.1) now covers concept names and aliases, exact FTS phrases of the query, heading lines and source titles. Still open: phrases have no document-frequency cut (a phrase the whole course repeats makes its top-ranked units strong and turns `none` into `brief`); a single word that is not a concept, heading or title is unprotected; headings are scanned from unit text on every question | required | human (I6) / code |
| P16 | LaTeX commands starting with `\n`, `\t`, `\r`, `\b`, `\f` are now kept through JSON (inside `$...$`, known command names; D4). Open: commands outside math, the newline-plus-command-word ambiguity, validation on real model output | required | human (D4) |
| P17 | Enriched chat costs extra verifier calls per question: one classification (also for off-topic questions), and one enriched-claim check per batch of general-knowledge blocks; when the classification fails, one strict sufficiency call instead. Latency unmeasured (M4) | required | infra |
| P18 | General-knowledge blocks are now shown only when a separate verifier run judges them factually `supported` (SPEC §8.1), fail closed. Open: the check is the verifier model's own knowledge, not a source; its error rate is unmeasured (I6); a verifier outage silently removes all enrichment (logged, course blocks still shown) | required | human (I6) |
| P19 | Course diagrams need an extracted figure unit with a stored image (`EXTRACT_FIGURES=true`) that reached the final retrieved set; a relevant figure on the cited page that was not retrieved is not shown | optional | code |

| P20 | Lesson repair (SPEC §8.2) runs only when a prose part lost a claim; a part that became incoherent for another reason (a rejected equation it refers to, a dropped walkthrough) is not detected. A rewording is accepted on code rules (same indexes, numbers and LaTeX tokens kept, no passage label) plus the verifier's re-check; nothing else checks that the meaning is unchanged. Its quality is unmeasured (I6) | required | human (I6) |
| P21 | The server-side KaTeX check needs `node` and `frontend/node_modules/katex` on the API host (`KATEX_DIR`). Without them every formula is `unchecked` and only the browser validates (it falls back to the explanation). One `node` process per answer with formulas; latency unmeasured (M4) | required | infra |
| P22 | Diagram walkthroughs: only a word-for-word copy of the stored description is refused by code, a paraphrase that adds nothing is the prompt's job; the surrounding text is "same page or slide, first 3 units" (or the keyframe's transcript unit), which on a dense page may not be about the figure; a figure must be in the final retrieved set and have a stored image (as P19) | required | human (I6) |
| P23 | Hindi lessons: prose is translated, the typed fields of math blocks and walkthroughs stay English (K5) | required | human / code |
| P24 | A lesson can add generator and verifier calls to a chat turn: one `repair_equation` per invalid formula, one `repair_lesson` plus up to two re-checks when a claim was rejected. Latency unmeasured (M4); with P17 | required | infra |

| P25 | Voice input: one recording per student and course at a time; at most `VOICE_MAX_SECONDS` (180 s); the transcriber is the video one, so word timestamps are computed and thrown away; a `.en` Whisper model cannot do Hindi; with one worker a recording waits for the job that is running; a crash between the commit and the audio delete leaves one orphan file until the course is deleted; UI strings are English only. Unvalidated (L6, C5, M7) | required | infra / human |

| P26 | Interactive visuals (SPEC §8.3): up to one generator and one verifier call per answered chat question, after the answer is shown, holding one database connection for that time; latency unmeasured (M4). English only. Fixed ring layout for graphs. `source_figure` lists parts beside the image and draws no regions. The check that a visual follows from the answer is the verifier model's judgement (I7). Text containing any URL is rejected, so an answer about URLs gets no visual. Unvalidated (I7, D5, L7, M8) | required | infra / human |

## Phase Q — Final release and acceptance criteria

Release only when **all** are true:

1. Every `blocker` item above is done with evidence; every `required` item is done or explicitly accepted in Phase P / release notes.
2. Phase B passes on the release commit; git tree clean; release tagged (e.g. `v1.0.0`).
3. SPEC §14 "done when" for slices 1–6 demonstrated with **real** models on the real course (PDF + PPTX + video), and the enriched tutor validated (I6 including the enriched-claim check and lesson quality, D4, L5).
4. (Track 2, needs the judge) `eval/results/rag_*.json` and `simulate_*.json` from the release commit: provider real, split heldout, no provisional thresholds, manifest hashes match, judge named; adaptive vs baselines reported with CIs whatever the outcome.
5. Human claim labels, question review, Hindi review and taxonomy scan exist with reviewer names and dates.
6. README "Validation status" and `docs/evaluation.md` updated with the real numbers and limitations; no fake-provider number quoted as performance.
7. Fresh-machine run (N3) completed by someone else.
8. Demo video recorded (O3) and a fallback exists (O4).
9. `PROGRESS.md` updated to "released" with links to the evidence.

## Phase R — Optional future improvements

- Authentication and per-student authorisation.
- LLM-persona simulated students (J5); short-answer simulation.
- Back-translation faithfulness check for Hindi; Hindi UI strings.
- Finer citation regions (block-level bboxes inside merged chunks).
- Multiple keyframes per video segment; OCR of keyframes for better crosslinks.
- Reviewer edits carried across automatic rebuilds; topic create/move/merge in review.
- Stored `daily_minutes`; weakness-weighted exam plan.
- Model server health/latency dashboard from `model_runs`.
- CI pipeline (GitHub Actions) with Postgres service running B1–B3.
