# Track D Study Companion

A study companion for a course made of PDFs, slide decks and lecture videos. The tutor is grounded in the uploaded material: each course claim is
checked by a second model against the passages it cites, and each citation opens the exact page, slide or video second. Where the material is brief, the
tutor adds general knowledge in a separate, clearly labelled, uncited block. A tutor answer is a lesson: a short answer for a narrow question, and for a
broad one an explanation from first principles with typed equations and walkthroughs of course figures. It also builds a versioned concept map with prerequisites, quizzes from a
verified question bank, models what the student knows, and shows a dashboard with a revision schedule. Quizzes, grading, the learner model and evaluation use course material only.

For the shared RTX PRO 5000 Blackwell machine without sudo, follow the
[home-directory GPU deployment guide](docs/home-gpu.md). Docker installations can use the
[container GPU guide](docs/gpu-deployment.md). This is the
active `backend/` and `frontend/` application after merging `frozen`.

**Status.** All six slices are implemented. The shared GPU's model smoke checks and initial PDF/chat flow have run;
quality evaluation and threshold calibration remain open. The tutor reads relevant learner evidence, defaults to brief
answers with a deep option, and opens once a source is indexed. See [the Track D release runbook](docs/track-d-release.md)
for real-course evaluation and the demo requirements. Older sections below still mark the original laptop
validation plan as pending. Design: [SPEC.md](SPEC.md). Progress and verification record: [PROGRESS.md](PROGRESS.md).
Everything still required for a validated release: [NEEDED.md](NEEDED.md). Internals, evaluation methods, demo script: [docs/](docs/)
([development.md](docs/development.md), [evaluation.md](docs/evaluation.md), [demo.md](docs/demo.md)).

Every command below runs from the repository root. Steps marked **[checked]** were run in the development environment (no Ollama or GPU there);
**[not checked]** means the command is standard but was not run here.

## 1. Prerequisites

| Need | Version | Notes |
|---|---|---|
| Python | 3.11 (tested) or 3.12 | `>=3.11,<3.13`; not 3.13+ (torch, ctranslate2, docling wheels). `backend/.python-version` is 3.11 |
| Node | 22.22+ or 24 | tested with 24.18.0 (react-router needs 22.22+, vite 20.19+/22.12+). The API also runs `node` to validate tutor formulas with KaTeX (section 4, `KATEX_DIR`) |
| PostgreSQL | 16 with `pgvector` | Docker image or your own |
| Ollama | current | serves the LLM, vision and embedding models |
| LibreOffice (`soffice`) | any recent | only for `.pptx` decks |
| FFmpeg (`ffmpeg`, `ffprobe`) | any recent | only for video and for voice input in chat (`ffprobe` on the API host) |

System packages **[not checked]**: Fedora `sudo dnf install ffmpeg libreoffice-impress` (ffmpeg comes from RPM Fusion; Hindi text needs
`google-noto-sans-devanagari-fonts`); Debian/Ubuntu `sudo apt install ffmpeg libreoffice-impress fonts-noto`. Check with `soffice --version && ffmpeg -version && ffprobe -version`.
A missing tool fails only the job that needs it (`MediaError: <tool> is not installed`).

## 2. PostgreSQL 16 + pgvector

```bash
docker compose up -d db          # pgvector/pgvector:pg16, user/password/db = tutor  [compose file checked, `up` not checked]
```

`DATABASE_URL=postgresql://tutor:tutor@localhost:5432/tutor` (the `.env.example` default) matches it. Any PostgreSQL 16 whose user may
`CREATE EXTENSION vector` also works. **Migrations** (`backend/app/migrations/`) are applied automatically, under an advisory lock, when the API, the
worker or any eval script starts; there is no separate migrate command **[checked: API and worker start applied them on a fresh database]**.

## 3. Ollama and models

```bash
ollama serve                     # skip if Ollama already runs as a service; API on http://localhost:11434
ollama pull bge-m3               # first: ingestion, retrieval and the taxonomy all need embeddings
ollama pull qwen3:4b
ollama pull gemma3:4b
ollama pull qwen2.5vl:7b
ollama list                      # all four must be listed
```

| Role | Model | Family | Runs in |
|---|---|---|---|
| generator (`GEN`) | `qwen3:4b` | qwen | Ollama |
| verifier (`VERIFY`) | `gemma3:4b` | gemma (must differ from the generator's family) | Ollama |
| vision (`VLM`) | `qwen2.5vl:7b` | qwen | Ollama |
| embeddings (`EMBED`) | `bge-m3`, 1024-d | bge | Ollama (`EMBED_BACKEND=endpoint`) |
| reranker (`RERANK`) | `BAAI/bge-reranker-v2-m3` | bge | in-process (FlagEmbedding), downloaded on first use |
| speech (`ASR`) | faster-whisper `large-v3` | whisper | in-process, downloaded on first use |
| judge (`JUDGE`) | **optional**, none configured | any family other than qwen and gemma | final evaluation only (section 9) |

Ollama loads and unloads models on demand; they do not have to fit in memory together (the first call after a switch is slower: `LLM_TIMEOUT_SECONDS`).
Every role is configurable in `.env`. **[pending validation]** The quantisation tags in `.env.example` (`q4_K_M`, bge-m3 `f16`) are assumed Ollama defaults:
confirm with `ollama show <name>` and record the digests (NEEDED A2).

## 4. Configuration (`.env`)

```bash
cp .env.example .env             # at the repository root; the API, worker, smoke test and eval scripts read ./.env from the directory you run them in
```

| Variable | Meaning |
|---|---|
| `DATABASE_URL`, `DATA_DIR` | database; uploaded files and derived images (`./data`, gitignored) |
| `LLM_PROVIDER` | `ollama` (default): native `/api/chat`; `openai`: any OpenAI-compatible server (vLLM, hosted) via `/v1/chat/completions` |
| `LLM_BASE_URL`, `LLM_API_KEY` | endpoint (`http://localhost:11434/v1` for Ollama; the `/v1` is stripped for native calls), key (ignored by Ollama) |
| `LLM_TIMEOUT_SECONDS`, `LLM_NUM_CTX`, `LLM_NUM_PREDICT` | Ollama request timeout, context window and output-token cap for every role; override per role with `GEN__TIMEOUT_SECONDS`, `GEN__NUM_CTX`, `GEN__NUM_PREDICT` (also `VERIFY__`, `VLM__`, `JUDGE__`) |
| `GEN__*`, `VERIFY__*`, `VLM__*`, `EMBED__*`, `RERANK__*`, `ASR__*`, `PARSER__*` | per role `KIND`, `NAME`, `FAMILY`, `VERSION`; family is never parsed from the name |
| `JUDGE__*` | commented out; set all four to enable judge-based evaluation |
| `ASR__NAME` | a size (`large-v3`), a local path or a repo id (`Systran/faster-whisper-large-v3`); `faster-whisper-large-v3` is rejected at startup |
| `PARSER__NAME` | `docling` (layout model, downloaded on first PDF) or `pymupdf` (text blocks, no download) |
| `EMBED_BACKEND` | `endpoint` (Ollama `bge-m3`) or `local` (in-process `BAAI/bge-m3`, then set `EMBED__NAME=BAAI/bge-m3`) |
| `STRUCTURED_OUTPUT` | `auto` (strict JSON schema where supported, else JSON mode + validation) or `json` (always JSON mode) |
| `VERIFY_MIN_LEVEL` | 1 self, 2 cross-model (default), 3 cross-family; startup fails if GEN/VERIFY cannot meet it |
| `TUTOR_ENRICHMENT` | `true` (default): chat classifies each question and may add general knowledge, separately and uncited (section 8). `false`: strict course-only chat. Never affects quizzes, grading, the learner model or evaluation |
| `KATEX_DIR` | directory whose `node_modules/katex` validates tutor formulas on the server (default: `frontend/`, so `npm ci` there is enough). Without `node` or the package the formulas are sent unchecked and validated in the browser only |
| `INTERACTIVE_VISUALS` | `true` (default): after each answered chat question the client asks for one optional interactive visual (one generator and one verifier call; section 8). `false`: never generated |
| `ALLOW_OUTSIDE_KNOWLEDGE`, `ALLOW_PROVISIONAL_THRESHOLDS` | both `false` by default; the first applies to strict answers only; the second shows a warning in `/ready`, the logs and evaluation results |
| `VOICE_MAX_SECONDS`, `VOICE_MAX_MB`, `VOICE_DELETE_AUDIO` | voice input in chat: longest recording (180 s), largest upload (25 MB), and whether the raw audio is deleted once it is transcribed (`true`). `false` keeps it under `DATA_DIR/{course}/voice/` |
| `BANK_FILL_MODE`, `BANK_STARTER_PER_CONCEPT`, `BANK_STARTER_CONCEPT_CAP`, `BANK_BACKGROUND_EXPANSION`, `BANK_REFILL_THRESHOLD` | question bank. The course is ready when the topic map is built; the bank never holds it back. `starter` (default): one verified medium question per concept (`BANK_STARTER_PER_CONCEPT`; optionally only the first `BANK_STARTER_CONCEPT_CAP` concepts, roots and prerequisites first), then a lower-priority expansion writes other types and easy/hard while the worker is idle. `dense`: one job fills every concept × type × difficulty cell. No request writes a question: a quiz or diagnostic that finds a concept short serves a verified fallback and queues an urgent refill (`BANK_REFILL_THRESHOLD`). The course page shows "Starter bank ready" and "additional questions generating" |
| `EXTRACT_FIGURES`, `MAX_VIDEO_SECONDS`, `CONVERSION_TIMEOUT_SECONDS`, `BANK_*`, `JOB_*`, `PROMPT_VERSIONS`, `LEARNER_PARAMS_VERSION` | tuning; see the comments in `.env.example` |

Unknown keys in `.env` stop startup (a typo cannot be silently ignored).

**Thresholds.** With `ALLOW_PROVISIONAL_THRESHOLDS=false` (the default) the taxonomy build, retrieval, cross-links and the bank need calibrated
thresholds (section 9) and fail with `no calibrated '<name>' threshold` until they exist. For development only, set it to `true` (uncalibrated values; warnings everywhere);
results made that way are not validated.

## 5. Install (locked)

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r backend/requirements.lock     # exact versions with hashes: Linux x86-64, Python 3.11, includes torch, docling, FlagEmbedding, faster-whisper  [not checked: multi-GB install]
pip install --no-deps -e backend                              # the `app` package  [checked with uv; same result expected with pip]
cd frontend && npm ci && cd ..                                # package-lock.json  [dry run checked]
```

The lock resolves and an install plan builds **[checked]**; it has not been installed. To change dependencies edit `backend/pyproject.toml`, then on the target platform
`pip install uv && cd backend && uv pip compile pyproject.toml --extra dev --python-version 3.11 --generate-hashes -o requirements.lock` (see [docs/development.md](docs/development.md)).
The lock also contains the dev tools (pytest, ruff, pgserver); they are not used to run the app.

## 6. Smoke test of the real stack

```bash
python -m app.smoke --audio path/to/short_speech.wav
```

Checks, in order: Ollama reachable; `GEN`, `VERIFY`, `VLM`, `EMBED` installed (the judge is not required); reranker and Whisper packages importable; one structured
generator response; one verifier response from a different family; one image description; one embedding of 1024 dimensions; one rerank (relevant passage first);
one Whisper transcription. Exit code 0 only if all pass; add `--json` for a record. It needs no database and proves plumbing and output shape only, not quality.
Without Ollama it fails every check with a reason **[checked]**; a passing run on the real stack is **[pending validation]** (NEEDED C0).

## 7. Run

Four terminals (or services), in this order:

```bash
ollama serve                                          # 1. skip if already running
uvicorn app.main:app --host 127.0.0.1 --port 8000     # 2. API  [checked: starts, applies migrations, /health 200]
python -m app.worker                                  # 3. job worker; start several to ingest in parallel  [checked: starts]
cd frontend && npm run dev                            # 4. UI on http://localhost:5173, /api proxied to :8000 (API_URL overrides)  [checked]
```

```bash
curl -s localhost:8000/health        # {"status":"ok"}: process is up
curl -s localhost:8000/ready         # 200 only if the database, all migrations and the embedding model are usable
```

`/ready` returns 503 with `components.embedding: "unavailable: ..."` while `bge-m3` is missing or Ollama is down **[checked]**; the worker logs the same at start.
For the no-sudo GPU demo, `python scripts/home_gpu.py restart` builds and serves `frontend/dist` with `/api` proxied to
the API (see [home-directory deployment](docs/home-gpu.md)).
There is no authentication; do not expose the API publicly.

## 8. First use **[pending validation with real models]**

1. **Course and upload** (Upload tab): enter a course name, *Create course*, then drop a `.pdf`, `.pptx` or `.mp4`/`.webm`/`.mkv` file. The badge goes
   `ingesting` -> `building_taxonomy` -> `ready`; a dead job shows *Retry*. Real ingestion of PDFs, decks and video has not been run (NEEDED Phase E).
2. **Chat**: ask a question. The tutor first decides how the question relates to the course, then answers with a lesson:

   | The question is | You get |
   |---|---|
   | covered by the material (`course_supported`) | a lesson built from the course; each paragraph has citation chips that open the page region, slide or video second |
   | only mentioned in the material (`course_mentioned`) | the course paragraphs, plus boxes labelled **Additional knowledge, not from your course material**, with no course citations |
   | about the subject but not in the material (`course_related`) | **Outside course scope**: a general-knowledge lesson, labelled as beyond the uploaded material |
   | not about the course (`off_topic`) | **Outside course scope**: a refusal |

   A lesson uses only the parts the question needs, in this order: short answer, what you need first, the idea, explanation, step by step, example, equations,
   reading the diagram, compared with, limits, common confusions, for the exam, what to study next. A narrow question gets a short answer; a broad one is taught
   from first principles. Each part reads as connected prose, but every sentence is still checked on its own: course sentences against the passages they cite,
   additional knowledge by a second model. If a check removes a sentence, the rest of that part is reworded from the sentences that passed and checked again.
   **Equations** are typed blocks (the formula, what it says in plain words, the meaning of each symbol), validated with KaTeX on the server and in the browser; a
   formula that cannot be made valid is replaced by its explanation. **Reading the diagram** explains a figure of your course beside its stored image.
   **Course diagrams and citations** lists the other course figures that belong to the answer (the stored image with its file and page; the caption is marked as an AI description) and every citation.
   **Interactive visual [pending validation: no real model or browser run yet].** After the answer is shown, the tutor may attach one interactive visual built from the verified sentences of that answer: a labelled diagram, flowchart, state diagram, comparison table, timeline, plot, truth table, graph or circuit, slider demonstration, step-by-step simulation, toggle comparison, expandable explanation, or a figure of your course with its parts. The model only fills a typed specification; it writes no HTML, CSS, script or link. Code validates the specification (limits, plain text, approved operators for every calculation), a second model checks it against the answer, and a fixed set of components renders it. Each visual has a text version, works from the keyboard, keeps the course citations of its parts, marks general knowledge separately, and changes nothing outside itself: it never affects mastery, quizzes or grading. If no visual would help, none is shown. `INTERACTIVE_VISUALS=false` switches it off.
   The static illustration is now a fallback: with the optional local image server configured, **Generate visual** is offered only when the tutor finds that a picture would help but no interactive component can show it (or when interactive visuals are off). It creates one cached AI illustration from the shown, verified course claims, labelled as an illustration and linked to its supporting course passages; setup is in [docs/gpu-deployment.md](docs/gpu-deployment.md#generated-learning-visuals).
   General knowledge is shown only after a second model has checked it as factually correct; a block it cannot confirm is dropped. It never gets a course citation and never changes mastery, quizzes or grading. If the question cannot be classified (model error, timeout, invalid reply), that question is answered in strict course-only mode. With `TUTOR_ENRICHMENT=false` chat is strict: a question the material does not answer is refused with the nearest material.
   **Voice input [pending validation: no real microphone, browser or Whisper run yet].** *Speak* above the question box records a question (pause, resume, stop,
   re-record, cancel; at most `VOICE_MAX_SECONDS`). Choose *Detect language*, *English* or *हिन्दी*, listen to the recording if you like, then *Transcribe*. The worker
   transcribes it with the `ASR__*` faster-whisper model and the text appears in the question box, where you can edit it; nothing is sent until you press *Ask*.
   A transcription keeps running if you leave the page and is restored when you come back. The browser needs microphone permission and an `https` or `localhost`
   page; the worker must be running. Voice input never changes mastery, quizzes or grading.
3. **Course library**: follow overall preparation across ingestion and the topic map (a starter question bank and further questions are written in the background and never delay the course); rename or delete a course, or remove and restore PDFs. A queued PDF can be removed before ingestion starts. Removed PDFs stop contributing to new answers while older citations keep working. A new PDF triggers a taxonomy refresh after ingestion.
4. **Quiz**: pick *diagnostic*, *quiz* or *exam*, a scope and a count, *Start*, answer; feedback cites the source and names misconceptions; *See the report*. The app keeps one quiet learner profile for practice history.
5. **Dashboard**: mastery and confidence per topic, revision schedule, recent reports; also Flashcards, Course map and Review (rename, merge or split concepts, then activate).

The full demo flow is in [docs/demo.md](docs/demo.md).

## 9. Calibration and evaluation **[pending validation]**

Each threshold is calibrated per model (so again after changing a model, backend or embedder). Run after `.env` is set and the stack runs:

```bash
python eval/calibrate.py cluster_distance  eval/gold/calibration/synonyms.jsonl
python eval/calibrate.py tag_min_cosine    eval/gold/calibration/synonyms.jsonl
python eval/calibrate.py edge_confidence   eval/gold/calibration/prereqs.jsonl
python eval/calibrate.py crosslink_cosine  eval/gold/calibration/crosslinks.jsonl
python eval/calibrate.py dedup_stem_cosine eval/gold/calibration/dedup.jsonl
python eval/calibrate.py sufficiency       eval/gold/calibration/rag.jsonl --course-id <ready course id>   # needs an ingested course
```

The bundled gold files are templated from one synthetic course: they test plumbing, not real score distributions. Real calibration and heldout data, and human
claim labels, do not exist yet (NEEDED G1, G2, I1). Heldout files are never used for calibration (`calibrate.py` refuses them).

Evaluation of a ready course (judge-based; **refuses to run without a configured `JUDGE__*`**, because no suitable independent judge has been chosen: NEEDED A3):

```bash
python eval/rag_eval.py --course-id <id>                                        # heldout RAG, citation and refusal metrics, bootstrap CIs
python eval/simulate.py --course-id <id>                                        # simulated students: adaptive vs random vs syllabus
python eval/run_all.py --provider real --database-url <disposable database> --output eval/results/<run-name>   # the complete system evaluation
```

`run_all` is the one command for the report: it calibrates, builds the bundled synthetic course, runs the heldout RAG evaluation (four retrieval modes) and the
simulated students, then writes the report-ready files into the run directory (default `eval/results/run_<UTC timestamp>_<provider>`, gitignored). A directory that already
holds files is refused, so no run overwrites another and fake and real results never share a directory.

| File | Content |
|---|---|
| `system_evaluation.json` | integrity checks, provenance, per-category aggregates and the complete raw RAG and simulation payloads |
| `system_evaluation.md` | methodology, metric definitions, tables, limitations, conclusions |
| `rag_question_results.csv` | one row per question and retrieval mode |
| `rag_summary.csv` | dataset and per-category metrics with 95% CIs, per retrieval mode |
| `personalization_results.csv` | per policy: overall, per session, calibration bins, adaptive-minus-baseline differences |
| `charts/*.svg` | RAG metrics, retrieval ablation, refusal, mastery gain by session and policy, repetition rate by policy |
| `rag_*.json/.md`, `simulate_*.json/.md` | the component results |

Every file carries the commit, dataset hash, models, prompt versions, threshold ids, seeds and configuration. `python eval/report.py <rag json> <simulate json> --output <new dir>`
rebuilds the report from saved component results without calling a model; `python eval/report.py --self-check` writes a sample report without a database.

The report is headed `FINAL: YES` only when all of these hold; otherwise `FINAL: NO`, and the numbers must not be quoted as performance: real provider (generator, verifier,
embedder, reranker); a configured judge of another model family; no provisional threshold; frozen manifest hashes match; every `heldout/claims.jsonl` label has
`human_reviewed: true` and `reviewed_by`; `MANIFEST.json` declares `"synthetic": false`; the complete heldout split; a clean commit. **The bundled gold course is synthetic and its claim
labels are constructed, so a run on it is always `FINAL: NO`** (NEEDED G1, I1). `run_all` writes to its database: use a disposable one. Methods: [docs/evaluation.md](docs/evaluation.md).

### Live course evaluation (in the app) **[pending validation with real models]**

> The **Evaluate the tutor** and **Review topics** pages have been removed from the app's navigation. The evaluation API (`/courses/{id}/evaluation/*`), the taxonomy review API and `eval/live_report.py` are unchanged and can still be used directly.

The command above evaluates the bundled gold dataset. To evaluate the tutor on a course you uploaded, use the evaluation API (the steps below were the in-app page):

1. Upload the material and ask the tutor in **Study with a tutor** as usual.
2. Create an evaluation session for the course. Add completed answers from the list, or ask more questions inside the session. The tutor is not rerun unless you press "Ask again".
3. Optional, needed for a formal report: **Annotate** each answer. Set answerable / off-material, the category and the reference answer, and mark the expected pages, slides, regions (drag on the page) or video times in the source viewer beside it. Tick the human review and give your name.
4. **Generate evaluation report**. The first report freezes the selected answers.

| Mode | Needs | Reports | Finality |
|---|---|---|---|
| Diagnostic | selected answers; a judge model (`JUDGE__*`) for the judge metrics | faithfulness, answer relevancy, context precision, judge support rate, citation validity, refusal outcomes, latency | always `FINAL: NO`, labelled judge-based and non-final; no gold metric is shown |
| Formal | every question annotated | the above plus context recall, citation precision/recall, location accuracy, refusal precision/recall/F1 | `FINAL: YES` only with real models, an independent judge, calibrated thresholds, a clean commit, unchanged frozen answers, complete and human-reviewed annotations |

Each report is a new directory `DATA_DIR/<course>/evaluation/session_<id>/run_<UTC timestamp>_<mode>/` with `system_evaluation.json`, `system_evaluation.md`,
`rag_question_results.csv`, `rag_summary.csv`, `charts/*.svg` and `system_evaluation.zip`; the page shows progress, failures, the failed finality conditions and download links.
"Include the existing simulated-student results" attaches the newest saved `eval/results/**/simulate_*.json` without running anything; if there is none the report says
personalization is not included. The API must run from a repository checkout (it imports `eval/`). `python eval/live_report.py --self-check` writes sample reports without a database or a model.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `/ready` 503, `embedding: ... not installed ... ollama pull bge-m3` | `ollama pull bge-m3`; check `LLM_BASE_URL` and `EMBED__NAME` |
| `/ready` 503, `endpoint unreachable` | Ollama is not running or `LLM_BASE_URL` is wrong (`curl $LLM_BASE_URL/models`) |
| Startup error `Extra inputs are not permitted` | a key in `.env` is not a setting; compare with `.env.example` |
| Startup error `ASR name ... is not a faster-whisper size` | use `large-v3` or `Systran/faster-whisper-large-v3` |
| Startup error `VERIFY is the same model as GEN` / `... different families` | lower `VERIFY_MIN_LEVEL` or use a verifier of another model/family |
| `PROMPT_VERSIONS missing` | `PROMPT_VERSIONS` in `.env` must name every prompt (see `.env.example`) |
| Job fails: `no calibrated '...' threshold` | calibrate (section 9) or, for development only, `ALLOW_PROVISIONAL_THRESHOLDS=true` |
| Job fails: `<tool> is not installed`, `PARSER__NAME=docling but docling is not installed`, `faster-whisper is not installed` | install the tool or the locked packages (sections 1, 5) |
| `LLMError` / timeouts on the first call | Ollama is loading the model; raise `LLM_TIMEOUT_SECONDS` (or `GEN__TIMEOUT_SECONDS`). A retried job reuses the model runs that already completed |
| `Ollama returned reasoning only, no content` / `empty content` | output budget spent or the model cannot answer: raise `GEN__NUM_PREDICT`; structured calls already send `think=false`. Treated as a provider error, not as invalid JSON |
| `model '...' cannot chat` / `has no vision capability` | `/api/show` lists the capabilities: pick a chat model for GEN/VERIFY and a vision model for VLM |
| An equation block shows only its explanation, no formula | the LaTeX could not be parsed by KaTeX, also after one repair (`answers.lesson` → the block's `status` is `fallback`), or the browser rejected an `unchecked` one. See NEEDED D4 |
| API log `equations not validated (the browser validates them)` | `node` or `KATEX_DIR/node_modules/katex` is missing: run `npm ci` in `frontend/` or set `KATEX_DIR`. Check with `python -m app.mathcheck '\frac{a}{b}'` (from `backend/`) |
| A sentence shows raw `$...$` text or red LaTeX source | the model wrote a formula inside a sentence instead of an equation block; KaTeX could not parse it and shows its source on purpose. See NEEDED D4 |
| `PROMPT_VERSIONS missing: [...]` or old tutor pin | run `python scripts/upgrade_tutor_config.py`, then restart; the learner-aware tutor uses `tutor_answer` v4 |
| The "Additional explanation" box is missing from an answer | every general-knowledge block is checked by the verifier and dropped unless it is confirmed; the reason is in `answer_claims.enrichment_verdict`. If the verifier call itself failed, the API log says `enrichment check failed` |
| Chat answers are course-only although `TUTOR_ENRICHMENT=true` | the question classification failed (log: `query classification failed`; `retrievals.evidence.classification = 'failed'`), so that question was answered in strict mode |
| `output invalid after retry` | the model broke the JSON schema twice; that item fails closed (refused or dropped, never accepted) or its job retries. Try `STRUCTURED_OUTPUT=json` or a larger model |
| *Speak* says the browser cannot record | the page is not `https`/`localhost`, or the browser has no `MediaRecorder`; microphone blocked: allow it in the site settings |
| Voice upload 503 `ffprobe is missing` / 415 / 422 | install FFmpeg on the API host; 415 = a container other than WebM, Ogg or MP4; 422 = not audio-only, shorter than 0.3 s or longer than `VOICE_MAX_SECONDS` |
| "Waiting for the transcriber…" does not end | no worker is running, or it is busy; the first transcription also loads (or downloads) the Whisper model. A `.en` model cannot transcribe Hindi |
| Job `dead` | read `last_error` in the Upload tab, fix, press *Retry* (or `POST /jobs/{id}/retry`) |
| `refused: no judge model configured` | expected until `JUDGE__*` is set (section 9) |
| `extension "vector" is not available` | use the `pgvector/pgvector:pg16` image or install pgvector for PostgreSQL 16 |
| Hindi text shows boxes | install a Devanagari font (section 1) |
