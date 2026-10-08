# Course Companion

A source-grounded multimodal study companion for the Multimodal AI Hackathon, Track D. **One integrated product, one 15-day delivery plan:** lecture videos, textbooks and slides → structured course knowledge → cited tutoring → verified assessments → learner feedback and progress.

The implementation has started. This is working application code, but it is **not yet a validated final submission**. Local inference must be configured before processing material or generating answers. No cloud fallback, canned production answers or automatic model downloads are provided.

## Run

Prerequisites: Docker Compose and reachable local model servers. The reference setup uses a vLLM generator and Ollama verifier, vision and embedding models; the app supports either provider per role. For a single NVIDIA GPU host running the entire stack, use the [GPU deployment guide](docs/gpu-deployment.md) and `compose.gpu.yaml`.

```sh
cp .env.example .env
# Edit .env: set exact served model names and reachable server endpoints.
# Check Ollama tags with `ollama list` and vLLM aliases with its /v1/models endpoint.
docker compose up --build -d
```

Open **http://localhost:8000**. API reference: http://localhost:8000/docs.

For Docker on the same machine as Ollama, use `http://host.docker.internal:11434`. For another machine on your private network, set its reachable endpoint. `GENERATOR_URL`, `VERIFIER_URL`, `VISION_URL` and `EMBEDDING_URL` can point to different machines; blank values use `OLLAMA_URL` for Ollama roles. A vLLM role needs its own URL. Use a different verifier model family and a vision-capable model. The default reranker also needs a reachable `/rerank` endpoint. Ollama structured responses use [JSON-schema output](https://docs.ollama.com/capabilities/structured-outputs).

For development on the editor laptop, [.env.laptop.example](.env.laptop.example) lists the smaller installed Ollama role models (`qwen2.5:3b`, `gemma3:4b`, `qwen2.5vl:3b`, `nomic-embed-text:latest`) and disables the unavailable reranker. Apply those values to your ignored `.env` only when using this laptop profile; keep the multi-machine configuration for final evaluation. The example URL targets Docker Compose. When running the API directly on the host, use `OLLAMA_URL=http://127.0.0.1:11434`. The [dated local-model smoke report](eval/reports/local-model-smoke-2026-10-07.md) records both passes and failures.

The app is currently a trusted local workspace, without login or tenant authorization. Compose binds the web port to localhost and keeps Postgres/Redis internal. Do not publish this configuration as a public service. Authentication and deployment hardening are release tasks in the 15-day plan.

1. Create a course and upload PDFs, PPTX slides or videos.
2. Wait for each source to reach `ready`; failed sources show an error and a retry button.
3. Ask, request an explanation, request a hint, or submit a graded teach-back. Tutor answers use a brief explanation, a checked course-based example when supported, a cited source page or frame, and a related-topic prompt. Citations open a page/bbox or video interval. Visuals are taken from uploaded sources; generated illustrations are not yet supported.
4. Open **Pip video explainer** as a separate tool. Paste text, create a short script with the configured local generator and verifier, and play Pip's animated explanation with captions and a local device voice. This runs independently of course uploads and citations. It is an in-browser animated lesson, not a downloadable video file.
5. Generate a verified question bank for your scope and type mix, then start a diagnostic, adaptive practice or mock exam.
6. Read cited feedback and the report; inspect mastery and misconceptions on the dashboard. Resume unfinished sessions from Practice.

Workers include LibreOffice for slide rendering and ffmpeg for video frames. Video transcription uses faster-whisper and may download its configured ASR weights on first use. GPU device/compute type are configurable. The base Docker image is CPU-oriented; `Dockerfile.gpu-worker` and `compose.gpu.yaml` add NVIDIA GPU support for the ingestion worker and local model services.

## Development

Python 3.11–3.13 and uv are supported by the project configuration. `uv.lock` is committed; the current test run used Python 3.13.

```sh
uv sync --frozen --extra dev
# Configure .env for your Postgres, Redis and Ollama endpoints.
uv run python -m uvicorn study.main:create_app --factory --reload
# In a separate terminal, with the same .env and shared source directory:
uv run rq worker --url redis://127.0.0.1:6379/0 study
uv run python -m pytest -q
uv run ruff check study tests scripts
```

The production queue is RQ. `QUEUE_MODE=inline` is for deterministic ingestion tests only. SQLite is used by isolated tests; Compose uses Postgres. The schema is currently bootstrapped using SQLAlchemy; migration-backed normalized tables and vector indexes remain planned work.

`pyproject.toml` and `uv.lock` are authoritative. `requirements.txt` is a pip entry point for the same project, not a second dependency inventory. `uv sync --extra video` adds ASR outside Docker; `--extra eval` adds local RAGAS tooling.

## Implemented and validation status

| Area | Implemented | Remaining release work |
|---|---|---|
| Library | Upload limits, content-hash deduplication, durable queue, stage status, extraction checkpoint, retry | Live multi-format corpus testing; job timeout recovery; extraction quality thresholds |
| Ingestion | PDF text/bbox with vision gating; PPTX rendering/notes; video transcription with scene-aware keyframes | Real scans, equations, diagrams, slide alignment and timestamp audits on chosen course |
| Knowledge | Concept/topic extraction, embedding-assisted concept merging, evidence-checked prerequisite links, cycle prevention | Tagging quality audit and graph inspector |
| Tutor | Hybrid lexical/dense retrieval, reranking, contextual query rewriting, bounded generation/verification, refusals, cited viewer, learner context | Sufficiency calibration, latency tuning and visual QA |
| Assessments | MCQ/short/numeric schemas, blind solve and grounding checks, deterministic expression checks when provided, approved bank, unseen selection, type mix, adaptive/diagnostic/mock modes, reports | Reviewer audit and calibrated difficulty |
| Learner | BKT, decay, self-rating priors, graded teach-back, idempotent updates, misconception evidence | Targeted misconception resolution, richer intake/diagnostics, longitudinal validation |
| UI | Library, tutor/viewer, separate Pip voice-and-caption explainer, practice, reports, dashboard, responsive styles | Browser and keyboard/accessibility testing; richer loading/progress states |
| Evaluation | Shared-policy simulator, draft test-set builder and local RAGAS runner | Human-checked gold corpus and live RAGAS run; confidence intervals/ablations |
| Deployment | Compose API/worker/Postgres/Redis, environment configuration, CI | Running-container integration test, migrations, authentication, release hardening |

**Current checks:** 47 tests passed; Ruff and JavaScript syntax validation passed. Compose configuration has been validated, but Docker returned an API error during the live-stack check.

Automated tests use deterministic model doubles; they validate application contracts, not model accuracy. The smaller installed models passed role-level smoke checks and a live Pip request, but a real PDF-to-tutor run declined a clearly answerable question even after bounded retries. This remains a quality blocker for that laptop profile, as detailed in the [smoke report](eval/reports/local-model-smoke-2026-10-07.md). Container runtime and visual/voice verification are not claimed.

The initial synthetic run is in [eval/reports/simulation.json](eval/reports/simulation.json). Adaptive selection did **not** outperform both baselines on simulated mastery gain. The result is retained honestly; it is not a real-student learning claim. See [eval/README.md](eval/README.md) for reproduction and RAGAS inputs.

## Project documents

- [implementation.md](implementation.md): full 15-day schedule, milestones and release checklist.
- [architecture.md](architecture.md): runtime, data flow and invariants.
- [workflow.md](workflow.md): one integrated student and development workflow.
- [problem-statement.md](problem-statement.md) and [submission.md](submission.md): original challenge and submission requirements, unchanged.
