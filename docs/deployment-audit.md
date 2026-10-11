# Website and deployment audit — 2026-10-11

Scope: current app integration and deployment reliability. Human benchmark annotation remains with the reviewer.
No real GPU inference improvement is claimed without measured before/after results.

## Fixed in this audit

| Finding | Change and check |
|---|---|
| The UI requested saved chat, but a later merge removed its backend routes/functions | Restored owned conversation GET/DELETE, pending/error records, answer snapshots, source scope and legacy reply recovery. Grounding regressions now pass. |
| A completed quick check became unanswered after reload | Stored and restored graded feedback with ownership checks. Reads do not grade again or add learner observations; unanswered keys remain hidden. |
| Optional quick-check generation delayed a verified explanation | Chat micro-checks use the verified bank only. Empty bank leaves the answer usable without another generator/verifier cycle. Normal quiz/exam fallback is unchanged. |
| Two tabs could start duplicate answers for one account | Database advisory lock permits one active chat per account and returns a retryable response to duplicates. This is admission protection, not a global fair GPU scheduler. |
| Vite preview was used for hosting | Added a built-SPA web gateway using Uvicorn/FastAPI and streaming HTTPX proxying, exact host checks, multiple cookies, range requests, upload streaming and upstream error responses. |
| Auth used an ephemeral key / development cookies unless configured | Added private, idempotent-key-preserving HTTPS configuration with Secure cookies and persistent exact host allowlist. It must be applied on the GPU; no live `.env` was changed here. |
| Every route was bundled into the first page | Lazy route loading and a recoverable route error boundary. Initial JS entry plus preloaded shared chunks shrank from about 589 KB to 95 KB gzip in the build (about 84%); this is payload size, not measured GPU inference time. |
| Course picker kept saying “no material yet” after ingestion | Course detail updates now update the shared course summary. Late requests from a previously selected course are ignored. |
| A hidden figure outside a small PDF page caused the entire upload to fail | Confirmed invalid page-7 bounds in the uploaded KNN PDF; skip non-visible figure regions and clip valid crops to visible page bounds. Actual PyMuPDF render regression passes. |
| Timing averages mixed workflows | Report stored end-to-end chat latency separately by response mode, model version and prompt version; add time windows and question-free JSON export. |

## Browser evidence and limits

Browser tests use a disposable local database, the actual built frontend/web gateway/API, a synthetic PDF and fake
model providers. Registration validation, registration, course creation, source-backed chat, saved chat after reload,
PDF citation rendering and a 390-pixel phone viewport were exercised. No horizontal page overflow was observed.
The synthetic PDF upload through the browser connector was blocked by its file-access permission; the actual
authenticated HTTP upload/proxy path was exercised instead. This does not verify real-model output quality.

The previous public hostname returned NXDOMAIN and the existing Mac SSH port timed out. Live GPU access, microphone
recording/transcription, real image generation, real slide/video navigation and measured production latency remain
external checks. The real six-case RAGAS pilot establishes only its reported pilot metrics, not deployment capacity.

## Before ongoing public use

Apply [HTTPS beta configuration](home-gpu.md), use a stable HTTPS hostname independent of a sleeping Mac, supervise
services and arrange database/artifact backups. Verify owner-account assignment of legacy courses before inviting
others. Start with a small invited group and measure queue wait, answer p50/p95 and GPU load. Durable cancellation,
global GPU fairness, robust process supervision and demonstrated multi-user capacity remain outstanding.

Keep benchmark annotations honest. Provisional thresholds and shared evaluator/verifier families remain disclosed;
neither successful UI tests nor a smaller frontend bundle validates real-model latency or accuracy.

## Regression result

Code commit `2c86fec` passes [Linux CI](https://github.com/arywk40-hue/Multimodal-2026/actions/runs/38124241032): **831 backend/script tests**, **89 frontend tests**, frontend typecheck and production build. These automated tests use controlled/fake model providers. They do not replace the real GPU acceptance run or a controlled latency benchmark.

The local interactive audit services on ports 15175/18181 were stopped at the user's request. Uploaded files and the isolated database were preserved privately in `data/audit-preserved-20261011T081243`; generated units in this copy came from fake providers and must not be imported into the GPU production knowledge base. The real GPU app is accessed through the Mac tunnel on port 15174.
