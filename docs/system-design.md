# System design: Track D prototype to a private student pilot

## Current architecture

React is served as built assets; FastAPI owns course/source, tutoring, assessment, learner and visual interfaces.
PostgreSQL stores content, pgvector embeddings, provenance, versioned taxonomy, durable bulk/voice jobs and learner
events. The GPU host serves Qwen generation and independent Gemma verification/vision through Ollama. Voice has its own
worker; image generation has a separate local service. The Mac currently provides supervised browser access.

Tutor data flow: indexed source -> hybrid retrieval/reranking -> query classification -> v4 lesson prompt with read-only
learner evidence -> per-claim verification -> stored answer/citations -> passive exposure and optional graded quick check.
Brief/deep changes presentation and amount of teaching, not the supported-claim rule. Interactive visuals consume
shown claims in a separate post-answer request, validate a fixed specification and independently verify it before rendering.

## Boundaries kept stable

- Knowledge and artifacts: immutable source locations, retirement preserving past citations and provenance.
- Learner: existing graded observation updates, misconception evidence, forgetting and revision planning; exposure is
  not mastery. No visual interaction writes learner events.
- Assessment: verified MCQ/short/numerical items, deduplication, scope and difficulty selection, source-backed grading.
- Model gateway: explicit role, model, family and version; fresh verifier checks, pinned prompts and recorded timings.
- Course capabilities: indexed evidence enables chat before the active concept map and full bank; original lifecycle and
  overall progress remain separate. Early chat does not invent concept scopes or learner evidence.

## Post-demo pilot target

```mermaid
flowchart LR
  Browser[Student browser] --> App[HTTPS React and FastAPI]
  App --> Database[PostgreSQL and pgvector]
  App --> Artifacts[Private artifact storage]
  App --> Queue[Durable tutor and bulk jobs]
  Agent[GPU agent] -->|Authenticated outbound connection| Queue
  Agent --> Models[Local models]
```

1. Add invite accounts and secure sessions. Derive learner identity from the authenticated user and enforce ownership
   for every course, source, job, answer, citation, recording and report. Migrate demo data into an admin workspace.
2. Restore stored conversations, introduce durable tutor runs with idempotent submission, saved progress events,
   reconnect and cancellation. Read context in a short transaction; call models outside it; atomically save results.
3. Add a central inference scheduler: one active GPU task initially, fair user queues, priority for short tutoring,
   bounded background steps and aging. Image generation uses a low-priority lane. Wait estimates come from measurements.
4. Cache parsed artifacts and embeddings by workspace/content/model version. Preserve fresh verification. Add a storage
   interface before moving files to private Blob Storage, with authorization at the API rather than public file URLs.
5. Deploy CPU application services to Azure Container Apps, PostgreSQL Flexible Server and private Blob Storage only
   after student-account eligibility, quotas, cost review and recovery checks. The GPU agent connects outward; raw
   Ollama stays private. The Mac is removed from the normal availability path.
6. Admit 10, then 25, then 100 students using usefulness, task completion, retention and queue measurements. Add GPU agents
   only when demand justifies capacity. Saved lessons and verified practice remain usable when generation is offline.

Authentication, cloud provisioning and distributed inference are deliberately not implemented by the pre-hackathon
release. Until ownership and HTTPS are deployed, use supervised disposable demo profiles rather than private student data.
