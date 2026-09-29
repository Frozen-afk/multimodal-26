# Architecture — Source-Grounded Multimodal Study Companion

Track D · Personalized Tutoring & Adaptive Learning · Multimodal AI Hackathon 2026

---

## 0. Design principles

1. **Every unit is addressable.** Each piece of knowledge carries a locator (`page+bbox`, `slide`, or `video t0–t1`) so any citation deep-links to the exact spot.
2. **Normalize early.** Video, PDF and slides all become the same `ContentUnit`. PPTX is rendered to PDF so *slide number = page number* and one viewer serves both.
3. **Grounding is enforced by the pipeline, not the prompt.** Retrieval sufficiency gate → claim-level citations → per-claim entailment check. A prompt saying "only use the context" is not a guarantee.
4. **One learner model, many consumers.** Tutor, quiz generator, dashboard and scheduler all read/write the same per-concept mastery state.
5. **No unverified question reaches a student.** Generation is followed by grounding, blind-solve and (for numerics) code-execution checks.
6. **Eval-first.** Test set and student simulator are built in parallel with features, not at the end.
7. **Provider-agnostic models.** Code calls *roles* (`generator`, `verifier`, `fast`, `vlm`), never a vendor name.

---

## 1. System overview

```mermaid
flowchart LR
  subgraph Client
    UI[Next.js Web App<br/>Chat · Viewer · Quiz · Dashboard · Course Map]
  end

  subgraph API[FastAPI Gateway]
    R1[/sources/]
    R2[/chat/]
    R3[/assessments/]
    R4[/learner/]
    R5[/eval/]
  end

  subgraph Workers[Async Workers · RQ/Redis]
    ING[Ingestion Pipeline]
    KBB[KB Structuring<br/>concepts · topics · prereqs]
    GEN[Question Generation + Verification]
  end

  subgraph Core[Core Services]
    RET[Retrieval & Grounding]
    TUT[Tutor Orchestrator]
    ASM[Assessment Engine]
    LRN[Learner Model<br/>BKT + forgetting + scheduler]
  end

  subgraph Store[Storage]
    PG[(Postgres<br/>pgvector + tsvector)]
    OBJ[(Object store<br/>files · frames · page images)]
    RD[(Redis)]
  end

  subgraph Models[Model Gateway · LiteLLM]
    LLM[generator / verifier / fast]
    VLM[vlm]
    ASR[faster-whisper]
    EMB[embeddings + reranker]
  end

  UI --> API
  R1 --> ING --> KBB --> PG
  ING --> OBJ
  R2 --> TUT --> RET --> PG
  TUT --> LRN
  R3 --> ASM --> GEN --> PG
  ASM --> LRN
  R4 --> LRN --> PG
  ING & KBB & GEN & RET & TUT --> Models
  API --> RD
  R5 --> EVAL[Eval Harness<br/>RAGAS · simulator]
  EVAL --> RET & ASM & LRN
```

---

## 2. Unified data model

### 2.1 Locator (the core abstraction)

```jsonc
// page in PDF / rendered slide
{"type": "page",  "source_id": "src_12", "page": 142, "bbox": [72, 310, 520, 402]}
// video segment
{"type": "video", "source_id": "src_07", "t0": 312.4, "t1": 371.0}
```

Deep links: `/viewer/{source_id}?page=142&bbox=72,310,520,402` and `/viewer/{source_id}?t=312.4`.

### 2.2 Tables (Postgres)

```sql
sources(id, course_id, kind /*video|pdf|pptx*/, title, file_uri, rendered_pdf_uri,
        duration_s, n_pages, lang, sha256, status, created_at)

content_units(id, source_id, modality /*text|figure|table|equation|transcript|slide*/,
              locator jsonb, text, caption, image_uri, parent_unit_id,
              token_count, lang, embedding vector(1024), tsv tsvector,
              keyframe_uri, ocr_text)

topics(id, course_id, parent_id, title, level /*course|topic|subtopic*/, order_idx)
concepts(id, course_id, topic_id, name, definition, aliases text[],
         importance real, embedding vector(1024))
concept_edges(src_concept_id, dst_concept_id, kind /*prereq|related*/,
              confidence real, evidence_unit_ids uuid[], source /*llm|heuristic|manual*/)
unit_concepts(unit_id, concept_id, score real, role /*defines|explains|example|exercise*/)
xlinks(unit_a, unit_b, kind /*video_slide|slide_text|figure_text*/, score real)

users(id, name, lang_pref, exam_date, goal)
learner_concept_state(user_id, concept_id, p_known, alpha, beta, stability_days,
                      last_seen, n_attempts, n_correct)
questions(id, course_id, concept_ids[], type /*mcq|short|numeric*/, stem, options jsonb,
          answer_key jsonb, rationale, difficulty_b real, bloom, source_unit_ids[],
          misconception_map jsonb, verification jsonb, embedding vector(1024), status)
assessments(id, user_id, scope jsonb, kind /*diagnostic|quiz|mock*/, created_at, finished_at)
attempts(id, assessment_id, question_id, user_id, response, correct, score, latency_ms,
         feedback jsonb, misconception_tag, ts)
chat_sessions(id, user_id, mode) ; messages(id, session_id, role, content, segments jsonb,
         retrieved_unit_ids[], grounding jsonb, ts)
eval_runs(id, kind, config jsonb, metrics jsonb, ts)
```

Design notes:
- One DB for relational + vector + full-text keeps ops trivial (single `docker compose`).
- `learner_concept_state` stores a Beta(α, β) alongside `p_known` so the dashboard can show uncertainty.
- Questions are **cached and shared** across students; per-student repetition is controlled through `attempts` + embedding similarity.

---

## 3. Ingestion pipeline

Idempotent, stage-cached by content hash so re-runs are cheap.

```mermaid
flowchart TD
  U[Upload / URL] --> D{kind}
  D -->|pdf| P1[PyMuPDF text+bbox<br/>Docling/Marker layout<br/>OCR fallback for scans]
  D -->|pptx| P2[LibreOffice → PDF<br/>python-pptx text + notes]
  D -->|video| V1[yt-dlp / ffmpeg<br/>audio extract]
  P1 --> F[Figure/table/equation extraction]
  P2 --> F
  V1 --> A[faster-whisper<br/>word timestamps · lang detect]
  V1 --> K[PySceneDetect keyframes]
  F --> VL[VLM: caption + OCR + 'what does this diagram show']
  K --> VL
  A --> S[Semantic segmentation<br/>30–90 s units]
  P1 & P2 & VL & S --> CU[(content_units)]
  CU --> X[Cross-modal linking<br/>keyframe ↔ slide via SigLIP + OCR match]
  X --> KB[KB structuring]
```

| Modality | Extraction | Unit granularity | Locator |
|---|---|---|---|
| Textbook PDF | PyMuPDF for born-digital text with bboxes; Docling/Marker for reading order, tables, equations (→ LaTeX); OCR (Tesseract/PaddleOCR) when a page has no text layer | Heading-aware chunks of 200–400 tokens, never merged across pages unless a paragraph spans them (then locator = first page + `span_end`) | page + bbox |
| Slides | Render to PDF; `python-pptx` for text/notes; VLM on the slide image for diagrams | 1 unit per slide + child units per figure | page (= slide no.) |
| Video | ffmpeg → 16 kHz audio → faster-whisper (word timestamps; `hi`/`en` auto-detect); PySceneDetect for keyframes | Segments split on pauses + embedding-similarity drop (TextTiling style), 30–90 s, each with nearest keyframe + its OCR | t0–t1 |
| Figures | Extract embedded images / crop by layout box; caption from adjacent "Figure N" text **and** VLM description | 1 unit, `parent_unit_id` = surrounding text | page + bbox |
| Tables | Docling → markdown/HTML; VLM fallback | 1 unit | page + bbox |

**Cross-modal linking (differentiator).** Embed video keyframes and slide page images with SigLIP; match with OCR-text fuzzy overlap as a tiebreaker. Result: `xlinks(video_segment ↔ slide)`. Retrieval can then return "explained at 12:41 in the lecture *and* on slide 18".

**Quality gates at ingestion** (logged per source): % pages with text, ASR mean confidence, # figures captioned, unit count by modality. A source under threshold is flagged in the UI instead of silently degrading answers.

---

## 4. Knowledge structuring

Goal: units → concepts → topics → course, with prerequisite edges.

1. **Outline seeding.** Textbook ToC / PDF bookmarks, slide titles, and video chapter/segment titles give a free skeleton for topics.
2. **Concept extraction.** LLM (`fast`) over each unit → structured JSON `{concept, definition_if_any, role}`. Constrained schema, temperature 0.
3. **Entity resolution.** Embed concept names+definitions → HDBSCAN/agglomerative clustering → LLM adjudicates merges ("is *pdf* and *probability density function* the same?"). Aliases preserved.
4. **Topic hierarchy.** Cluster concepts; the seeded outline names the clusters; LLM proposes a 3-level tree (topic → subtopic → concept). Manual override in UI.
5. **Unit tagging.** Every unit gets `unit_concepts` via (a) extraction output, (b) embedding similarity to concept definitions, (c) LLM verify on borderline scores. Every unit must have ≥1 concept or is flagged `untagged`.
6. **Prerequisite edges.** Union of:
   - *Definitional dependence:* concept B's defining unit mentions/uses concept A.
   - *Order signal:* A is consistently introduced before B across sources (textbook chapter order, lecture order).
   - *LLM judgement* over (A, B, evidence units) → `prereq | related | none` + confidence.
   Keep edges with `confidence ≥ τ`; break cycles by dropping the lowest-confidence edge; store evidence units so the UI can show *why* an edge exists.
7. **Importance.** `importance = f(#units, #sources covering it, centrality in DAG)` – used for exam weighting and study scheduling.

---

## 5. Retrieval & grounding

```mermaid
flowchart TD
  Q[Student query + history] --> QU[Query understanding<br/>rewrite · intent · language]
  QU -->|smalltalk/meta| DIRECT[Direct reply]
  QU --> H1[Dense top-40 bge-m3]
  QU --> H2[BM25 top-40 tsvector]
  QU --> H3[Concept-graph expansion<br/>defining units of matched concept + prereqs]
  H1 & H2 & H3 --> RRF[RRF fusion]
  RRF --> RR[Cross-encoder rerank → MMR diversity across modality]
  RR --> GATE{Sufficiency gate}
  GATE -->|no| REF[Decline + closest topics + offer 'outside knowledge' toggle]
  GATE -->|partial/yes| GEN[Structured generation<br/>segments with unit_id citations]
  GEN --> VER[Per-segment entailment check]
  VER --> OUT[Render: source-backed vs outside-knowledge badges<br/>citation chips → deep-link viewer]
```

**Sufficiency gate** (decides decline vs answer): features = top rerank score, gap between #1 and #k, query-term coverage in retrieved text, and an LLM judge verdict `answerable: yes | partial | no`. Threshold is **calibrated on the off-material test split** to maximize refusal F1, not hand-picked.

**Generation contract** (JSON, not free text):

```jsonc
{
  "segments": [
    {"text": "Bayes' rule updates a prior using the likelihood ...",
     "kind": "source",  "citations": ["u_3121", "u_2088"]},
    {"text": "In practice this is often called ...",
     "kind": "outside", "citations": []}         // only if student enabled outside knowledge
  ],
  "coverage": "full | partial | none"
}
```

**Verification.** For each `source` segment, judge (NLI cross-encoder or `verifier` LLM) whether the cited units entail it. Failures are dropped or rewritten conservatively; the response records `faithfulness = supported_segments / total_segments`. Citations always resolve to a `locator`, so the UI can open the exact page/bbox, slide, or video timestamp (with transcript line highlighted).

**Multimodal answers.** If reranked units include figures/diagrams, the image is passed to the `vlm` together with its caption so answers can reference the diagram, and the figure is shown inline with its citation.

**Language.** bge-m3 handles Hindi/English retrieval in one index; answer language follows `users.lang_pref`; citations still point to original-language sources.

---

## 6. Tutor orchestrator

| Mode | Behaviour |
|---|---|
| **Ask** | Grounded Q&A (section 5). |
| **Explain** | Same retrieval, but prompt includes a *learner card*: weak related concepts, known misconceptions, preferred depth/language. If a prerequisite is weak (`p_known < 0.4`) the answer opens with a short primer on it, cited. |
| **Guided (Socratic)** | Hint ladder: nudge → targeted hint → worked step → full solution. Each rung is grounded and logged. |
| **Quiz-me** | Hands off to the Assessment Engine scoped to the current conversation topic. |

Rules: personalization changes *depth, ordering, examples and suggested next steps* — never facts. After an explanation, the tutor may offer a 1-question micro-check; the result feeds the learner model as low-weight evidence. Conversation-derived signals (repeated confusion on a concept, correct teach-back) update the learner model with a reduced weight (`w_chat ≈ 0.3` of a quiz item).

---

## 7. Assessment engine

**Question schema**

```jsonc
{
  "type": "mcq|short|numeric",
  "stem": "...",
  "options": [{"id":"A","text":"...","misconception":"confuses P(A|B) with P(B|A)"}, ...],
  "answer_key": {"value":"B"},          // numeric: {"value":0.42,"tol":0.01,"unit":null}
  "rationale": "...",
  "concept_ids": ["c_bayes"],
  "source_unit_ids": ["u_3121"],         // citation for feedback
  "difficulty": 0.55,                    // 0..1, later refined online
  "bloom": "apply"
}
```

**Generation → verification loop** (a question is `status=approved` only if all pass):

| Check | Method | Reject when |
|---|---|---|
| V1 Schema | Pydantic validation | invalid/missing fields |
| V2 Grounding | Judge: is the key entailed by `source_unit_ids`? | not entailed |
| V3 Blind solve | `verifier` (different model family) answers **without** the key; for MCQ also asks "is any other option defensible?" | mismatch or ambiguous options |
| V4 Numeric | Generator emits a solution program → sandboxed Python/SymPy → compare to key | mismatch beyond tolerance |
| V5 Difficulty | Prior from Bloom + solver pass-rate over n samples; refined by online Elo/IRT-1PL as attempts arrive | — (assigns value) |
| V6 Novelty | Cosine sim vs. question bank + this student's history (τ ≈ 0.88) and numeric-template hash | too similar |

Verification results are stored in `questions.verification` for audit and appear in the report ("94% of served questions passed blind-solve on first try").

**Selection (per assessment).** User picks scope (topics/concepts/sources), type mix, count. Items are chosen to cover scope, with per-concept target difficulty set so that predicted `P(correct) ≈ 0.6–0.75` (zone of proximal development) using the learner model; already-seen questions and near-duplicates are excluded.

**Grading & feedback**
- MCQ: exact match; wrong option → its pre-tagged misconception.
- Numeric: tolerance + unit check.
- Short answer: rubric of key points extracted at generation time; LLM grader scores each point with a cited justification; unmatched patterns are classified against the misconception list.
- Every feedback item cites `source_unit_ids` with deep links.

**Post-assessment report:** per-topic accuracy and mastery delta, weak topics ranked, likely misconceptions (aggregated tags), prerequisite gaps, recommended source locations to revisit, suggested next quiz scope.

---

## 8. Learner model

### 8.1 Per-concept mastery — Bayesian Knowledge Tracing

State per (user, concept): `P(L)`. Parameters: `p_init`, `p_learn = T`, slip `s`, guess `g`.

```
correct:   P(L|obs) = P(L)(1-s) / [P(L)(1-s) + (1-P(L))·g]
incorrect: P(L|obs) = P(L)·s     / [P(L)·s     + (1-P(L))·(1-g)]
then       P(L)    ← P(L|obs) + (1 - P(L|obs))·T
```

Item-aware parameters (tunable priors, fit by EM on simulated + real logs):
- `g = 1/k` for k-option MCQ (floor 0.05 for open/numeric),
- difficulty `d ∈ [0,1]` modulates evidence: `g_q = g·(1 − 0.5d)`, `s_q = s0·(1 + d)`,
- chat-derived evidence uses the same update with a tempered likelihood (weight ≈ 0.3).

A Beta(α, β) is maintained in parallel (α += correct·w, β += wrong·w) purely to report a credible interval on the dashboard.

### 8.2 Prerequisite propagation

- Correct on concept c ⇒ small nudge to each prerequisite p: `P(L_p) += λ·conf(p→c)·(1−P(L_p))`, λ ≈ 0.15.
- Wrong on c while some prereq p has low mastery ⇒ emit a **prerequisite-gap** flag (drives remediation and the report). Prerequisites are *not* penalized directly (the failure may be about c itself).

### 8.3 Forgetting

Stability `S_c` (days) grows on successful review, shrinks on failure (FSRS-lite). Retrievability `R = exp(−Δt/S_c)`; **effective mastery** `m_eff = P(L)·R`. Used for review scheduling and the study plan.

### 8.4 Topic mastery
`M_topic = Σ importance_c · m_eff_c / Σ importance_c` over concepts under the topic (with credible intervals from the Betas).

### 8.5 Cold start
1. **Intake conversation** (3–5 turns): goal, exam date, background, language, self-rating on top-level topics → priors `p_init(c) = clip(0.15 + 0.5·self_rating(topic(c)))`.
2. **Diagnostic quiz** (10–15 items): one item per top-level topic first; then drill where posterior entropy is highest. Concept priors use hierarchical shrinkage toward their topic's posterior mean, so a few answers inform many concepts.

### 8.6 Next-best-concept scoring

```
score(c) = w1·(1 − m_eff) + w2·uncertainty(c) + w3·prereq_ready(c)
         + w4·importance(c) + w5·staleness(c)
```
`prereq_ready` = min mastery of its prerequisites (don't push c if prerequisites are weak — schedule them first).

---

## 9. Evaluation harness

### 9.1 Retrieval & generation (RAGAS + custom)

**Test set** (target ≥150 items, ≥100 human-verified): each row = `question, gold_answer, gold_locators[], category`.

| Category | Purpose |
|---|---|
| single-hop text | baseline |
| multi-hop / cross-source | tests fusion across video + textbook + slides |
| figure-dependent | answer only derivable from a diagram/table |
| video-only | content exists only in lecture speech |
| off-material (near-topic and far) | refusal precision/recall |
| Hindi / mixed-language (if implemented) | multilingual |

Metrics: RAGAS **faithfulness, answer relevancy, context precision, context recall**; plus **citation accuracy** (cited locator overlaps a gold locator), **refusal precision/recall**, and latency/cost per query. Judge model ≠ generator model. Bootstrap 95% CIs. **Ablations:** dense-only → hybrid → +rerank → +graph expansion → +entailment verification.

### 9.2 Assessment quality
Human audit of ≥100 generated questions (correctness, single-answer, tag accuracy); cross-model agreement rate; duplicate rate; verification pass rates per check.

### 9.3 Personalization — simulated students

Each simulated student has a **hidden true knowledge state** over concepts and a behavioural profile (fast learner, slow learner, slip-prone, guess-prone, misconception-prone on specific concepts). True knowledge evolves with a generative model: each explanation/feedback exposure on concept c raises true mastery with concept-specific learn rate; time causes decay.

Arms run over ≥6 sessions per student, ≥30 students:
- **A** random questions in scope,
- **B** fixed curriculum order, non-adaptive,
- **C** full system (BKT + selection + forgetting + prerequisite remediation).

Metrics: **mastery gain** (post − pre on a held-out true-knowledge test), **question repetition rate**, **estimate calibration** (Brier / ECE of `P(correct)` predictions vs. outcomes; correlation of estimated vs. true mastery), **weak-topic coverage**, **sessions-to-mastery**. Primary simulator is parametric (rigorous, cheap); a secondary LLM-persona simulator exercises short-answer grading and chat paths. Report negative results honestly.

---

## 10. Optional enhancements (P2 — build only after P0/P1 done)

| Feature | Approach |
|---|---|
| Course flow map | React Flow / d3 DAG from `concept_edges`, nodes colored by `m_eff`, click → sources |
| Targeted revision material | Flashcards from weak-concept definitions (spaced by FSRS-lite); auto-slide summary; TTS audio brief |
| Study schedule | Given exam date + daily minutes: greedy/knapsack over `score(c)` with forgetting-curve review slots |
| Hindi / mixed language | Whisper `hi`, bge-m3 multilingual retrieval, answer in Hindi/Hinglish, source citations unchanged |
| Audio tutoring | Browser recorder → Whisper → Tutor → TTS; same grounding pipeline |

---

## 11. API surface (FastAPI)

```
POST /sources                 upload file | url            → {source_id, job_id}
GET  /jobs/{id}/events        SSE ingest progress
GET  /sources/{id}/units      browse units (debug/inspector UI)
GET  /courses/{id}/graph      topics, concepts, edges, mastery overlay
POST /chat                    {session_id, message, mode, allow_outside}  → stream segments+citations
GET  /viewer/{source}         page image / video stream + locator highlight
POST /assessments             {scope, types, n, kind}       → assessment (questions, no keys)
POST /assessments/{id}/answer {question_id, response}       → feedback + updated mastery
POST /assessments/{id}/finish → report
GET  /learner/{id}/state      mastery, uncertainty, misconceptions, due reviews
POST /learner/{id}/intake     intake conversation turn
GET  /learner/{id}/plan       study schedule (P2)
POST /eval/run                {suite: rag|assess|personalization}
```

---

## 12. Frontend (Next.js + Tailwind + shadcn/ui)

| Screen | Key elements |
|---|---|
| Library | Upload, ingest progress (SSE), per-source quality badges, unit inspector |
| Tutor chat | Streaming answers, colored **source-backed / outside-knowledge** badges, citation chips, side panel viewer (pdf.js with bbox highlight · slide image · `<video>` seek + transcript highlight), mode switcher, outside-knowledge toggle |
| Assessment | Scope picker, question runner, per-answer cited feedback, report page |
| Dashboard | Topic mastery bars with credible intervals, weak-topic list, misconceptions, due reviews, mastery-over-time |
| Course map (P2) | Prerequisite DAG with mastery heat-coloring |

---

## 13. Infrastructure

```
docker-compose.yml
  postgres (pgvector image)   redis   api (uvicorn)   worker (rq)   web (next)   [minio optional]
```

- ffmpeg + LibreOffice in the worker image.
- GPU is optional: faster-whisper runs on GPU if present else `distil` model on CPU; heavy batch jobs (ASR, VLM captioning) can be precomputed once on Colab/Kaggle and imported as artifacts, so the demo never depends on live heavy compute.
- Secrets via `.env`; no keys in the repo. All learner tables are keyed by `user_id`; sources scoped by `course_id`.
- **Determinism for the demo:** ship a `seed_demo.py` that loads pre-ingested course data + a demo student so the video shows the full flow even without API quota.

---

## 14. Model roles (swap freely)

| Role | Used for | Notes |
|---|---|---|
| `generator` | answers, question generation | strongest available reasoning model |
| `verifier` | blind solve, entailment, grading | **different vendor/family** from `generator` |
| `fast` | concept extraction, tagging, query rewrite | cheap, JSON-mode |
| `vlm` | figure/slide/keyframe understanding | must accept images |
| embeddings | bge-m3 (dense, multilingual) | local |
| reranker | bge-reranker-v2-m3 | local |
| ASR | faster-whisper | local, word timestamps |
| image embeddings | SigLIP | keyframe ↔ slide matching |

All model calls go through one gateway (LiteLLM) with retries, JSON-schema enforcement, token/cost logging and a disk cache keyed by (role, prompt hash).

---

## 15. Risks & mitigations

| Risk | Mitigation |
|---|---|
| ASR errors on technical terms | Whisper `initial_prompt` seeded with concept names from slides/ToC; second-pass correction using slide OCR vocabulary |
| Bad PDF layout (equations, two-column) | Docling/Marker first, PyMuPDF fallback, VLM page-read fallback for flagged pages |
| Hallucinated prerequisites | Edges carry confidence + evidence; low-confidence edges hidden by default; manual override |
| Judge-model bias in eval | Judge ≠ generator; human-verified subset; report inter-judge agreement |
| Slow ingestion in demo | Stage caching + precomputed demo course |
| Over-refusal hurts UX | Gate calibrated for F1 not recall; "closest topics" suggestions on decline |
| Learner model with too little data | Hierarchical priors + explicit uncertainty; never claim mastery without evidence |
| API quota exhaustion | Disk cache, `fast` role for bulk work, precompute question bank offline |

---

## 16. Mapping to judging criteria

| Criterion (weight) | Where it's earned |
|---|---|
| Knowledge base & grounding (20%) | §3–5: bbox/timestamp locators, cross-modal links, sufficiency gate, entailment check |
| Personalization effectiveness (20%) | §8–9.3: BKT + prerequisites + forgetting, simulator with 3 arms and calibration |
| Assessment quality (15%) | §7: 6-stage verification, novelty control, misconception-tagged distractors |
| System evaluation (15%) | §9: RAGAS + custom metrics, ablations, CIs, off-material split |
| UX & demo (15%) | §12 + demo script in `implementation.md` |
| Technical implementation (15%) | Modular services, typed schemas, tests, one-command setup |