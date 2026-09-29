# Implementation Plan — Source-Grounded Multimodal Study Companion

Companion to `architecture.md`. Baseline schedule is **14 working days**; a **7-day compression** is in §9. Adjust once the real deadline is fixed.

---

## 1. Scope tiers

| Tier | Meaning | Contents |
|---|---|---|
| **P0** (must ship) | Required by problem statement | Ingest video+PDF+slides · units linked to page/slide/timestamp · topics/concepts/prereqs · grounded chat with citations + refusal · quiz generation with verification · learner model (BKT) + cold start · dashboard · RAGAS eval · simulated-student eval · docs · demo video |
| **P1** (should ship) | Raises score materially | Figure/diagram understanding (VLM) · cross-modal video↔slide links · post-assessment report with misconceptions · ablations + CIs · mock exam mode |
| **P2** (only if ahead) | Optional enhancements | Course flow map · flashcards/audio brief · study schedule · Hindi/mixed language · audio tutoring |

---

## 2. Team tracks (assign by person)

| Track | Owns | Depends on |
|---|---|---|
| **T1 Ingestion + KB** | §4 Phase 1–2: extractors, units, concepts, topics, prereqs | — |
| **T2 Retrieval + Tutor** | Phase 3: hybrid retrieval, gate, cited generation, verification, chat | T1 units (stub with fixtures on day 1) |
| **T3 Assessment + Learner** | Phase 4: question pipeline, BKT, selection, reports | T1 concepts (stub), T2 retrieval |
| **T4 Frontend + Eval** | Phase 5–6: UI, viewer, test set, simulator, RAGAS | API contracts (mock server on day 1) |

Rule: **contracts first.** Day 1 the team agrees on the Pydantic schemas and OpenAPI file; each track then works against fixtures/mocks so nobody blocks.

---

## 3. Repo layout

```
.
├── README.md                  # setup · prerequisites · run · demo (Devpost requirement)
├── problem-statement.md
├── architecture.md
├── implementation.md
├── submission.md
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── Makefile                   # make up | ingest-demo | eval | test
├── apps/
│   └── web/                   # Next.js app
├── services/
│   └── api/
│       ├── main.py
│       ├── config.py
│       ├── db/                # models.py · migrations/ (alembic)
│       ├── schemas/           # locator.py · unit.py · question.py · learner.py
│       ├── llm/               # gateway.py · roles.py · cache.py · prompts/
│       ├── ingest/
│       │   ├── pipeline.py    # orchestrates stages, hash cache
│       │   ├── pdf.py  slides.py  video.py  figures.py  linking.py
│       ├── kb/
│       │   ├── concepts.py  resolve.py  topics.py  prereqs.py  tagging.py
│       ├── retrieval/
│       │   ├── index.py  hybrid.py  rerank.py  gate.py  graph_expand.py
│       ├── tutor/
│       │   ├── orchestrator.py  generate.py  verify.py  modes.py
│       ├── assess/
│       │   ├── generate.py  verify.py  select.py  grade.py  report.py
│       ├── learner/
│       │   ├── bkt.py  forgetting.py  propagate.py  scheduler.py  cold_start.py
│       └── routes/            # sources.py chat.py assessments.py learner.py eval.py
├── workers/
│   └── worker.py              # RQ jobs
├── eval/
│   ├── datasets/              # testset.jsonl · offmaterial.jsonl
│   ├── build_testset.py
│   ├── run_rag_eval.py        # RAGAS + custom metrics
│   ├── run_assess_eval.py
│   ├── simulator/
│   │   ├── student.py  policies.py  run_personalization.py
│   └── reports/               # generated tables/plots
├── scripts/
│   ├── seed_demo.py           # loads precomputed course + demo student
│   └── fetch_course_material.md
└── tests/
    ├── unit/  integration/  e2e/
```

---

## 4. Phased plan

### Phase 0 — Foundations (Day 0–1)

**Tasks**
- [ ] Create skeleton above; `docker compose up` brings up Postgres(pgvector), Redis, api, worker, web.
- [ ] Alembic migration for all tables in `architecture.md §2.2`; enable `vector` extension.
- [ ] Pydantic schemas: `Locator`, `ContentUnit`, `Concept`, `Question`, `Attempt`, `LearnerState`, `Segment`, `Citation`.
- [ ] LLM gateway (`llm/gateway.py`): role → model mapping from env, JSON-schema output, retries (tenacity), disk cache, cost/token log.
- [ ] **Pick the course material** (see §5) and download it.
- [ ] OpenAPI stub + mock server so T4 can build UI immediately.
- [ ] CI: ruff + pytest on push.

**Done when:** `make up` works on a clean machine; `/health` returns green; schemas frozen (v0).

---

### Phase 1 — Multimodal ingestion (Day 1–4) · T1

| Step | Implementation | Acceptance test |
|---|---|---|
| 1.1 PDF text | PyMuPDF `get_text("dict")` → blocks with bbox; heading detection by font size/weight; chunk 200–400 tokens | Random 20 units: bbox highlight lands on the right text (manual check + auto: bbox text == unit text) |
| 1.2 PDF layout/tables/equations | Docling (or Marker) pass; equations → LaTeX; tables → markdown | 10 sampled tables/equations render correctly |
| 1.3 OCR fallback | If page text < N chars → render 200 dpi → OCR | Scanned-page fixture yields text |
| 1.4 Slides | LibreOffice headless `--convert-to pdf`; `python-pptx` for notes; page images stored | Slide N in UI == slide N in source deck |
| 1.5 Video | ffmpeg audio → faster-whisper (word timestamps) → segment on pauses + embedding-similarity drops → 30–90 s units; PySceneDetect keyframes attached | Click a citation → video seeks within ±3 s of the spoken content |
| 1.6 Figures | Extract images/crops; caption from adjacent "Figure N" text + VLM description + OCR; `parent_unit_id` set | ≥90% figures have non-empty caption; spot-check 20 |
| 1.7 Embeddings + index | bge-m3 dense; `tsvector` generated column; HNSW index on `embedding` | Recall@10 sanity on 20 handmade queries |
| 1.8 Cross-modal links | SigLIP embeddings for keyframes and slide images; cosine + OCR fuzzy match → `xlinks` | ≥70% of lecture slides link to a video segment (P1) |
| 1.9 Pipeline + jobs | Stage cache by `sha256`; RQ job; SSE progress; quality report per source | Re-uploading same file is instant; quality badge shown |

Key code — unit + locator schema:

```python
# schemas/locator.py
from pydantic import BaseModel
from typing import Literal, Optional

class PageLoc(BaseModel):
    type: Literal["page"] = "page"
    source_id: str
    page: int
    bbox: Optional[tuple[float, float, float, float]] = None

class VideoLoc(BaseModel):
    type: Literal["video"] = "video"
    source_id: str
    t0: float
    t1: float

Locator = PageLoc | VideoLoc
```

Video segmentation sketch:

```python
def segment_transcript(words, min_s=30, max_s=90, sim_drop=0.15):
    # words: [{w, start, end}] -> sentences by punctuation/pauses
    sents = to_sentences(words)
    embs = embed([s.text for s in sents])
    segs, cur = [], [sents[0]]
    for i in range(1, len(sents)):
        dur = sents[i].end - cur[0].start
        drop = cos(embs[i-1], embs[i]) < (1 - sim_drop)
        if (dur >= min_s and drop) or dur >= max_s:
            segs.append(cur); cur = [sents[i]]
        else:
            cur.append(sents[i])
    segs.append(cur)
    return [make_unit(s) for s in segs]
```

**Phase gate (Day 4):** all three modalities produce units with valid locators for the demo course; inspector UI lists them.

---

### Phase 2 — Knowledge structuring (Day 3–5) · T1

- [ ] `concepts.py`: per-unit extraction with `fast` (JSON schema: `[{name, definition|null, role}]`), batch 10 units/call, cached.
- [ ] `resolve.py`: embed names+definitions → agglomerative clustering (cosine, threshold tuned on 30 hand-labelled pairs) → LLM adjudicates borderline merges → aliases.
- [ ] `topics.py`: seed from ToC/slide titles/video segment titles → LLM builds 3-level tree; store `order_idx`.
- [ ] `tagging.py`: `unit_concepts` from extraction ∪ embedding similarity ≥ τ; LLM verifies 0.5τ–τ band; flag untagged units.
- [ ] `prereqs.py`: candidate pairs from (a) definitional mentions, (b) order-of-introduction, (c) top-k semantic neighbours; LLM classifies `prereq | related | none` with evidence; keep confidence ≥ τ; cycle-break; store evidence unit ids.
- [ ] Inspector UI: edit/merge concepts, delete edges (manual override rows have `source='manual'` and are never overwritten by re-runs).

**Acceptance:** ≥95% of units tagged; a domain-aware teammate reviews 50 random prereq edges → ≥80% judged sensible; DAG has no cycles; every concept has ≥1 defining unit or is flagged.

---

### Phase 3 — Retrieval & grounded tutor (Day 4–7) · T2

**Vertical slice target on Day 5:** upload one PDF → ask question → answer with a citation chip that opens the correct page. Everything after is iteration.

- [ ] `hybrid.py`: dense top-40 + BM25 top-40 → RRF (`k=60`) → cross-encoder rerank → MMR (λ=0.7) with modality diversity.
- [ ] `graph_expand.py`: if query matches concept c (embedding to concept names), add defining units of c and its top prereqs.
- [ ] `gate.py`: features (top score, score gap, term coverage, LLM `answerable` verdict) → logistic regression trained on the off-material split → threshold chosen to maximise refusal F1.
- [ ] `generate.py`: JSON-schema output of `segments[{text, kind, citations}]`; system prompt forbids uncited `source` segments; `outside` allowed only when `allow_outside=true`.
- [ ] `verify.py`: per-segment entailment (NLI cross-encoder first, `verifier` LLM for borderline); drop/rewrite failures; record `faithfulness`.
- [ ] Multimodal: figure units → image passed to `vlm` with caption; figure rendered inline.
- [ ] `orchestrator.py` + `modes.py`: Ask / Explain (with learner card) / Guided hint-ladder / Quiz-me handoff.
- [ ] Streaming endpoint (`POST /chat`) emitting segments, then citations, then grounding stats.
- [ ] Viewer endpoint: PDF page image + bbox overlay; slide image; video with `#t=` seek.

Gate + generation skeleton:

```python
def answer(query, history, user, allow_outside=False):
    q = understand(query, history)                      # rewrite, intent, lang
    if q.intent in {"smalltalk", "meta"}:
        return direct_reply(q)
    units = hybrid_retrieve(q.rewritten)                # RRF + rerank + MMR
    units += graph_expand(q, units)
    verdict = gate.decide(q, units)                     # yes | partial | no
    if verdict == "no" and not allow_outside:
        return decline(q, suggest_topics(units))
    card = learner_card(user, q)                        # weak prereqs, misconceptions, lang
    draft = generate_segments(q, units, card, allow_outside)
    checked = verify_segments(draft, units)             # entailment per segment
    return render(checked)                              # badges + citation locators
```

**Acceptance:** on a 30-question smoke set: citation opens correct location ≥85%; off-material queries declined ≥85%; median latency < 6 s (first token < 2 s).

---

### Phase 4 — Learner model + assessment (Day 6–10) · T3

**4a. Learner model (Day 6–7)**

```python
# learner/bkt.py
def bkt_update(p, correct, g, s, T, w=1.0):
    """w<1 tempers evidence (e.g. chat-derived)."""
    if correct:
        num, den = p*(1-s), p*(1-s) + (1-p)*g
    else:
        num, den = p*s,     p*s     + (1-p)*(1-g)
    post = num/den
    post = p + w*(post - p)              # tempered update
    return post + (1-post)*T

def item_params(q, base_s=0.10, T=0.15):
    k = len(q.options) if q.type == "mcq" else None
    g0 = 1/k if k else 0.05
    g = g0 * (1 - 0.5*q.difficulty)
    s = base_s * (1 + q.difficulty)
    return g, s, T
```

- [ ] `forgetting.py`: stability `S` update (FSRS-lite), `m_eff = p * exp(-Δt/S)`.
- [ ] `propagate.py`: prerequisite nudge + prerequisite-gap flag (see architecture §8.2).
- [ ] `cold_start.py`: intake conversation (LLM extracts structured priors), diagnostic selector (one per top topic → highest-entropy drill), hierarchical shrinkage.
- [ ] `scheduler.py`: `score(c)` ranking + due-review list.
- [ ] Unit tests: monotonicity (correct↑, wrong↓), bounds [0,1], convergence on synthetic sequences, prerequisite-gap flag fires correctly.

**4b. Assessment pipeline (Day 7–10)**

- [ ] `generate.py`: per concept, retrieve its best units → generate N candidates (MCQ with misconception-tagged distractors / short with rubric / numeric with solution program).
- [ ] `verify.py`: V1–V6 from architecture §7; each check writes a row into `questions.verification`; regenerate up to 3× then discard.
- [ ] `select.py`: scope → concept quotas → difficulty targeting for `P(correct)≈0.65` → novelty filter (cosine ≥0.88 or same numeric template → skip) → type mix.
- [ ] `grade.py`: MCQ exact; numeric tolerance/units; short-answer rubric grader with cited feedback; misconception classification.
- [ ] `report.py`: topic accuracy, mastery delta, weak topics, misconceptions, prerequisite gaps, revisit-links, next-scope suggestion.
- [ ] Pre-generate a question bank offline for the demo course (≥150 approved questions) so live sessions are instant; live generation remains available for custom scope.
- [ ] Online difficulty: Elo-style update `b_q ← b_q + η·(outcome − p_pred)` per attempt.

Numeric verification sketch:

```python
def verify_numeric(q):
    code = q.solution_program            # generator-provided python/sympy
    val = run_sandboxed(code, timeout=3) # no network, no fs, restricted builtins
    return abs(val - q.answer_key["value"]) <= q.answer_key["tol"]
```

**Acceptance:** blind-solve agreement ≥90% after regeneration; 0 duplicate stems in any 20-question assessment; BKT unit tests green; report renders for a finished quiz.

---

### Phase 5 — Evaluation harness (Day 5–12, parallel) · T4 (+ T2/T3 support)

**5a. RAG test set**
- [ ] `build_testset.py`: for sampled units, LLM proposes questions across categories (single-hop, multi-hop, figure-dependent, video-only) with gold locators; **humans verify/repair ≥100**; add 30–40 off-material queries (half near-topic, half far).
- [ ] Split: `dev` (tune gate/thresholds) vs `test` (report only). Never tune on `test`.
- [ ] `run_rag_eval.py`: run pipeline → RAGAS faithfulness / answer_relevancy / context_precision / context_recall + citation accuracy + refusal P/R + latency/cost. Judge ≠ generator. Bootstrap 95% CIs.
- [ ] Ablation table: dense → hybrid → +rerank → +graph → +verification.

**5b. Assessment audit**
- [ ] Sample ≥100 questions; 2 reviewers score correctness / single-answer / tag accuracy; compute agreement; report verification pass rates.

**5c. Simulated students**
- [ ] `student.py`: hidden true mastery vector; response model `P(correct) = g + (1−g−s)·true_mastery(c)`; learning on exposure (`+ learn_rate(c)`), decay over simulated days; profiles: fast, slow, slip-prone, guess-prone, misconception-prone.
- [ ] `policies.py`: arms A (random) / B (fixed order) / C (full system calling the real learner + selection modules).
- [ ] `run_personalization.py`: ≥30 students × ≥6 sessions × 3 arms; logs per attempt; outputs mastery gain, repetition rate, calibration (Brier/ECE), weak-topic coverage, sessions-to-mastery; paired tests + CIs.
- [ ] Secondary LLM-persona run (~5 students) to exercise free-text grading and chat paths.

**Acceptance:** all tables/plots regenerate with one command (`make eval`) and are embedded in the README; results include limitations and any arms where C did *not* win.

---

### Phase 6 — Frontend, UX, P1/P2 (Day 5–13) · T4

- [ ] Day 5–6: Library screen (upload, SSE progress, quality badges) + Tutor chat with citation chips and viewer panel (pdf.js + bbox overlay, slide image, video seek + transcript highlight).
- [ ] Day 8–9: Assessment runner + per-answer feedback + report page.
- [ ] Day 9–10: Dashboard (topic bars w/ credible intervals, weak topics, misconceptions, due reviews, mastery over time).
- [ ] Day 11–13 (P2, pick by ROI): course map (React Flow) → flashcards/audio brief → study schedule → Hindi → audio tutoring.
- [ ] Empty/error states, loading skeletons, keyboard-accessible quiz, mobile-safe layout.

---

### Phase 7 — Hardening, docs, video, submission (Day 13–14)

- [ ] Freeze features Day 13 noon.
- [ ] Fresh-clone test: follow README exactly on a clean machine/VM.
- [ ] `seed_demo.py` verified offline (no live heavy compute needed for the video).
- [ ] README: overview, architecture diagram, prerequisites (Docker, ffmpeg, LibreOffice, API keys), setup, run, demo instructions, eval reproduction, known limitations.
- [ ] Record + edit demo video (§7), upload to YouTube **unlisted**.
- [ ] Devpost submission per `submission.md` (§8).

---

## 5. Choosing the course material

Pick **one** course with overlapping video + slides + textbook coverage so cross-modal linking and multi-hop questions are demonstrable, and with numerical problems (good for numeric-question verification). Suggested pattern: an openly licensed lecture series (MIT OpenCourseWare or NPTEL) for video + slides/notes, plus matching chapters of an open textbook (e.g. OpenStax). Target size for the demo: **3–4 lectures (~3 h), 1 slide deck, 2–3 textbook chapters (~60–80 pages)** — enough to be real, small enough to iterate quickly. Confirm each source's license permits redistribution before committing anything to the public repo; if not, commit download scripts instead of files.

---

## 6. Testing strategy

| Layer | What | Tooling |
|---|---|---|
| Unit | BKT math, forgetting, RRF, chunker, locator parsing, numeric sandbox | pytest, hypothesis for BKT bounds |
| Integration | ingest fixture PDF/PPTX/short MP4 → units → concepts; chat round-trip; assessment round-trip | pytest + docker services |
| Contract | OpenAPI schema vs. frontend types | schemathesis / generated TS client |
| E2E | Upload → ask → click citation → take quiz → dashboard updates | Playwright |
| Regression | Frozen mini test set run on every PR touching retrieval/prompts | CI job, fails on >5-pt drop in faithfulness or citation accuracy |

Fixtures: a 5-page PDF, a 6-slide PPTX, a 90-second video with known transcript, 10 gold QA pairs.

---

## 7. Demo video plan (3–10 min, English audio/subtitles, YouTube unlisted)

| Time | Scene | Shows |
|---|---|---|
| 0:00–0:30 | Problem | Scattered lecture/textbook/slides; chatbots that aren't tied to material |
| 0:30–1:30 | Upload | Drag in video + PDF + PPTX; progress; quality badges; unit inspector |
| 1:30–2:30 | Knowledge map | Topics/concepts/prereqs (inspector or course map) |
| 2:30–4:00 | Grounded tutor | Question → cited answer → click chip → PDF bbox / slide / video timestamp; figure-based question; **off-material query declined**; outside-knowledge toggle with badge |
| 4:00–5:00 | Cold start | Intake chat + diagnostic quiz → initial mastery |
| 5:00–6:30 | Adaptive quiz | Scoped quiz, MCQ + numeric + short; cited feedback; report with misconceptions; mastery moves |
| 6:30–7:30 | Personalization | Second session: system targets weak topics, no repeats; prerequisite remediation |
| 7:30–9:00 | Evaluation | RAGAS table, ablations, simulator arms chart, honest limitations |
| 9:00–9:30 | Architecture | One diagram walkthrough + optional features shown |

Record the main flow from `seed_demo.py` data; keep one live ingestion clip short (small file).

---

## 8. Submission checklist (from `submission.md`)

- [ ] **Devpost project description** — what was built, problem, how it works.
- [ ] **Public GitHub repo** — README with setup, prerequisites/dependencies, run instructions; architecture, grounding method and learner-model docs; evaluation results.
- [ ] **YouTube demo** — 3–10 min, unlisted (not private), shows project running and explains approach, English audio or subtitles.
- [ ] **Team info** — real full names; every teammate has a Devpost account and is *added to the submission*.
- [ ] No secrets committed; `.env.example` provided.
- [ ] Deliverables from `problem-statement.md` covered: prototype, documentation, evaluation & benchmarking, demo video.

---

## 9. Compression plan (if fewer than 14 days)

| Days available | Cut | Keep |
|---|---|---|
| 10 | P2 entirely; cross-modal linking; mock-exam mode | All P0, figure understanding, report, ablations (dense/hybrid/+rerank only) |
| 7 | Above + Docling (PyMuPDF only) + concept-graph expansion + LLM-persona simulator + short-answer rubric (MCQ+numeric only) | P0 flow end-to-end on one small course: ingest → grounded chat with refusal → verified MCQ/numeric quiz → BKT dashboard → RAGAS + parametric simulator |
| Always protect | Citation deep-links, refusal behaviour, question verification, honest eval | — |

**Milestone gates (baseline)**

| Day | Gate |
|---|---|
| 1 | Skeleton + schemas + mocks + course chosen |
| 4 | Units from all modalities with locators |
| 5 | Vertical slice: upload PDF → cited answer opens correct page |
| 7 | Concept graph + full retrieval/gate/verify + BKT unit-tested |
| 10 | Verified question bank, adaptive selection, report, dashboard |
| 12 | Eval tables generated end-to-end |
| 13 | Feature freeze |
| 14 | Video uploaded, Devpost submitted |

---

## 10. `requirements.txt` starter

```
fastapi
uvicorn[standard]
sse-starlette
python-multipart
pydantic>=2
sqlalchemy>=2
alembic
psycopg[binary]
pgvector
redis
rq
litellm
tenacity
pymupdf
python-pptx
docling
pytesseract
faster-whisper
yt-dlp
scenedetect[opencv]
ffmpeg-python
sentence-transformers
FlagEmbedding
transformers
torch
numpy
scipy
pandas
scikit-learn
hdbscan
networkx
sympy
ragas
deepeval
datasets
matplotlib
pytest
hypothesis
httpx
ruff
```

---

## 11. Definition of done

- Every answer segment is either cited (resolves to a real locator) or visibly labelled *outside knowledge*.
- Off-material queries are declined on the held-out split at the reported rate.
- No served question failed V1–V6; verification stats are reported.
- Learner state visibly changes after every quiz and after chat micro-checks; new-student flow works from zero history.
- Simulator shows arm C vs A/B on mastery gain **and** repetition rate, with CIs — or explains honestly why not.
- `make up && make ingest-demo` reproduces the demo on a clean machine.