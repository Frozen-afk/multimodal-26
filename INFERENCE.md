# INFERENCE — plan to make end-to-end inference faster without losing quality

Written 2026-10-09 against `abb1a37`. **Status: plan only. Nothing here is implemented and nothing was benchmarked for
this document.** It can be executed without chat history.

How to read the evidence labels used throughout:

| Label | Meaning |
|---|---|
| **[M]** measured | A number taken from `taxonomy-diagnostics-20261005_190017/` (real stack: RTX 4050 laptop, Ollama, `qwen3:4b`, `gemma3:4b`, `bge-m3`). The only real-model run recorded in this repository |
| **[C]** code fact | Certain from reading the code or configuration. The behaviour is real; its cost in seconds is not measured |
| **[E]** estimate | Arithmetic or an analogy from [M] numbers. Not a result. Replace it with a measurement before deciding |
| **[H]** hypothesis | Plausible, unverified. Section 2 says how to test it |

No performance claim below is a result unless it is marked [M]. The machine this plan was written on has no `.env`, no
Python environment with the dependencies, no Ollama and no usable NVIDIA driver, so no benchmark could be run.

Constraints that every action respects: the generator and the verifier stay different families; no verification step
is removed, sampled or weakened; provenance, course isolation and assessment grounding are unchanged; the two GPUs on
Kaggle never share VRAM (a model sits whole on one GPU); the local and the Kaggle profile both keep working. An action
that changes quality or the assurance level is marked **[ASSURANCE]** or **[QUALITY]** and has a rollback trigger.

---

## 1. Current-state map

### 1.1 Roles, providers, devices

| Role | Local laptop (`.env.example`) | Kaggle T4 x2 (`config/kaggle.env.example`) | Shared 48 GB GPU (`.env.gpu.example`) |
|---|---|---|---|
| `gen` | `qwen3:4b` Q4_K_M, 2.33 GiB [M], Ollama `:11434`, device unset | same model, Ollama `:11434`, `cuda:0` | `qwen3.6:27b`, Ollama, `cuda:0` |
| `verify` | `gemma3:4b` Q4_K_M, 3.11 GiB [M], Ollama `:11434` | same model, Ollama `:11435`, `cuda:1` (`VERIFY__BASE_URL`) | `gemma4:26b-a4b-it-qat`, Ollama, `cuda:0` |
| `vlm` | `qwen2.5vl:7b` Q4_K_M, 5.56 GiB [M], Ollama `:11434` | same model, Ollama `:11434`, `cuda:0` | same weights as `verify` |
| `embed` | Ollama `bge-m3` F16, 1.08 GiB [M], `/v1/embeddings` | in-process `BAAI/bge-m3` (FlagEmbedding), `cpu` | Ollama `bge-m3`, `cuda:0` |
| `rerank` | in-process `BAAI/bge-reranker-v2-m3`, device unset: takes a visible GPU, fp16 [C] | in-process, `cpu` | in-process, `cpu` |
| `asr` | faster-whisper `large-v3`, device unset: `auto`, GPU if visible [C] | `large-v3`, `cpu`, `int8` | `large-v3`, `cpu`, `int8` |
| `parser` | Docling, device unset | Docling, `cpu` | Docling, `cpu` |
| `judge` | not configured | not configured | not configured |

Shared by all profiles [C]:

- One `OllamaChat` client (`backend/app/llm.py`): native `/api/chat`, `"stream": false`, `think=false` for structured
  calls, the JSON schema sent through `format` (a llama.cpp grammar) for 18 prompts, JSON mode with the schema appended
  to the prompt for `gen_question` and `describe_figure`.
- Every request sends `num_ctx` 8192 and `num_predict` 4096 (`LLM_NUM_CTX`, `LLM_NUM_PREDICT`), whatever the prompt. A
  role may override them; no profile does. No request sets `keep_alive`.
- Ollama's own timing fields (`load_duration`, `prompt_eval_duration`, `eval_duration`, `total_duration`) are returned
  and discarded. `model_runs` keeps `latency_ms`, `tokens_in`, `tokens_out`, `status` and `params.attempt`.
- Temperature 0, seed 0 (the bank uses `seed = variant`).
- A completion whose `(model, prompt, input hash)` matches an `ok` run is returned from `model_runs` unless
  `fresh=True`. Every verifier call is `fresh=True`. Embedding and rerank calls are never reused.
- One structured retry: the whole conversation plus the invalid reply plus the validation error is sent again.

Ollama server settings [C]:

| Profile | `MAX_LOADED_MODELS` | `NUM_PARALLEL` | `KEEP_ALIVE` | Consequence |
|---|---|---|---|---|
| Laptop | Ollama default | default | default (5 min) | Ollama evicts by free VRAM |
| Kaggle, both services | 1 | 1 | 5m | Generator and vision model swap on GPU 0 although both fit [E] |
| `docker-compose.gpu.yml` | 1 | default | 30s | Generator and verifier swap on every role change; a model idle for 30 s is unloaded |

### 1.2 Memory pressure

Laptop [M]: RTX 4050 with 6141 MiB; 15 GiB RAM with 11 GiB used; swap 8.0 of 8.0 GiB used.

- Generator + verifier + embedder weights = 2.33 + 3.11 + 1.08 = **6.52 GiB, more than the 6.0 GiB of VRAM**, before
  any KV cache or compute buffer. The three cannot be resident together. [M arithmetic]
- Generator + verifier alone = 5.44 GiB of weights, leaving about 0.55 GiB for two 8192-token KV caches and buffers.
  Whether both fit fully on the GPU is unknown; it probably does not at the current context size. [E]
- The vision model (5.56 GiB) cannot share the GPU with any other model. [M arithmetic]
- The reranker and Whisper have no device set, so they also allocate on this GPU when they load. [C]
- RAM is exhausted, so a model that is evicted is likely re-read from disk rather than from the page cache. [H]

Kaggle [C, never run]: two T4s of about 15 GiB each. GPU 0 holds the generator **or** the vision model (7.9 GiB of
weights together, so both would fit [E]). GPU 1 holds the verifier only (3.11 GiB) and is otherwise idle. Embedder,
reranker, Whisper and Docling run on 4 CPU cores; the API and the worker each load their own copy (about 2.3 GB each for
embedder and reranker, per `kaggle/README.md`).

### 1.3 Model calls per workflow

"Sequential" means the next call starts only after the previous one returned. There is **no parallel model call
anywhere in the application** [C].

**Chat turn, enriched (`POST /chat`, the default)** — `tutor.chat_turn` → `retrieval.search(enrich=True)` →
`grounding.answer`. One HTTP request, one database transaction, no streaming; the UI shows "Thinking…" until the end.

| # | Step | Role | Prompt → schema | Reuse | Notes |
|---|---|---|---|---|---|
| 1 | Embed the question | embed | — | none | 1 text |
| 2 | SQL: FTS top 50, vector top 50 (HNSW `ef_search` 200), named concepts, exact phrases, heading scan, titles, graph expansion | — | — | — | The heading scan splits every unit of the course into lines on each question |
| 3 | Rerank | rerank | — | none | Up to 50 pairs (30 direct + 10 exact + 10 graph) |
| 4 | Classify | verify | `classify_query` → `QueryClass` | fresh | Prompt: up to 150 names + 8 passages. Output: about 15 tokens |
| 4b | Only if 4 fails: sufficiency | verify | `sufficiency` | fresh | Second call over the same passages |
| 5 | Lesson | gen | `tutor_answer` v3 → `DraftLesson` | by hash (history makes a hit rare) | 5.7 KB template + 4 history messages + figures (description + 3 context units each) + 8 passages of about 350 tokens. The longest output of the turn |
| 6 | KaTeX check | — | `node` subprocess | — | One process per answer with equations, one more per repaired formula |
| 7 | Equation repair | gen | `repair_equation` | by hash | One call per invalid formula, one after another |
| 8 | Course-claim check | verify | `verify_claims` → `ClaimVerdicts` | fresh | Batches of 12 claims. A passage is repeated once for every claim that cites it |
| 9 | General-knowledge check | verify | `verify_enrichment` → `FactVerdicts` | fresh | Batches of 12. Sends all 8 passages again |
| 10 | Section repair | gen | `repair_lesson` → `RepairedLesson` | by hash | Only when a part lost a claim and still shows prose |
| 11 | Re-check of reworded text | verify | `verify_claims`, `verify_enrichment` | fresh | Up to one batch series each |
| 12 | Micro-check | gen + verify | `bank.generate_one` if the bank has no servable question: `gen_question`, `blind_answer`, `mark_keypoints` (short), embed | — | Up to `BANK_MAX_TRIES` = 3 per type, synchronous, before the answer is returned |
| 13 | Hindi | gen | `translate` | by hash | Only for a student whose language is `hi` |

Model-role order of one turn: **E R V G (G…) V V (G V V) (G V V E …) (G)**. A clean `course_supported` answer makes
3 to 4 LLM calls (4, 5, 8, sometimes 9). A dropped claim adds 2 to 3. A missing micro-check question adds 2 to 3 per
try. On an endpoint that holds one chat model at a time this is at least 2 model switches per turn (V→G→V) and 4 with a
repair, plus the embedder.

**Chat turn, strict** (`TUTOR_ENRICHMENT=false`, evaluation, a failed classification): embed → SQL → rerank →
`sufficiency` (verify, only if the rerank score clears the threshold) → `answer` (gen) → `verify_claims`.

**Ingestion** (`ingest_source` job):

| Source | Calls | Shape |
|---|---|---|
| PDF | Docling parse of the whole document on every attempt and every resume, with a new `DocumentConverter` each time; per group of ≥ 32 units: one `describe_figure` (vlm, JSON mode, image attached) per figure, then one embed batch of 32 | Sequential. VLM run reused by input hash, which includes the page-specific context string, so an image repeated on several pages is described again each time |
| PPTX | `soffice` conversion, then the PDF path, plus one whole-slide render and VLM call for each slide whose text covers ≤ 80% of it | Close to one VLM call per slide |
| Video | `ffprobe`, Whisper over the whole file with word timestamps, PySceneDetect, then per 8 segments: one `ffmpeg` frame and one VLM call per segment, one embed batch | Sequential. ASR result stored and reused by hash |
| Cross-links | SQL only (exact scan per keyframe) | — |

**Taxonomy build** (`build_taxonomy` job), all sequential:

| Stage | Role | Calls | Measured on the diagnostic course [M] |
|---|---|---|---|
| `extract_concepts` | gen | 1 per unit of ≥ 30 words | 1.1–4.7 s each |
| Embed mentions | embed | batches of 32 | 4.2–4.8 s first batch, 0.26–0.29 s afterwards |
| `canonicalize` | gen | 1 per multi-name cluster | 0.5–1.3 s (first 4.7 s) |
| Embed canonical texts | embed | 1+ batch | 3.7 s |
| `group_topics` | gen | 1 call listing every concept | 26.3 s |
| `propose_prereqs` | gen | 1 per topic | 1.3–24.0 s; 11 calls ≈ 82 s |
| `verify_prereqs` | verify | batches of 10 candidates, each with up to 4 passages of 1200 characters; fresh, resumed within the job | 2.2–16.3 s per batch; 7 batches ≈ 57 s; one batch looped for 20 s and was aborted |

**Question bank** (`fill_bank` job): cells = concepts × types (mcq, short, numeric when the concept has equations) × 3
difficulties, 2 servable questions per cell, up to 3 tries per question. Per try: `gen_question` (gen, JSON mode) →
code checks (numeric: sandboxed solver) → `blind_answer` (verify, fresh) → `mark_keypoints` (verify, short only) →
embed of the stem → store. One question per job claim, then the job yields to the queue. For the advisory 30 to 80
concepts that is 360 to 1440 questions and roughly 800 to 4700 model calls when every first try passes [E, arithmetic
from the configuration]. On one GPU every question alternates generator and verifier.

**Quiz and grading:** selection is SQL; a concept with no servable question triggers `bank.generate_one` inside the
request. Grading uses a model only for short answers: `mark_keypoints` (verify), then `pick_misconception` (verify)
when the score is below 0.5.

**Voice:** upload → `ffprobe` in the API → `transcribe_voice` job (priority 10) → the single worker picks it up after
its current job step → Whisper loads on first use in the worker → transcription with word timestamps, which are then
discarded → the browser polls every second.

### 1.4 Work that is repeated or not reused [C]

1. Embeddings are never cached: the question, the taxonomy mention and canonical texts on every attempt, bank stems.
   Seen in the log: four retries each recomputed six embedding batches [M].
2. `verify_enrichment` resends the 8 passages the verifier already read for `classify_query`. The two prompts start
   with different instructions, so the server cannot reuse the processed prefix.
3. `verify_claims` repeats a passage for every claim that cites it.
4. A failed classification costs a second verifier call (`sufficiency`) over the same passages.
5. A structured retry regenerates the whole output.
6. Docling parses the whole document again on every attempt and resume.
7. The API and the worker each load their own embedder (Kaggle) and reranker.
8. An identical image on several pages gets one VLM call per page.
9. A deterministic failure is retried with the same input. This was the cause of the 2026-10-05 dead build [M]; it is
   fixed for the verifier (`DegenerateOutput`, `resume=True`).

---

## 2. Measurement plan

Nothing in section 6 beyond the instrumentation should be merged before the baseline of 2.4 exists.

### 2.1 Instrumentation (no behaviour change)

| What | How | Where |
|---|---|---|
| Model load time, prompt-evaluation time, generation time, tokens/s | Keep Ollama's `total_duration`, `load_duration`, `prompt_eval_count`, `prompt_eval_duration`, `eval_count`, `eval_duration`, `done_reason`. Add `timing: dict \| None` to `ChatReply`; write it to `model_runs.params.timing` in `Models.complete`'s `observe`. `params` is hashed before `observe` adds to it, so reuse keys do not change and no migration is needed | `backend/app/llm.py` |
| Time to first token | Not available with `stream: false`. Until streaming exists, report `load + prompt_eval` as its lower bound | — |
| Per-stage latency of a chat turn | A small collector (context variable, `with span("rerank"):`) around steps 1–13 of section 1.3; `chat_turn` logs one JSON line `chat_timing` | new `backend/app/timing.py`; `tutor.py`, `retrieval.py`, `grounding.py` |
| Queue time | `job_attempts.started_at − jobs.run_after` for the first attempt; no code | SQL |
| Retries | `model_runs` rows with `status = 'invalid_output'` and `params->>'attempt'` | SQL |
| Reuse (cache) hits | A reused completion writes no row today, so hits are invisible: log one counter line per `Completion(reused=True)` | `llm.py` |
| Model-load frequency | Count runs with `timing.load_duration` above 100 ms per turn and per job | SQL after the first row |
| RAM and VRAM | A sampler thread in the benchmark: `devices.gpu_used()` and `/proc/meminfo` once per second, plus Ollama `/api/ps` (`size`, `size_vram`) through `smoke.OllamaProbe` | new `backend/app/bench.py` |
| Prompt size against the context window | `tokens_in` is already stored. Compare it with `num_ctx` (query below) | SQL |

Queries that answer open questions from data a running installation already has:

```sql
-- Latency, tokens and retry rate per role and prompt (works today)
SELECT r.role, p.name AS prompt, count(*) AS n,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY r.latency_ms) AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY r.latency_ms) AS p95_ms,
       max(r.tokens_in) AS max_in, percentile_cont(0.95) WITHIN GROUP (ORDER BY r.tokens_out) AS p95_out,
       round(avg((r.status = 'invalid_output')::int), 3) AS invalid_rate
FROM model_runs r LEFT JOIN prompts p ON p.id = r.prompt_id
GROUP BY 1, 2 ORDER BY sum(r.latency_ms) DESC;

-- Prompts at or near the context window: truncation suspects (8192 = LLM_NUM_CTX)
SELECT p.name, count(*) FILTER (WHERE r.tokens_in >= 0.95 * 8192) AS near_limit, max(r.tokens_in)
FROM model_runs r JOIN prompts p ON p.id = r.prompt_id GROUP BY 1 ORDER BY 3 DESC;
```

### 2.2 Benchmark workloads

One fixed course, built once per profile from `eval/gold/corpus/intro_ml.pdf` with `eval/common.build_course`, plus the
3-slide deck and the narrated clip that the Kaggle notebook's cell 20 already generates. The bundled corpus is small
and synthetic: use it for repeatability and add one real course of 30 to 60 pages before quoting any absolute number.

| Workload | Input | What is timed |
|---|---|---|
| `chat` | 24 questions in a new `eval/bench/chat.jsonl`, 4 per kind: narrow fact, broad explanation, equation, figure, `course_mentioned`, `course_related`/`off_topic` | Every stage of section 1.3, first verified content, total |
| `taxonomy` | The whole build on the fixed course, model-run reuse disabled by using a fresh database | Per stage, per unit, per verifier batch |
| `bank` | 12 cells: 4 concepts × mcq/short/numeric, medium difficulty | Per question, tries per servable question, swaps |
| `figures` | The deck and one 10-figure PDF | Per figure: render, VLM, embed |
| `voice` | 4 clips: 5 s and 30 s, English and Hindi | Queue wait, model load, real-time factor |

### 2.3 Conditions

| Condition | Definition |
|---|---|
| Cold | Every endpoint emptied first with `OllamaProbe.unload_all`; in-process models not yet loaded (new process) |
| Warm | The same workload run immediately again; report the second and third run |
| Single-user | One request at a time, worker idle |
| Concurrent | (a) 4 chat sessions at once; (b) 1 chat session while `fill_bank` runs; (c) 1 chat session while a deck is ingested |

### 2.4 Command and baseline

```bash
# to be added as backend/app/bench.py; reuses app.smoke.OllamaProbe, app.devices.gpu_used,
# eval/common.provenance and eval/common.write_results (results land in eval/results/ with commit, models, prompts)
python -m app.bench chat     --course-id <id> --questions eval/bench/chat.jsonl --mode cold --repeat 1
python -m app.bench chat     --course-id <id> --questions eval/bench/chat.jsonl --mode warm --repeat 3
python -m app.bench chat     --course-id <id> --questions eval/bench/chat.jsonl --mode warm --concurrency 4
python -m app.bench taxonomy --pdf eval/gold/corpus/intro_ml.pdf
python -m app.bench bank     --course-id <id> --cells 12
python -m app.bench figures  --file <deck.pptx>
python -m app.bench voice    --audio-dir <clips>
python -m app.bench replay   --frozen eval/results/bench-<ts>-frozen.jsonl    # see section 8
```

`model_runs` stores the hash of an input, not the messages. The benchmark therefore writes the rendered messages of
every verifier call to a `frozen` JSONL file, so that a later experiment can replay exactly the same verifier inputs.

Baseline table to fill once per profile (call it **B0**), before any optimization:

| Metric | Laptop | Kaggle |
|---|---|---|
| Chat: p50 and p95 total, warm and cold | | |
| Chat: seconds per stage (1–13) | | |
| Chat: model loads per turn | | |
| Tokens/s (generation) and prompt tokens/s per role | | |
| Load seconds per model | | |
| Rerank seconds for 50 pairs | | |
| Structured-output invalid rate and retry rate per prompt | | |
| Taxonomy: seconds per unit, per stage | | |
| Bank: seconds and tries per servable question | | |
| Voice: queue wait, load, real-time factor | | |
| Peak RAM, peak VRAM per GPU, `size_vram / size` per loaded model | | |

---

## 3. Bottleneck ranking

| Rank | Bottleneck | Evidence | Estimated impact | Confidence |
|---|---|---|---|---|
| 1 | **Model loading and switching.** The laptop cannot hold generator, verifier and embedder together; reranker and Whisper also take that GPU; `MAX_LOADED_MODELS=1` forces generator ↔ vision swaps on Kaggle GPU 0 and generator ↔ verifier swaps on the shared-GPU profile | [M] 6.52 GiB of weights against 6.0 GiB; embedding first batch 4.2–4.8 s against 0.26–0.29 s warm; swap full. [C] server settings | A switch costs a few seconds for a 1 GiB model [M] and more for larger ones [E]. A chat turn has 2 to 4 chat-model switches plus the embedder; bank fill has 2 per question | High that it exists; medium on size |
| 2 | **The chat turn is a strictly sequential chain of 3 to 9+ model calls inside one request, with nothing shown until the end** | [C] call chain. [M] comparable structured calls took 1 to 26 s each | Total turn on the laptop 45 to 120 s [E, from analogous calls, not from a chat run]. Perceived wait equals the total | High on structure; low on the number |
| 3 | **Background bulk work shares the single-slot endpoints with chat, alternates roles per item and repeats work on retry** | [C] one worker, `NUM_PARALLEL=1`, one question per claim. [M] each failed retry redid about 80 s; the build of a very small course ran for about 6 minutes before failing | Bank fill is hours [E]; a chat turn during it waits behind every in-flight call | High on structure |
| 4 | **Long structured outputs dominate single calls** | [M] `group_topics` 26.3 s, `propose_prereqs` up to 24 s, verifier batches 10–16 s, against 0.5–2 s for short outputs | The lesson call is probably the longest step of a turn [E] | Medium (token counts were not captured) |
| 5 | **Unbounded output and oversized prompts.** Every prompt may generate 4096 tokens; batches are sized by item count, not by tokens | [M] a looping verifier call ran 20 s, five times. [E] `verify_prereqs` worst case ≈ 10 × 4 × 1200 characters ≈ 12 000 tokens, and 12 claims × 2 cited passages × 350 tokens ≈ 8400 tokens, both above `num_ctx` 8192 | Runaway calls; silent prompt truncation, which is also a correctness risk | Medium. [H] until `tokens_in` is checked |
| 6 | **Reranker, embedder and ASR on 4 CPU cores (Kaggle)** | [C] device policy. README: Whisper `large-v3` is slower than real time there | Rerank of 50 pairs on CPU may take many seconds per question [H] | Low until measured |
| 7 | **Voice waits for the worker's current job** and for the first Whisper load | [C] one worker for every job kind | Seconds to minutes of queue time before any ASR work | High on structure |
| 8 | **Database and job-queue overhead** | [C] about 100 single-row inserts per turn, a full heading scan per question, no index on `content_units.course_id`, 1 s idle poll | Probably under 2% of a turn on a small course [H]; grows with course size | Low |

**Critical path, first visible progress.** Today it is the whole turn. Nothing technical prevents a first event within
a second of the request; this is a perception problem, separate from computation time.

**Critical path, first verified content.** embed → SQL → rerank → `classify_query` → the *entire* lesson generation →
the first `verify_claims` batch. Generation of the whole lesson is on this path only because verification starts after
the last token.

**Critical path, total answer.** The above plus the remaining verifier batches, the general-knowledge check, section
repair and its re-check, the micro-check (possibly a synchronous question generation) and translation. The last three
do not change which claims are verified, so they need not block the answer.

---

## 4. Optimization options

Each entry: what it is, what it could gain, what it risks, what to measure. Gains are estimates.

**4.1 Keeping models warm versus unloading.** Send `keep_alive` with every request and set the server variables per
profile so that the models a workflow alternates between stay loaded. Removes every load after the first [E: the
largest single gain on any profile where the models fit together]. No quality effect: same weights, same sampling.
Explicit unloading (`keep_alive: 0`) is only useful where an in-process model needs the VRAM next; do not use it as a
general strategy. Measure: `load_duration` per call, `size_vram == size` in `/api/ps`.

**4.2 Role-aware placement on two GPUs.** Kaggle GPU 0: generator and vision model resident together
(`MAX_LOADED_MODELS=2`). GPU 1: verifier, with the embedder and the reranker moved from the CPU onto the idle headroom.
Because generator and verifier are on different GPUs, their work can overlap in time (4.9). No model spans two GPUs.
Risk: the earlier Kaggle failure was an out-of-memory error from Whisper and the reranker sharing a GPU with an Ollama
model, so every addition needs a measured budget and the existing placement proof (`python -m app.smoke`).

**4.3 Ollama, llama.cpp server, vLLM.**

| Runtime | Fit for this hardware | Verdict |
|---|---|---|
| Ollama | Already integrated: native API, thinking switch, grammar output, capability checks, placement proof, on-demand swapping, which the 6 GB laptop needs for the vision model | Keep as the default on both profiles. Tune it (4.1, 4.4) |
| llama.cpp `llama-server` | Runs the same GGUF files, so the model identity and the calibrated thresholds can be kept if the same blob is used. Adds parallel slots with explicit prefix-cache control and speculative decoding. One process per model, no automatic unloading. Needs an adapter: per-role endpoints for the `openai` provider (today rejected by `config.py`) and a way to disable Qwen3 thinking on that API | Optional experiment on Kaggle only, where placement is fixed |
| vLLM | Needs non-GGUF weights and another quantization (AWQ or GPTQ), so it is a different model version: recalibrate every threshold and re-validate structured output. Reserves VRAM up front and never unloads: unusable on the 6 GB laptop. Could raise bulk throughput on a T4 through continuous batching | Not recommended now. Revisit only for bank fill and taxonomy on Kaggle, after the Ollama baseline |

No runtime is assumed to be faster. Each candidate must be benchmarked with the exact model, quantization and workload.

**4.4 Quantization and KV cache.** Keep the weights at Q4_K_M; going lower for the verifier would weaken checks and is
not recommended. The KV cache can be stored in 8 bits (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`), which
roughly halves its memory [E] and may be what lets generator and verifier share the laptop GPU. **[QUALITY]** small
numeric change in every generation: gate it with the verifier-agreement and schema-validity tests of section 8.

**4.5 Per-role and per-prompt limits.** `num_ctx` must stay constant per loaded model: Ollama reloads a model when a
request asks for another context size [verify on the installed version], and on the shared-GPU profile two roles use
the same weights. Size `num_ctx` per role from the measured p99 of `tokens_in + tokens_out`. `num_predict` can differ
per prompt at no cost: cap each prompt at about twice its measured p95 output (`classify_query` and `sufficiency` need
tens of tokens, not 4096). This does not speed up a normal call; it bounds a degenerate one (the 20 s loop [M]) and
shrinks the worst case. Risk: a cap that is too low truncates the JSON and fails the call, so derive caps from data
and watch the invalid-output rate.

**4.6 Prompt and evidence-context reduction.** In order of safety:
- *Token-budget batching* for `verify_claims`, `verify_enrichment` and `verify_prereqs`: fill a batch until a token
  budget is reached instead of a fixed 12 or 10. No prompt change, isolation unchanged. It removes silent truncation
  (a correctness gain) and may add calls.
- *Send the lesson's figure context only for figures that survive a relevance cut*: changes what the generator sees,
  **[QUALITY]**, experiment only.
- *List each passage once per verifier batch and let claims reference ids*: fewer tokens, but a claim would then be
  judged with passages it did not cite in view. Code still restricts citations to the claim's own ids, yet the verdict
  could lean on other text. **[ASSURANCE]**, experiment only, not in the first rollout.
- Reducing `FINAL_K`, the rerank pool or `HISTORY_MESSAGES` changes retrieval and grounding. Not recommended.

**4.7 Prefix (KV) caching.** llama.cpp reuses the already-processed prefix of the previous request in a slot. The
templates put fixed instructions first, so consecutive calls of the same prompt already share that prefix when the
model stays loaded and no other prompt used the slot in between; whether this happens today is unmeasured. Larger reuse
(the 8 passages shared by `classify_query` and `verify_enrichment`) would need the passages moved to the front of both
prompts: new prompt versions, **[QUALITY]**, modest gain [E]. Low priority.

**4.8 Batching verification and taxonomy work.** Verification is already batched. Merging several units into one
`extract_concepts` call saves little (its template is small) and risks cross-unit contamination: not recommended. The
useful batching is by *phase* on a single GPU: generate K bank candidates with the generator, then check all K with the
verifier, cutting switches from 2 per question to 2 per K. Every question still gets the same blind check. No quality
effect; the checkpoint must then store the unverified candidates.

**4.9 Parallelizing independent work.**
- Across GPUs (Kaggle): verifier calls can run while the generator works: KaTeX and equation repair alongside the
  claim check; the next bank question generated while the previous one is verified; verification of the first lesson
  parts while later parts are still being written (4.14).
- Within one endpoint: `OLLAMA_NUM_PARALLEL=2` lets two verifier batches, or a chat call and a bank call, run
  together. It multiplies the KV-cache memory by the slot count, so it is for Kaggle only.
- Claims the generator already marked `outside` do not depend on the course-claim verdicts: their fact check can run at
  the same time as `verify_claims`. Only claims demoted by the course check need the later pass.
- Not parallelizable without changing behaviour: `classify_query` before the lesson (the category selects the policy
  text of the lesson prompt).
- Concurrent batches can differ numerically from serial ones; stored runs stay stable through hash reuse.

**4.10 Speculative decoding.** Lossless with respect to the target model at temperature 0 in principle, but available
only in `llama-server` (a draft model per target), not through the Ollama API used here [verify on the installed
version]. It needs VRAM for the draft model, which the laptop lacks, and its benefit under grammar-constrained JSON is
unknown. Optional experiment, Kaggle only, after 4.3's adapter exists.

**4.11 Smaller specialist models.** For classification or sufficiency this would put a weaker model on the gate that
decides whether general knowledge is allowed: **[ASSURANCE]**, not recommended. For repair (`repair_lesson`,
`repair_equation`) the output is re-validated (KaTeX, verifier), so a smaller generator is safe in principle, but the
current models are already 4B and a fourth model adds a swap. Revisit only on the 14B/12B tier.

**4.12 Reusing runs safely.** Safe: an embedding cache keyed by (embedding model id, sha256 of the text); verifier
reuse within the same job (exists); an idempotency key on a chat request so a client retry does not recompute the
turn; one VLM description per identical image within a source. Not safe, not recommended: reusing a verifier verdict
across requests or jobs. A check must stay a fresh run.

**4.13 Avoiding unnecessary section repair.** First measure how often `repair_lesson` runs and how often it changes
any text (`answers.repair_run_id`, `answer_claims.shown_text`). Then two steps: (a) move repair after the answer is
shown, which is safe because the unrepaired claims are already verified and the reworded text is shown only after its
own re-check; (b) skip repair in cases where it is known to change nothing: **[QUALITY]** (coherence), experiment only.

**4.14 Streaming while verification continues, without showing unverified text.** Three levels:
1. *Stage progress*: events for retrieval, classification result, drafting, "verifying k of n". Pure perception gain.
2. *Progressive verified reveal*: verify the `direct_answer` part first as its own batch and show those claims as soon
   as they pass; then the remaining parts. Draft text is never sent to the browser.
3. *Overlap with generation* (Kaggle): request the lesson with `stream: true`, parse the JSON incrementally (parts
   arrive in reading order, `direct_answer` first) and hand each completed part to the verifier on the other GPU.

Rules that keep the guarantees: only claims that passed their own check are ever sent; the answer is marked
*in progress* until the answer-level decisions are made (verification level below `VERIFY_MIN_LEVEL`, the duplicate
filter for general knowledge, the final category, refusal when no claim survives); the UI must be able to retract an
in-progress answer on refusal. Level 2 changes batch composition: **[ASSURANCE]**, gate with verifier agreement.

**4.15 Embedder, reranker and ASR scheduling and process reuse.** Pin the reranker and Whisper to an explicit device
on the laptop so they stop competing with Ollama by accident. Load the reranker only in the API and Whisper only in a
worker that handles voice and video; preload them at start in the processes that need them. On Kaggle move embedder
and reranker to GPU 1. For voice, transcribe without word timestamps (they are discarded); the decoded text should be
identical [H: confirm on the test clips]. A faster ASR model (`large-v3-turbo`) is **[QUALITY]**, especially for
Hindi: experiment only. Reuse one Docling converter per worker process.

**4.16 PostgreSQL.** Run `EXPLAIN (ANALYZE, BUFFERS)` on the six retrieval queries first. Candidates: a partial index
on `content_units (course_id) WHERE retired_at IS NULL`; batch the `retrieval_results`, `answer_claims` and
`claim_citations` inserts; store heading lines at ingest when a course becomes large (the code already notes this).
Expected gain is small [H]; do it only if the baseline shows more than about 300 ms of SQL per turn.

**4.17 Durable asynchronous chat and progress reporting.** Two steps, stop at the first that is enough:
- *Streaming response*: `POST /chat/stream` returns newline-delimited JSON events from the same code path. No schema
  change, no new process. A dropped connection loses the turn, as today.
- *Durable turn*: a `chat_turn` job handled by a dedicated interactive worker, following the pattern of `voice.py`
  (job per request, state = job state, progress through `jobs.progress` and `checkpoint`, polling like
  `VoiceInput.tsx`). Survives restarts and reconnects. Needs a migration that widens `jobs_kind_check`, a worker
  `--kinds` option and model-level priority (bulk jobs pause while an interactive job is active), otherwise the turn
  only queues behind the bank at the endpoint.

---

## 5. Quality-preserving recommendation

### 5.1 Local RTX 4050 laptop (6 GB VRAM, 15 GiB RAM)

Goal: at most two chat-model loads per clean turn, ideally none, and no accidental VRAM competition.

1. **Try co-residency of generator and verifier first.** Ollama: `OLLAMA_MAX_LOADED_MODELS=2`, `OLLAMA_NUM_PARALLEL=1`,
   `OLLAMA_KEEP_ALIVE=30m`, `OLLAMA_FLASH_ATTENTION=1`; requests send `keep_alive`. Test the grid
   {`GEN__NUM_CTX` 8192, 6144} × {`VERIFY__NUM_CTX` 8192, 6144, 4096} × {KV `f16`, `q8_0`} and accept a cell only when
   `/api/ps` shows `size_vram == size` for both models, the measured p99 prompt fits the context, and the section 8
   gates pass. This may not fit at all [E]; that is a measurement, not an assumption.
2. **If it does not fit, minimise and cheapen switches.** One chat model resident at a time; keep the call order
   grouped by role (all verifier work of a phase in consecutive calls, which is already the case for steps 8–9);
   phase-batch the bank (4.8); defer repair, micro-check and translation until after the answer (4.13, 4.14); free RAM
   so evicted weights stay in the page cache.
3. **Stop accidental GPU use.** Set `RERANK__DEVICE` and `ASR__DEVICE` explicitly. Start with `cpu` for both and
   measure the rerank time for 50 pairs; if it is too slow, give the reranker the GPU and count it in the budget
   instead of leaving it to chance.
4. **Keep the embedder from evicting a chat model.** Run `bge-m3` on the CPU *inside Ollama* (`num_gpu: 0` on the
   native `/api/embed`): same weights and the same registry identity, so thresholds stay valid. Confirm that the
   vectors match the GPU ones (cosine ≥ 0.9999 on 200 texts) before switching.
5. **The vision model is exclusive.** Figure description stays a background phase; with interactive priority (4.17) a
   chat turn during it costs one swap-in rather than repeated thrashing.
6. Stage progress and progressive verified reveal through the streaming response.

Budget to confirm by measurement: generator 2.33 + verifier 3.11 GiB of weights + two KV caches + buffers ≤ 6.0 GiB;
RAM: Ollama's page cache for all models (about 6.5 GiB) + reranker + Whisper + PostgreSQL within 15 GiB without swap.

### 5.2 Kaggle T4 x2 (about 15 GiB per GPU, 4 CPU cores, about 30 GB RAM)

Goal: zero model loads after warm-up, generator and verifier working at the same time.

| Device | Resident | Settings |
|---|---|---|
| Physical GPU 0, Ollama `:11434` | generator + vision model (7.9 GiB of weights [M] + KV caches) | `MAX_LOADED_MODELS=2`, `NUM_PARALLEL=1` (2 only after the budget is measured), `KEEP_ALIVE=30m` |
| Physical GPU 1, Ollama `:11435` | verifier (3.11 GiB + KV) | `MAX_LOADED_MODELS=1`, `NUM_PARALLEL=2`, `KEEP_ALIVE=30m` |
| Physical GPU 1, API process | embedder + reranker, fp16 | `EMBED__DEVICE=cuda:1`, `RERANK__DEVICE=cuda:1`, `CUDA_VISIBLE_DEVICES=1` |
| Physical GPU 1, worker process | embedder | same; the worker never reranks |
| CPU | Whisper, Docling | unchanged until GPU 1 shows at least 5 GiB free at peak; the previous out-of-memory error came from exactly this combination |

Estimated GPU 1 total: verifier about 4.5 GiB with two slots, two embedder copies about 2.5 GiB, reranker about
1.5 GiB: about 8.5 GiB of 15 [E]. Every number must be replaced by the smoke test's placement proof and a peak reading.

Then: interactive worker and bulk-job yielding; a pipelined bank (generate on GPU 0 while verifying on GPU 1);
streaming with overlap (4.14 level 3).

Files that must change together for the placement: `config/kaggle.env.example`, the service environment and
`verify_devices()` in `kaggle/StudyCompanion.ipynb` cell 1 (it currently asserts `CUDA_VISIBLE_DEVICES=""` for the API
and the worker and resets the device keys on every sync), `kaggle/README.md`, `backend/tests/test_kaggle_notebook.py`,
`backend/tests/test_devices.py`.

Optional: serve the embedder from Ollama on GPU 1 (needs a per-role endpoint for `embed`). It would give both profiles
the same embedder identity, so calibrated thresholds would transfer; today they do not. Kaggle has not produced data
yet, so the switch costs nothing now and a re-ingest later.

### 5.3 What stays fixed on both

- Generator `qwen`, verifier `gemma`; `VERIFY_MIN_LEVEL` unchanged; every verifier call a fresh run.
- Every claim, enrichment claim, prerequisite edge and bank question gets exactly the checks it gets today.
- Weights and quantization unchanged, so calibrated thresholds stay valid. Any change of model, quantization or
  embedder identity requires recalibration (`eval/calibrate.py`) and is outside this plan's quick wins.

### 5.4 Options that change quality or assurance

| Option | Mark | Rollback when |
|---|---|---|
| 8-bit KV cache | [QUALITY] | Verifier agreement on the frozen set < 98%, any supported ↔ contradicted flip, or invalid-output rate up by more than 1 point |
| Smaller verifier batches / `direct_answer` verified first | [ASSURANCE] | Same agreement gate; or more supported verdicts on the known-unsupported claims of `eval/gold/heldout/claims.jsonl` |
| Per-prompt `num_predict` caps | [QUALITY] | Any prompt's invalid-output or truncation (`done_reason = length`) rate above baseline |
| Skipping repair in selected cases | [QUALITY] | Coherence score of the tutor rubric drops by 0.3 or more |
| Passage de-duplication inside a verifier batch | [ASSURANCE] | Agreement gate fails, or any verdict cites support outside the claim's ids more often than baseline |
| Voice without word timestamps | [QUALITY] | Any transcript differs from the baseline transcript on the test clips |
| `large-v3-turbo` for voice | [QUALITY] | Word error rate worse than `large-v3` beyond the agreed margin, English or Hindi |
| Vision role served by the verifier's weights on the laptop | [QUALITY] [ASSURANCE] | Not recommended; listed in section 8 only as an experiment |

---

## 6. Prioritized execution plan

Gains are estimates until B0 exists. Complexity: S = under a day, M = days, L = a week or more.

### 6.1 Quick wins

| ID | Action | Priority | Expected gain [E] | Quality risk | Cx | Depends on | Files | Validation | Rollback trigger |
|---|---|---|---|---|---|---|---|---|---|
| Q1 | Instrumentation of 2.1 and `app.bench` | P0 | None directly; unblocks everything | None | M | — | `llm.py`, new `timing.py`, new `bench.py`, `tutor.py`, `retrieval.py`, `grounding.py`, `tests/fakes.py` | Bench runs with fakes in CI; B0 produced on both profiles | Any change in `input_sha256` for an unchanged input |
| Q2 | Warm, co-resident models: `keep_alive` on requests; server settings per profile; Kaggle GPU 0 holds generator + vision | P0 | Removes most loads; seconds per switch | None (same weights) | S | Q1 | `llm.py`, `config.py` (one setting), notebook cell 1, `docker-compose.gpu.yml`, `docs/gpu-deployment.md`, README | `load_duration ≈ 0` after warm-up; `size_vram == size`; smoke placement proof | Any model partly on CPU, or an out-of-memory error |
| Q3 | Explicit devices for reranker and Whisper on the laptop | P0 | Stops eviction caused by in-process models | None | S | Q1 | `.env.example`, README | VRAM trace shows only Ollama models; rerank time recorded | Rerank on CPU slower than the swaps it avoids |
| Q4 | Token-budget batching for the three verifier prompts and a prompt-size guard | P0 | Removes truncation; avoids pathological long batches | None to positive | S | `tokens_in` query | `grounding.py`, `taxonomy.py`, `config.py` | `max(tokens_in) < num_ctx` for every prompt; verdict counts unchanged on a replay | More fail-closed drops than baseline |
| Q5 | Per-prompt `num_predict` caps from measured p95 | P1 | Bounds runaway calls (20 s observed, far more possible) | Low [QUALITY] | S | Q1 data | `config.py`, `llm.py` (`ChatClient.chat` signature), `tests/fakes.py` | Invalid-output and `done_reason = length` rates not above baseline | Either rate rises |
| Q6 | Embedding cache keyed by (model id, text hash) | P1 | Removes re-embedding on retry and rebuild | None (identical vectors) | S | — | `llm.py`, one migration | Retry of a build makes zero embed calls; vectors bit-identical | Any vector mismatch |
| Q7 | Preload in-process models at process start; one Docling converter per worker | P2 | Removes first-use delay in chat and voice | None | S | Q3 | `main.py`, `worker.py`, `ingest/pdf.py` | Cold chat and first voice job timed | Start-up memory above the ceiling of section 7 |
| Q8 | Voice without word timestamps | P2 | Less ASR work per clip | [QUALITY], expected none | S | Q1 | `ingest/media.py`, `voice.py` | Transcripts identical on the test clips | Any difference |

### 6.2 Medium changes

| ID | Action | Priority | Expected gain [E] | Quality risk | Cx | Depends on | Files | Validation | Rollback trigger |
|---|---|---|---|---|---|---|---|---|---|
| M1 | Interactive worker (`--kinds`) for voice now and chat later; bulk jobs yield while an interactive job is active | P0 | Voice and chat no longer wait behind bank or ingest calls | None | M | Q1 | `worker.py`, `jobs.py`, `assessment/bank.py`, `taxonomy.py`, `ingest/jobs.py`, notebook, README | Concurrent conditions (b) and (c) of 2.3 | Bulk jobs starve (no progress for 10 minutes with no chat active) |
| M2 | Streaming response with stage events; answer first, then micro-check, repair swap-in and translation | P0 | First progress under a second; answer shown before post-processing | None for stages and deferral (text shown is already verified) | M | Q1 | `main.py`, `tutor.py`, `grounding.py`, `frontend/src/Chat.tsx`, `api.ts`, `answerView.ts` | Same stored answer rows as the non-streaming path for the 24 bench questions | Any difference in stored claims, citations or learner events |
| M3 | Progressive verified reveal: `direct_answer` checked and shown first | P1 | Earlier first verified content | [ASSURANCE] batch composition | M | M2, Q4 | `grounding.py`, frontend | Verifier-agreement gate on the frozen set | Gate fails |
| M4 | Phase-batched bank fill on single-GPU endpoints | P1 | Switches per question from 2 to 2/K | None | M | Q1 | `assessment/bank.py` | Same verification rows per question; swaps counted | Lost candidates after a crash test |
| M5 | Kaggle: embedder and reranker on GPU 1 | P1 | Removes the CPU cost of step 3 if [H] of rank 6 holds | None (same models; fp16 needs a check) | M | Q1, Q2 | files listed in 5.2 | Placement proof; rerank scores within 1e-3 of CPU; retrieval order unchanged | Out-of-memory, or changed ranking |
| M6 | Laptop: embedder on CPU inside Ollama | P2 | One less eviction per turn | None if vectors match | S | Q1 | `llm.py` (`EndpointEmbedder` to native `/api/embed`) | Cosine ≥ 0.9999 against GPU vectors | Mismatch |
| M7 | Independent verifier work in parallel (`outside` claims alongside course claims; equation repair alongside verification) | P2 | Shorter verification phase on Kaggle | None (same inputs per call) | M | Q2, M5 | `grounding.py` | Identical verdicts against serial on the frozen set | Any verdict difference beyond the serial run-to-run noise |
| M8 | One VLM description per identical image within a source | P2 | Fewer VLM calls on decks with repeated graphics | None | S | — | `ingest/jobs.py`, `ingest/figures.py` | Unit count unchanged; VLM calls reduced | Different description for the same bytes needed |

### 6.3 Architectural changes

| ID | Action | Priority | Expected gain [E] | Quality risk | Cx | Depends on | Files | Validation | Rollback trigger |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Lesson generated with `stream: true`, parsed incrementally, parts verified on GPU 1 while later parts are written (Kaggle) | P2 | First verified content before generation ends | [ASSURANCE] as M3 | L | M2, M3, M5 | `llm.py`, `grounding.py` | Agreement gate; identical final answers against M3 | Gate fails or partial-JSON errors above 1% |
| A2 | Durable `chat_turn` job on the interactive worker | P2 | Turns survive restarts and reconnects; progress by polling | None | L | M1, M2 | `tutor.py`, `main.py`, `worker.py`, one migration, frontend | Kill the API and the worker mid-turn: the turn completes once | Duplicate answers or learner events after recovery |
| A3 | Pipelined bank and taxonomy on two GPUs; `NUM_PARALLEL` > 1 for bulk work | P3 | Higher bulk throughput on Kaggle | None (same checks) | L | M1, M4, M5 | `assessment/bank.py`, `taxonomy.py` | Same servable set properties; throughput measured | Memory ceiling exceeded |

### 6.4 Optional experiments

| ID | Experiment | Quality risk | Cx | Depends on |
|---|---|---|---|---|
| X1 | 8-bit KV cache | [QUALITY] | S | Q1 |
| X2 | `llama-server` on Kaggle with the same GGUF files, prefix-cache control | Low | M | Q1, adapter in `llm.py`/`config.py` |
| X3 | Speculative decoding on `llama-server` | None in principle | M | X2 |
| X4 | Strict grammar versus JSON mode: tokens/s and validity per prompt | [QUALITY] | S | Q1 |
| X5 | `group_topics` returning concept positions instead of names (shorter output) | [QUALITY] | S | Q1 |
| X6 | Verifier prompts with passages first, for prefix reuse | [QUALITY] | M | Q1 |
| X7 | Skip repair where it is known to change nothing | [QUALITY] | S | M2 data |
| X8 | `large-v3-turbo` for voice only | [QUALITY] | S | Q8 |
| X9 | vLLM for bulk jobs on one T4 | New model version: recalibration | L | A3 |

---

## 7. Acceptance targets

The **relative** targets are binding. The absolute numbers are provisional and must be reset once B0 exists; they are
not predictions.

| Metric | Target | Provisional absolute (laptop / Kaggle) |
|---|---|---|
| Time to first visible progress | Independent of model speed | ≤ 1 s / ≤ 1 s |
| Time to first verified content, warm, `course_supported` | ≥ 40% below B0 total after M2+M3 | ≤ 25 s / ≤ 15 s |
| Total response, normal tutor chat, warm, p50 | ≥ 30% below B0 after Q2–Q5, M1, M2 | ≤ 45 s / ≤ 30 s |
| Total response, p95 | ≤ 2 × p50 | — |
| Taxonomy time per content unit (all stages / units) | ≥ 25% below B0; zero repeated work on retry | Set from B0 |
| Bank time per servable question | ≥ 30% below B0 on the laptop after M4 | Set from B0 |
| Model loads per chat turn, warm | 0 where the models fit together; otherwise ≤ 2 | 0–2 / 0 |
| Model loads per bank question | ≤ 2/K on one GPU; 0 on Kaggle | — |
| Structured-output success (first attempt / after retry) | Not below B0; goal ≥ 97% / ≥ 99.5% | — |
| `done_reason = length` or repeat-abort rate | ≤ B0, goal < 0.5% | — |
| Embedding cache-hit rate on a retried or rebuilt job | ≥ 95% | — |
| Prompt above 95% of `num_ctx` | 0 calls | — |
| Peak VRAM | ≤ 5.7 GiB / ≤ 14 GiB per GPU, every model `size_vram == size` | — |
| Peak RAM | No swap growth during a turn; ≤ 13 GiB / ≤ 24 GiB | — |
| Quality gates of section 8 | All pass for every merged change | — |

---

## 8. Experiment matrix

Rules: one factor per experiment; same course, questions, prompts, seeds and model digests; three warm repeats;
results written by `app.bench` with provenance; compare against B0 or the previous accepted state.

Quality gates (record all of them for every experiment):

| Gate | Method | Pass |
|---|---|---|
| G1 schema validity | Invalid-output and second-attempt rates per prompt from `model_runs` | Not above A by more than 1 point |
| G2 citation and grounding | Share of shown source claims whose citations are a subset of the verifier's supporting ids (must stay 100% by construction); refusal rate; `eval/rag_eval.py` once a judge is configured | No regression; judge metrics within the bootstrap interval |
| G3 verifier agreement | `app.bench replay` on the frozen verifier inputs: verdict agreement between A and B, and A against A as the noise floor; plus the labelled claims of `eval/gold/heldout/claims.jsonl` | ≥ 98% agreement, zero supported ↔ contradicted flips, no more accepted known-unsupported claims |
| G4 tutor quality | Blind human rating of the 24 answers, A and B shuffled: correctness, completeness, coherence, fit for a beginner (1–5) | Mean per criterion not lower by 0.3 or more |
| G5 taxonomy | Concept and topic counts, tagged-unit share, accepted edges, edge precision on `eval/gold/calibration/prereqs.jsonl`, synonym F1 on `synonyms.jsonl` | Within run-to-run variation of A |
| G6 assessment | Servable rate per try, blind-check pass rate, human spot check of 30 questions (key correct, answerable from the cited passages) | Not below A |
| G7 multimodal | 20 figures: human check that visible labels and values appear in the description | Not below A |

| ID | Factor | A | B | Record | Decision |
|---|---|---|---|---|---|
| E1 | Keep-alive and co-residency | Current server settings | Section 5 settings | Latency per stage, loads per turn, VRAM, RAM | Adopt if loads fall and no model leaves the GPU |
| E2 | Context size per role (laptop grid of 5.1) | 8192 / 8192 | Each grid cell | `size_vram`, loads, truncation count, G1, G3 | Smallest contexts with zero truncation and both models resident |
| E3 | KV cache type | f16 | q8_0 | VRAM, tokens/s, G1, G3, G4 | Adopt only if G1, G3, G4 pass |
| E4 | Reranker device | CPU | GPU fp16 | Rerank seconds, score delta, final top-8 identity, VRAM | GPU if ranking identical and the budget holds |
| E5 | Embedder placement (laptop) | Ollama GPU | Ollama CPU (`num_gpu: 0`) | Embed seconds, cosine to A, evictions per turn | CPU if cosine ≥ 0.9999 and loads fall |
| E6 | Verifier batching | Fixed 12 / 10 | Token budget | `tokens_in`, calls, latency, G3, G5 | Adopt if truncation is gone and G3 passes |
| E7 | `num_predict` | 4096 everywhere | Per-prompt caps | Worst-case latency, `done_reason`, G1 | Adopt if G1 passes |
| E8 | Verification order | One pass after generation | `direct_answer` first | First verified content, total, G2, G3 | Adopt if G3 passes |
| E9 | Deferred post-processing | Micro-check, repair, translation before the answer | After the answer | Time to answer, stored rows identical | Adopt if rows are identical |
| E10 | Bank scheduling (one GPU) | Per question | Phase batches of K = 4, 8 | Seconds per servable question, loads, G6 | Largest K with safe checkpointing |
| E11 | Verifier slots (Kaggle) | `NUM_PARALLEL=1` | 2 | Verification phase time, VRAM, G3 | Adopt if G3 matches the noise floor |
| E12 | Overlapped verification (Kaggle) | E8 state | Streamed generation with early verification | First verified content, total, G2, G3 | Adopt if G3 passes |
| E13 | Structured mode | Strict grammar | JSON mode | Tokens/s, G1 per prompt | Information for prompt-level choices only |
| E14 | Voice timestamps | On | Off | Real-time factor, transcript equality | Adopt if identical |
| E15 | Runtime (Kaggle) | Ollama | `llama-server`, same GGUF | Tokens/s, prompt tokens/s, G1, G3 | Consider only with a clear, repeatable gain |
| E16 | Vision model on the laptop | `qwen2.5vl:7b` | `gemma3:4b` (the verifier's weights) | Swaps during ingest, G7, G2 | Experiment only; not recommended for adoption |

---

## 9. Final recommendation

### 9.1 The five changes to implement first

1. **Q1 — Instrumentation and `python -m app.bench`.** Record Ollama's timing fields and per-stage spans, then produce
   B0 on both profiles. Every other decision depends on it.
2. **Q2 + Q3 — Keep the right models warm and stop accidental GPU competition.** Explicit `keep_alive`, per-profile
   server settings, generator and vision model together on Kaggle GPU 0, explicit devices for the reranker and Whisper
   on the laptop.
3. **Q4 + Q5 — Size batches by tokens and cap output per prompt.** Removes silent truncation and bounds runaway calls.
   The first of these is also a correctness fix.
4. **M1 + M4 + Q6 — Interactive work first.** A second worker for interactive kinds, bulk jobs that yield to chat and
   voice, phase-batched bank fill on one GPU, and an embedding cache.
5. **M2, then M3 — Show progress at once and verified content early.** Stage events through a streaming response; the
   answer before micro-check, repair and translation; then `direct_answer` verified and shown first, behind the
   verifier-agreement gate.

### 9.2 Changes explicitly not recommended

- Removing, sampling or skipping any verification step, or showing a claim before its own check has passed.
- A verifier of the generator's family, self-verification, or a lower `VERIFY_MIN_LEVEL`.
- Reusing verifier verdicts across requests or jobs.
- A smaller model for `classify_query` or `sufficiency`.
- Weights below Q4 for the verifier, or any model or quantization change presented as a speed-up without
  recalibration and the section 8 gates.
- Reducing `FINAL_K`, the rerank pool, the history window, `SEMANTIC_TOP_K` or the evidence pack to save tokens.
- Merging several units into one `extract_concepts` call.
- vLLM on the laptop; vLLM anywhere before an Ollama baseline exists.
- Any setting that lets a model span both Kaggle GPUs, or that assumes their memory adds up.
- Database tuning before the baseline shows that SQL matters.

### 9.3 Profiling required before implementation

1. On an installation that has run chat: the two SQL queries of 2.1 (latency, token counts, retry rate, prompts near
   the context limit). This alone confirms or refutes ranks 4 and 5.
2. B0 on the laptop and on Kaggle with `app.bench`: cold, warm, concurrent (2.3).
3. Load seconds for each model, from `load_duration`, with RAM both free and under pressure.
4. `/api/ps` for generator and verifier loaded together on the laptop at each context size of the 5.1 grid.
5. Rerank time for 50 pairs on the laptop CPU, the laptop GPU and the Kaggle CPU.
6. Whether the installed Ollama reloads a model when `num_ctx` changes, honours `keep_alive` per request and reports
   `prompt_eval_count` for a cached prefix.
7. How often `repair_lesson`, `repair_equation` and the synchronous `bank.generate_one` run per 100 chat turns.
8. Peak VRAM per Kaggle GPU with the section 5.2 placement, and the first real Kaggle run at all (NEEDED N5).

### 9.4 Rollout and rollback

| Step | Content | Gate to proceed | Rollback |
|---|---|---|---|
| 0 | Q1; B0 on both profiles | Baseline table complete | Revert the commit; no data change |
| 1 | Q2, Q3, Q7: configuration and warm-up | E1 passes; placement proof passes | Restore the previous environment values; no code path depends on them |
| 2 | Q4, Q5, Q6, Q8 | E6, E7, E14 pass | Each behind its own setting (batch budget, cap table, cache on/off); set it back |
| 3 | M1, M4 | Concurrent conditions improve; E10 passes; crash test loses nothing | Run one worker with every kind; bank back to per-question mode |
| 4 | M2 | Stored rows identical to the non-streaming path (E9) | The frontend falls back to `POST /chat`, which stays in place |
| 5 | M3, M5, M6, M7 | E8, E4, E5, E11 pass | Per-change setting; Kaggle device keys back to the CPU policy |
| 6 | A1, A2, A3 and experiments | Each experiment's decision rule | Feature settings off; the previous path is kept until two releases pass the gates |

Every step is merged alone, with its benchmark result and gate results stored in `eval/results/`. A step whose gate
fails is reverted before the next one starts. The non-streaming `POST /chat`, the strict path used by evaluation and
calibration, and both deployment profiles stay working at every step.
