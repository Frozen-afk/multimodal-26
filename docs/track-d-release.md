# Track D release and evidence runbook

This release preserves the existing ingestion, learner, assessment, voice and visual pipelines. New work connects
learner evidence to teaching, adds brief/deep modes and separates chat readiness from bulk preparation. Cloud accounts,
multi-user authentication and distributed inference remain post-demo work.

## Regression evidence

Code commit `31b8ad1` passes [Linux CI](https://github.com/arywk40-hue/Multimodal-2026/actions/runs/38055857898):
809 backend tests, 71 frontend tests, typechecking and production build. This includes the Linux numerical sandbox,
queue and learner regressions and the actual RAGAS framework through fake local adapters. It is integration evidence,
not a measurement of real-model quality, GPU latency or personalization effectiveness.

## Update the GPU installation

```sh
cd ~/Multimodal-2026
git pull --ff-only origin main
export PATH="$HOME/.local/share/multimodal-runtime/bin:$PATH"
python scripts/upgrade_tutor_config.py
python scripts/home_gpu.py restart
python scripts/home_gpu.py status
```

The upgrade changes prompt pins only, adds missing visual pins and keeps a private backup of `.env`. It does not change
models or erase course data. `tutor_answer.v3.txt` remains immutable; the new version is v4. An old explicit v3 pin fails
with the upgrade command before a restart stops working services.

The course response now includes `chat_ready`, `practice_ready`, `map_ready`. Chat requires a complete, ready source
with active embedded content. The overall progress still covers ingestion, taxonomy and bank preparation. Before a
taxonomy is active, concept-scoped retrieval and learner updates are unavailable; source-backed explanations work.
The chat composer defaults to Brief, offers Deep and allows a brief answer to be expanded or its related topic studied.

## One coherent real course

Use a textbook/PDF, a PPTX deck and a short lecture video covering the same material. Upload all three through the app.
Do not call synthetic fixtures real course data. Record which parser, converter, ASR and vision models actually ran.
Check `ffprobe`, `ffmpeg` and `soffice` before recording the demo; a missing tool is a blocker for its modality.

Choose the course id from `/courses`, then run:

```sh
course_id=2
mkdir -p data/benchmark
python eval/course_benchmark.py audit --course-id "$course_id" > data/benchmark/course-audit.json
python eval/course_benchmark.py draft --course-id "$course_id" --dataset data/benchmark/course-v1.jsonl
```

Audit output records actual tagging statuses, warnings, readiness and question counts. Draft creates 30 cases:
10 direct, 4 multi-source, 4 diagram, 4 numerical and 8 off-material. Gold locations come from selected indexed units,
not model-written page numbers. The adjacent evidence file records source hashes, excerpts and generator identity.
Drafts are model-authored and explicitly unreviewed. If a modality or supporting evidence is missing, fix ingestion
instead of weakening the test set.

Review each question, reference answer and cited page/timestamp in the source files. Correct the `unit_ids` and `gold`
together when necessary. Set `human_reviewed` to true and `reviewed_by` to the actual reviewer only after this check.
Then freeze:

```sh
python eval/course_benchmark.py freeze --course-id "$course_id" --dataset data/benchmark/course-v1.jsonl
```

Freeze requires all 30 reviewed cases, the prescribed distribution, valid locations, distinct questions, figure
evidence for diagram cases, two files for multi-source cases, and ready PDF/PPTX/video sources. Evaluation refuses
edited labels or different source hashes. Further revisions use a new dataset version; do not tune on this frozen set.

## Actual framework metrics and human review

For an initial single-source/video course, `eval/pilot_ragas.py --course-id 7 --questions 6` runs actual RAGAS
without pretending the full multimodal benchmark is complete. It drafts six source-backed questions and reference
answers, generates strict course answers, and reports all four framework scores with valid/failed sample counts.
Use the separate evaluation environment below. Its references are model-authored and unreviewed; every report is
non-final, with evaluator overlap, source hashes and provisional thresholds disclosed. Draft questions are saved
before inference. The pilot does not establish refusal accuracy, exact-location citation accuracy or personalization
effectiveness and does not replace the human-reviewed 30-case benchmark.

To review an existing pilot and add eight off-material questions, use:

```sh
python eval/pilot_ragas.py --course-id 7 --prepare-review eval/results/pilot_ragas_TIMESTAMP.json \
  --dataset data/benchmark/ml-team-review.jsonl
```

The template never marks a case reviewed. Check and edit each reference answer, unit id and source location; check
that the off-material queries really are outside the course. Only after review set `human_reviewed` to true and
`reviewed_by` to the actual reviewer's name on each JSONL row. Then, using the separate evaluation environment:

For an easier terminal review, run `python eval/review_dataset.py --dataset data/benchmark/ml-team-review.jsonl
--reviewer "Your name"` (on one line). It shows each unreviewed case and its locations, records a review only after
you type `REVIEWED`, allows a corrected reference, and saves after every case with an original-file backup.
Use `SKIP` when the evidence has not been checked or locations need editing, and `QUIT` to continue later.

```sh
"$eval_python" -u eval/pilot_ragas.py --course-id 7 --dataset data/benchmark/ml-team-review.jsonl
```

This reruns source-only answers for the exact team-reviewed questions, scores covered answers with actual RAGAS,
and scores off-material cases separately with citation/refusal metrics. It records the input hash and actual sample
counts. Missing reviews or invalid locations stop scoring. Reviewed references do not calibrate thresholds or make
the evaluator independent; this remains a non-final course evaluation. The original strict 30-case multimodal
freeze workflow below is unchanged.

RAGAS 0.2.15 is an evaluation-only dependency. Create a separate evaluation environment inheriting the installed
runtime packages; the deployed API environment remains unchanged:

```sh
python -m venv --system-site-packages "$HOME/.local/share/multimodal-eval"
eval_python="$HOME/.local/share/multimodal-eval/bin/python"
"$eval_python" -m pip install --timeout 120 --retries 8 -r eval/requirements-ragas.txt
"$eval_python" -m pip install --no-deps -e backend
"$eval_python" eval/course_benchmark.py run --course-id "$course_id" --dataset data/benchmark/course-v1.jsonl
```

The adapter uses the configured local judge if one exists, otherwise the installed verifier (Gemma in the GPU profile).
It calls the existing native model client with thinking disabled for JSON responses and runs framework calls serially.
Reports disclose the evaluator's model/version/family and any overlap with production roles. Gemma evaluation is not
an independent audit; compare it with human labels. RAGAS telemetry is disabled by default.

The full 30 cases receive citation/refusal metrics and measured latency. The 22 covered cases receive actual RAGAS
faithfulness, response relevancy, context precision and context recall; off-material cases are evaluated for refusal.
Each metric reports valid/failed sample counts. Failed model/parser evaluations remain missing, never fabricated zeros.
`--skip-ragas` runs citation/refusal checks only and explicitly leaves framework evaluation incomplete.

The result has an adjacent `.review.jsonl` file containing 20 selected answers across all five question types.
Check the claims and citations, fill `supported` (appropriate refusal for off-material cases), `usefulness_1_to_5` and
the actual `reviewer`. Complete the review with the real result/review filenames:

```sh
python eval/course_benchmark.py review --result eval/results/course_benchmark_TIMESTAMP.json \
  --review eval/results/course_benchmark_TIMESTAMP.review.jsonl
```

This creates a new reviewed report and keeps the original result. Provisional thresholds or missing/failed framework
metrics still prevent final status. Human support and usefulness rates are reported even if they are poor.

## Personalization and latency evidence

Use the existing simulator with a ready real question bank:

```sh
python eval/simulate.py --course-id "$course_id" --students 30 --sessions 5 --per-session 15 --allow-provisional
python scripts/inference_report.py --limit 2000
```

The provisional flag permits an explicitly provisional report; it does not validate thresholds. Remove it only after
calibration. Simulations compare adaptive, random and syllabus policies on matched seeds. Reports include actual
served counts, expected counts and a warning when bank exhaustion or selection limits make practice coverage unequal.
Do not claim superiority from unmatched coverage or negative/uncertain results. No learner mathematics was changed.

The tutor reads up to five relevant concepts, three weak prerequisites and three recorded misconceptions from current
learner state. It passes these plus the existing goals/exam/language fields as data to the prompt. This reads state only;
mastery still changes from graded evidence, while passive reading only changes exposure. A cold-start learner is not
treated as confidently knowledgeable on the basis of a self-rating. Assessments and strict evaluation preserve their
source-only paths.

Record narrow brief answers and deep lessons separately. Include interactive visual generation as a separate stage;
it still happens after verified text and may add two model calls. GPU measurements and browser/citation/microphone
checks must run on the actual target machine; local fake tests are not model-quality evidence.

## Seven-minute demonstration storyboard

| Time | Evidence shown |
|---|---|
| 0:00-0:45 | Problem, one coherent course, PDF/slide/video upload and capability readiness |
| 0:45-2:15 | Brief grounded answer; exact PDF page, slide and video timestamp; deep follow-up |
| 2:15-3:00 | Figure explanation/interactive visual and an off-material refusal or labelled enrichment |
| 3:00-4:30 | Scoped MCQ, short answer and numerical assessment, with cited grading and misconception feedback |
| 4:30-5:30 | Updated mastery, weak topics, revision schedule and learner-aware follow-up |
| 5:30-6:30 | Real benchmark table, evaluator overlap, simulation coverage and honest limitations |
| 6:30-7:00 | Architecture, one-GPU constraints and the next scaling boundary |

Prepare the course and caches before recording; if moving from a live upload to an already prepared course, label the
transition and elapsed processing time. Do not portray cuts as real-time inference. Optional voice must be tested on
localhost or trusted HTTPS. Record the actual software, review the video for private material, then publish the
required 3-10 minute YouTube demonstration from the owner's account. A storyboard is not a completed video.
