# Evaluation (Slice 5)

Design source: `SPEC.md` §2.3, §12. Code: `eval/` (`calibrate.py`, `rag_eval.py`, `simulate.py`, `run_all.py`, `common.py`, `gold/`; real-course benchmark: `course_benchmark.py`, `review_dataset.py`, `ragas_adapter.py`).

## Status of the numbers

Every result JSON/Markdown carries `status`. **Fake-provider results are always `PENDING real-model evaluation` (`final: false`).** They
prove that the pipeline, the metrics and the result files work; they are not model performance and must not be quoted as such. A result
is `FINAL` only if the provider is `real`, no provisional threshold was used, and the split is heldout. No real-model run exists yet.

## Splits and the manifest

```
eval/gold/  corpus/intro_ml.pdf
  dev/rag.jsonl                     48 questions (topics 0-9)             iterate freely
  calibration/rag.jsonl             51 (topics 0-9, phrasings not in dev/heldout), ~24% off_material
  calibration/synonyms.jsonl        cluster_distance + tag_min_cosine     (pairs + matches)
  calibration/prereqs.jsonl         edge_confidence
  calibration/crosslinks.jsonl      crosslink_cosine
  calibration/dedup.jsonl           dedup_stem_cosine (paraphrase vs distinct same-concept stems)
  heldout/rag.jsonl                 72 (topics 10-19)                     final numbers only
  heldout/synonyms.jsonl, prereqs.jsonl, claims.jsonl                     taxonomy and claim-support numbers
  MANIFEST.json                     sha256 of the corpus and of every split file
```

`python eval/gold/build.py build5 | freeze5 | verify`. `freeze5` adds the files to `MANIFEST.json` and refuses if an entry already in it
would change. `check_manifest()` (called by `rag_eval`, `simulate`, `run_all`) stops on any modified listed file **and** on any `*.jsonl`
in `dev/`, `calibration/` or `heldout/` that the manifest does not list. `calibrate.py` additionally refuses everything under `heldout/`;
`rag_eval.py` refuses `--tune` on heldout and never reads the calibration split.

What is honest about the gold data: it is templated from one synthetic 20-topic course, so it measures plumbing and location accuracy,
not free-form language variety. `claims.jsonl` labels are **constructed** (verbatim sentence = supported; sentence + invented fact = partial;
another topic's sentence cited to this page = unsupported; altered number = contradicted), not human annotations; replace them with human
labels of real system answers before quoting a claim-support number. Heldout prerequisite pairs are few (14). The slice-5 files were
regenerated once before any heldout evaluation (the first synonym wording was too hard for the fake lexical embedder); the original
manifest entries (`corpus/intro_ml.pdf`, `heldout/rag.jsonl`) never changed.

## Calibration (`calibrate.py`)

| Threshold | Data | Objective |
|---|---|---|
| `sufficiency` | `calibration/rag.jsonl`, top reranker score of the production retrieval (`full`) | max refusal F1 (refuse when score < t; positive = off_material, everything else answerable) |
| `cluster_distance` | `synonyms.jsonl` pairs | max pair F1 |
| `tag_min_cosine` | `synonyms.jsonl` matches | max recall at precision >= 0.9 |
| `crosslink_cosine` | `crosslinks.jsonl` | max F1 |
| `dedup_stem_cosine` | `dedup.jsonl` | max F1 |
| `edge_confidence` | `prereqs.jsonl` | max edge F1 (direction must match) |

Each is stored per scoring model with its score quantiles, n, objective, metrics and the file sha256, and activates that row
(`eval/calibrate.py <name> <file> [--course-id N]`). Sufficiency needs an ingested course; its scoring runs in a rolled-back transaction.

## RAG evaluation (`rag_eval.py`)

For each mode (`vector`, `hybrid`, `rerank`, `full`) on heldout: citation precision/recall (micro and macro, page/time level and region
level), top-1 location accuracy at source / page-or-time / region level, refusal precision/recall/F1 (positive = off_material; ambiguous
counts with the rest), per-type breakdowns, 95% percentile bootstrap CIs over questions. Answers with no gold (off_material, ambiguous) are
excluded from citation metrics; a refusal of an answerable question counts as precision 0 and recall 0 in the macro averages.

**Scope.** `rag_eval` and `calibrate.py` run the strict path (`retrieval.search(..., enrich=False)`, prompt `answer`): course-only answers and yes/no sufficiency. The enriched tutor that `POST /chat` uses by default (query categories, general-knowledge blocks; SPEC §7.1, §8.1) is **not** measured by any metric here; its validation is NEEDED I6.

Claim and context metrics use the same verification code as the product (`grounding.verify_batch`):

- **Claim-support accuracy**: the system's verifier on `claims.jsonl` (cited locations resolved to the source units on that page) against the
  label, reported as supported-vs-rest accuracy and supported precision/recall; judge agreement as Cohen's kappa (4 classes, and supported vs rest).
- **Shipped-claim support rate**: among shown source claims that equal a labelled claim (normalised text), the share labelled supported. The
  share of shown claims that are labelled at all is reported next to it; with self-generated claims it can be low.
- **Judge-scale support rate**: the `judge` role labels every shown source claim against its own citations. Judge family vs `gen`/`verify` is
  recorded and flagged.
- **RAGAS-style** (simplified, judge role, no `ragas` package): faithfulness = judged-supported shown claims over the whole retrieved
  context; answer relevancy = does the answer address the question (0/1, new prompt `judge_relevance.v1`); context precision = average
  precision of the ranked retrieved units by judged relevance (questions with gold); context recall = share of reference-answer sentences the
  judge finds supported by the retrieved context.
- **Taxonomy** (heldout): synonym pair F1 of the real clustering (`taxonomy.cluster` at the calibrated distance), tag-match precision/recall,
  prerequisite precision/recall on `prereqs.jsonl`, accepted graph edges vs the gold corpus prerequisite table, untagged / needs-review
  fractions and size warnings.

## Simulated students (`simulate.py`)

As SPEC §12.3: hidden abilities with a prerequisite-shaped mean, learning rate, forgetting half-life, injected misconceptions, a 3PL response
model (guess 0.25 for mcq, slip 0.1, per-item alpha and b_true = initial b + noise) that differs from the learner's logistic model. The three
policies share students (same seed = same student, same days between sessions) and run the real `selection` (adaptive), grading and learner;
random draws uniformly with replacement from the bank, syllabus walks the syllabus with an easy -> medium -> hard ramp over the sessions.
Choices the spec left open: mcq and numeric questions only (short answers need an LLM marker); forgetting applies to the learned gain
`a - a0`; the learner's `b` updates during a policy run and is restored before the next policy; metrics per student are averaged with a bootstrap
over students; adaptive-minus-baseline differences are paired by seed. Metrics: RMSE and AUC of `p`, calibration curve, RMSE of `m` vs
`sigmoid(a)` and coverage `|theta_eff - a| <= 2 sqrt(var)` on practiced concepts at the last session, true mastery gain per session and net
change per session, repetition rate (the identical rendered question again, or a different question with the same signature or stem cosine >= the dedup threshold, against an earlier assessment; a numeric question re-asked with fresh parameters is not a repeat, as in the selection rule), questions served per student (adaptive can serve fewer when the bank runs dry), misconception recall
(all injected, and among those whose distractor was shown), AUC by session index. Dev seeds 0-999 are for tuning; reported numbers use
heldout seeds 10000-10999 (default the first 30). Results are reported whatever the outcome.

## Running

```bash
# deterministic stand-ins, disposable database (writes PENDING results to eval/results/)
python eval/run_all.py --provider fake --database-url postgresql://tutor:tutor@localhost:5432/scratch
# real models (after the stack is up): calibrate, then the heldout run
python eval/calibrate.py cluster_distance eval/gold/calibration/synonyms.jsonl    # ... and the others
python eval/run_all.py --provider real --output eval/results/<run-name>
```

`run_all` writes one directory per run and refuses a directory that already holds files. Next to the component results it writes the
system evaluation (`eval/report.py`): `system_evaluation.json`, `system_evaluation.md`, `rag_question_results.csv`, `rag_summary.csv`,
`personalization_results.csv` and `charts/*.svg`. The report reuses `rag_eval.STATS`, `common.with_ci` and the simulate summary; it adds
per-category aggregates of every metric, the mastery gain per session, and the stricter finality gate `report.integrity()` (README section 9).
The component files keep the older `status` (real provider, calibrated thresholds, heldout); the system evaluation's `FINAL: YES / NO` is the one to quote.

Result files: `eval/results/{rag,simulate}_{timestamp}.json` (`schema_version`, `kind`, `split`, `status`, `provenance`, `results`) plus a
`.md` with the tables. Provenance: git commit and dirty flag, manifest hashes, model specs per role, prompt versions + sha256, every active
threshold (id, value, method, provisional flag) and the ones referenced, learner params version + sha256, seeds. `rag_eval` refuses to write a
heldout result with provisional thresholds unless `--allow-provisional` (the result is then marked PENDING), lists earlier heldout reports
and records when the commit differs from them.

## Real-course benchmark (`course_benchmark.py`, `review_dataset.py`, `ragas_adapter.py`)

A benchmark of one ingested course, scored with the `ragas` package. **No real-model benchmark result exists yet**; the code below was
exercised with stand-in models only. Commands are in `docs/track-d-release.md`; add `--profile final100` to `draft` and `freeze` for the
final set.

**Profiles.** The distribution is exact, stored in the manifest and enforced at draft, freeze and evaluation.

| Profile | direct | multi_source | diagram | numerical | off_material | Human answer review | Can be final |
|---|---|---|---|---|---|---|---|
| `smoke30` (default) | 10 | 4 | 4 | 4 | 8 | 20: 8 / 3 / 3 / 3 / 3 | never |
| `final100` | 30 | 20 | 15 | 15 | 20 | 30: 9 / 6 / 5 / 5 / 5 | yes, if every gate holds |

The profiles are never mixed: `freeze` writes `profile` and `distribution` into `<dataset>.manifest.json`, `run` reads the profile from
the manifest and refuses a different `--profile`. A manifest written before profiles existed is read as `smoke30` when its distribution
is exactly the smoke30 one; any other distribution is refused.

**Drafting** (`draft`). Questions are requested per category, five at a time. Each candidate is checked alone, so a bad candidate does not
discard the good ones of the same reply. A candidate is rejected when: its question equals an accepted or rejected question after
case-insensitive whitespace normalisation; a unit id is not in the evidence it was shown; the question, reference answer or unit ids are
malformed (also an off-material candidate that cites a unit, or a covered one that cites none); its `type` is not the requested category;
a numerical candidate has no digit or no useful evidence in its cited units; a multi-source candidate lacks useful evidence from two
source files; a diagram candidate cites no figure unit. The prompt states the `DraftCase` JSON Schema and the type of each field
(`reference_answer` is a string also for a number; `unit_ids` is an array of integers). A rejection reason never contains question,
answer or course text: a malformed candidate reports its field names and the path and Pydantic error type of each failure, e.g.
`malformed reference (fields: question, reference_answer, type, unit_ids; reference_answer: string_type)`. Only the missing slots of
the category are requested again, with a new seed, other evidence units, the accepted and rejected questions of that category and the
rejection reasons so far listed in the prompt. Each rejection is also logged (logger `course_benchmark`). A reply that cannot be parsed counts as one attempt. A category may use
`ceil(count / 5) + 3` calls. When that is used up the draft stops with `DraftExhausted`: category, missing count, attempts and the
count of each rejection reason. Nothing is written and the distribution is never reduced. Every category needs evidence (a figure unit
for diagram, two source files for multi-source) before the first model call. Drafted questions and reference answers stay
`human_reviewed: false`.

"Useful evidence" is a lexical test: a cited unit counts when it shares two words of four or more letters with the question and reference
answer. It only filters drafts; the reviewer decides.

**Dataset review** (`review_dataset.py --dataset FILE --reviewer NAME [--course-id N] [--case ID]`). The reviewer checks four things: the
reference answer is correct, the question is answerable from the course, the units are the evidence, the locations point at that
evidence. A correct reference answer needs no rewriting. Replies: `REVIEWED` (then an optional corrected reference, as before), `EDIT`,
`SKIP`, `QUIT`. `EDIT` asks for a corrected question, reference answer and unit ids (Enter keeps each); edits are saved and the case
stays unreviewed until `REVIEWED`. Unit ids can change only with `--course-id`: each id must be an indexed unit of the course and the
gold locations are derived from those units, never typed. An off-material case is given no units and no locations by `EDIT`, and
`REVIEWED` is refused while it has any; with `--course-id`, `REVIEWED` is also refused when the unit ids are unknown or the gold
locations are not those of the units. The original file is copied to `<dataset>.before-review-<time>` before the first change of a session.

**Freeze and manifest** (`freeze`). Needs every case reviewed, the exact distribution of the profile, distinct questions (normalised),
locations equal to those of the selected units, two source files for multi-source, a figure for diagram, and ready PDF, slide and video
sources. The manifest holds `course_id`, `profile`, `distribution`, `dataset_sha256`, the sources with their sha256, `human_reviewed`,
the git commit and `frozen_at`. `run` refuses a changed dataset, changed source hashes or another course.

**Evaluation** (`run`). Every case goes through the normal strict retrieval and grounding path. All cases get citation and refusal
metrics (overall and per category); covered cases get the four RAGAS metrics; off-material cases are scored for refusal only. Each RAGAS
metric reports the mean, a 95% percentile bootstrap interval over its valid samples (1000 resamples, seed 0, recorded in the
provenance), and valid/failed sample counts, overall and per category. A failed or missing score is a failed sample: it is counted and
left out of the mean and the interval. It is never a zero.

**Human answer review** (`review`). `run` writes `<result>.review.jsonl` with the sample of the profile: the first n answers of each
category in dataset order (table above). `review` accepts exactly those pairs, each with `supported`, `usefulness_1_to_5` and `reviewer`,
and writes a new `course_benchmark_reviewed_*` result; the original result is kept.

**Finality.** One function, `course_benchmark.finality()`, decides for the run result and for the reviewed result, and both store its
checks under `status` (`label` is `FINAL: YES` / `FINAL: NO`, as in the system evaluation):

| Check | Holds when |
|---|---|
| `final_profile` | the profile is `final100` (`smoke30` is a pipeline check) |
| `frozen_reviewed_dataset` | the manifest is human-reviewed and every frozen case was evaluated in the exact distribution |
| `real_models` | real provider with generator, verifier, embedder and reranker recorded (`report.model_checks`) |
| `metrics_complete` | all four RAGAS metrics have a valid score for every covered case and no failed sample |
| `calibrated_thresholds` | thresholds are recorded and none is provisional |
| `independent_judge` | a judge is configured and neither it nor the metric evaluator shares a family with `gen` or `verify` |
| `human_answer_review` | the review summary covers the sample size of the profile |

Results keep the profile, the distribution, the source hashes and dataset hash (manifest), the git commit and dirty flag, every
threshold with method and calibration hash, the evaluator's family overlap and the valid/failed counts. A dirty tree is a warning, not a
gate. `eval/pilot_ragas.py` (non-final by construction) and the dataset evaluation of `run_all.py` are unchanged; the latter keeps its
own gate, `report.integrity()`.

Limits: the review sample is the first n per category, not a random draw. The bootstrap interval describes the valid samples only. A
smoke30 result that an earlier version could mark `FINAL` after review is now always `FINAL: NO`.

## Live course evaluation (`backend/app/evaluation.py`, `eval/live_report.py`)

A second entry to the report pipeline, for a course a user uploaded (SPEC §12.4, README section 9). The dataset evaluation above and its command line are unchanged.
**No real-model live report exists yet**; everything below was exercised with stand-in models only.

Workflow: upload → ask the tutor normally → select completed answers in a session (or ask inside it) → optionally annotate → generate a report. The tutor is rerun only on an
explicit request. The first report freezes the session: each answer is stored as a snapshot (question, shown claims, citations, retrieved passages, refusal state, model runs,
latency) and every report reads only the snapshots.

| | Diagnostic | Formal |
|---|---|---|
| Reads annotations | no | yes; refused until every question has a label, a category and, if answerable, a reference answer and a source location |
| Judge metrics | faithfulness, answer relevancy, context precision, judge support rate | the same |
| Other | citation validity, refusal rate and outcome counts, latency mean / median / p95 | the same |
| Gold metrics | not computed (`null` with the reason) | context recall, citation precision/recall (micro, macro), location accuracy (source, page/time, region), refusal precision/recall/F1 |
| Finality | always `FINAL: NO`, labelled judge-based and non-final | `FINAL: YES` only if every check of `live_report.integrity()` holds |

Definitions that differ from the dataset evaluation:

- **Context precision (diagnostic)** is computed for answered questions from the judge's relevance verdict on each retrieved passage, in rank order. No gold location is involved.
  In formal mode it is the dataset definition (questions with a gold location).
- **Citation validity** is the share of citations that point at a located unit (page or time) of a current, non-retired source of the same course. It says the citation can be
  opened, not that it is correct. Correctness is the formal citation precision.
- **Latency** is the wall time of the chat turn (`answers.latency_ms`), recorded for chat answers since migration 0016. Older answers have none and are left out of the latency rows; the report states how many answers are covered.
- **First citation** (location accuracy) is the lowest unit id cited by the first shown course claim, because chat does not store citation order.
- Only course claims are judged. General-knowledge blocks of an enriched tutor answer are not scored by any metric here.

Annotations are entered by a reviewer in the app and stored as given: expected outcome, category, reference answer, locations (PDF page with an optional region in PDF points,
slide, video second), `human_reviewed`, `reviewed_by`. A location must be a source of the session's course. No code fills an annotation; the tutor's citations are shown to the
reviewer only as links into the viewer.

Finality checks (`live_report.integrity()`): `formal_mode`; `real_models`, `independent_judge`, `calibrated_thresholds`, `clean_commit` (the same code as the dataset gate);
`frozen_answers_unchanged`; `complete_annotations`; `human_reviewed_labels`; `judge_metrics_complete` (a judge is configured and no judge call failed);
`answer_models_match` (the answers came from the configured generator); `personalization_final` when a simulation is attached. A judge call that fails for one answer leaves that
answer's judge metrics empty, is listed under Failures and makes the report non-final.

Personalization: with the option on, the newest saved `simulate_*.json` under `eval/results` is attached with its own commit, provider and status, and
`personalization_results.csv` plus the two personalization charts are written. It simulates students on the bundled gold course, not on the evaluated course. Nothing is run. Without the
option, or without a saved result, the report says "not included" and contains no personalization value.

Files, in a new directory per report (`DATA_DIR/<course>/evaluation/session_<id>/run_<UTC timestamp>_<mode>/`, never overwritten): `system_evaluation.json`, `system_evaluation.md`,
`rag_question_results.csv`, `rag_summary.csv`, `charts/{rag_metrics,retrieval_ablation,refusal}.svg`, `system_evaluation.zip`. Provenance: course id, session id, selected answer ids, git
commit, dataset hash (frozen answers, plus the annotations in formal mode), models, the models that generated the answers, prompts, thresholds, judge. `retrieval_ablation.svg` has one
group, `live`: the retrieval mode chat really used; a live session has no ablation.

`python eval/live_report.py --self-check` writes one diagnostic and one formal sample report from invented answers with a stub judge and asserts the rules above.
