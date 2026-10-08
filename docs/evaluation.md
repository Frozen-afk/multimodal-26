# Evaluation (Slice 5)

Design source: `SPEC.md` §2.3, §12. Code: `eval/` (`calibrate.py`, `rag_eval.py`, `simulate.py`, `run_all.py`, `common.py`, `gold/`).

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
python eval/run_all.py --provider real
```

Result files: `eval/results/{rag,simulate}_{timestamp}.json` (`schema_version`, `kind`, `split`, `status`, `provenance`, `results`) plus a
`.md` with the tables. Provenance: git commit and dirty flag, manifest hashes, model specs per role, prompt versions + sha256, every active
threshold (id, value, method, provisional flag) and the ones referenced, learner params version + sha256, seeds. `rag_eval` refuses to write a
heldout result with provisional thresholds unless `--allow-provisional` (the result is then marked PENDING), lists earlier heldout reports
and records when the commit differs from them.
