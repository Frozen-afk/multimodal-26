# Evaluation

`uv run python -m scripts.simulate` runs the shared BKT update and question-ranking rule across random, fixed and adaptive synthetic policies. All arms use the same no-repeat policy. The output is a simulator result, not evidence of improved real-world learning. Report losing arms too.

For RAGAS, install the evaluation extra and prepare a human-checked JSONL test set with:

```json
{"split":"test","course_id":"actual-course-id","question":"What is force?","reference":"Force is mass times acceleration.","off_material":false,"gold_unit_ids":["actual-unit-id"]}
```

Use separate dev and test questions. Include text, slides, video, diagram-dependent and off-material cases; use empty `gold_unit_ids` for off-material questions. Get real IDs from the source-unit API after ingestion. Do not label generated, unreviewed examples as gold.

```sh
uv sync --extra eval
uv run python -m scripts.evaluate eval/testset.jsonl --judge-model YOUR_LOCAL_JUDGE_TAG
```

The evaluator uses a separately configured local judge, fails on inference errors and writes per-example framework metrics, citation-ID accuracy, refusal precision/recall, latency and code provenance. No live RAG evaluation has been run yet. Matching unit IDs is stricter than overlapping source spans; span-based scoring and bootstrap intervals for RAG metrics remain release work. Local verifier approval is not a substitute for this evaluation or human question audits.
