# Evaluation Test Set Format

`python -m scripts.simulate` compares random, fixed and adaptive selection under stated synthetic learning assumptions and writes `eval/reports/simulation.json`. Its results are not evidence of real student learning; report losing arms as well.

Each line in `testset.jsonl` is a JSON object with these fields:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `split` | string | yes | Must be `"test"` |
| `course_id` | string | yes | ID of the ingested course |
| `question` | string | yes | The evaluation question |
| `reference` | string | yes | Gold-standard reference answer (empty for off-material) |
| `off_material` | bool | yes | `true` if the question should be refused |
| `gold_unit_ids` | list[str] | yes | IDs of units that contain the answer |

`scripts.build_testset` writes **draft `dev` rows**. Review and correct every row, then hold out a test split and explicitly set `split` to `"test"` for those rows. The evaluator rejects draft placeholders.

## Guidelines

### On-material questions
- Write questions that can be answered from the course material
- Include questions about:
  - **Text content** — factual recall from PDF/slide text
  - **Diagrams/figures** — questions requiring visual understanding
  - **Calculations** — numeric questions that test computation
  - **Multi-concept** — questions spanning multiple topics
- Verify `gold_unit_ids` by checking the unit text at `/api/units/<id>`

### Off-material questions
- Include questions the system should refuse:
  - Completely unrelated topics
  - Domain-adjacent but unsupported topics
  - Questions with subtle framing that appears relevant but isn't covered
- Good off-material questions test the *boundary* of the material

### Suggested set size
- At least 30 on-material questions to inspect RAGAS metrics
- At least 10 off-material questions to inspect refusal precision and recall
- Aim for 50–100 total, with separate development and held-out test splits

## Running evaluation

```bash
python -m scripts.evaluate eval/testset.jsonl \
    --judge-model gemma3:12b \
    --output eval/reports/rag.json
```

The judge model **must** be from a different family than the generator.
