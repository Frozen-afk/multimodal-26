# Gold set

Three splits: `dev/`, `calibration/`, `heldout/`. `heldout/` is frozen in `MANIFEST.json` and used only for
reported numbers. File formats, sizes and rules: SPEC.md §12.1.

## Slice 1 content

`build.py` generates one synthetic course, `corpus/intro_ml.pdf` (21 pages: a contents page plus 20 topics, each with
a definition, a detail paragraph, a worked example and a drawn figure), and two question sets whose gold locations
(`source`, `page`, `bbox`) are exact by construction:

| Split | Questions | Topics used | Types |
|---|---|---|---|
| `dev/rag.jsonl` | 48 | 0-9 | direct 10, multi_source 7, diagram 6, prerequisite 6, numerical 6, ambiguous 3, off_material 10 |
| `heldout/rag.jsonl` | 72 | 10-19 | direct 10, multi_source 10, diagram 10, prerequisite 10, numerical 10, ambiguous 8, off_material 14 |

```bash
python eval/gold/build.py build    # refuses once MANIFEST.json exists
python eval/gold/build.py freeze   # sha256 of corpus + heldout into MANIFEST.json
python eval/gold/build.py verify   # sizes, strata, gold bbox contains text, manifest hashes
```

Limits, stated plainly: the questions are templated from the same fact table as the PDF (no human wording variety),
the reference answers are the source sentences, and `diagram` questions can only be answered from caption/label text
until figures are described in slice 4. `calibration/` and the `synonyms`, `prereqs`, `crosslinks`, `claims` files
belong to later slices and do not exist yet (`eval/calibrate.py` documents the slice 2 formats for `synonyms.jsonl` and `prereqs.jsonl`). Tools that read `heldout/` must call `build.check_manifest()` first.

## Slice 5 content

`python eval/gold/build.py build5` writes `calibration/{rag,synonyms,prereqs,crosslinks,dedup}.jsonl` and
`heldout/{synonyms,prereqs,claims}.jsonl`; `freeze5` lists every split file in `MANIFEST.json` (version 2). See `docs/evaluation.md`
for formats, labels (`claims.jsonl` labels are constructed, not human) and rules.
