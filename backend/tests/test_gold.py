import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "gold"))
import build as gold


def test_committed_gold_sets_are_valid_and_frozen():
    assert gold.verify() == []
    dev, held = (gold.read_jsonl(gold.HERE / s / "rag.jsonl") for s in ("dev", "heldout"))
    assert len(dev) >= 40 and len(held) >= 60
    manifest = json.loads((gold.HERE / "MANIFEST.json").read_text())
    # the corpus plus every file of the dev, calibration and heldout splits
    assert set(manifest["sha256"]) == {"corpus/intro_ml.pdf", *(p.relative_to(gold.HERE).as_posix()
                                       for split in gold.SPLITS for p in (gold.HERE / split).glob("*.jsonl"))}
    assert {"dev/rag.jsonl", "calibration/rag.jsonl", "heldout/claims.jsonl"} <= set(manifest["sha256"])
    cal = gold.read_jsonl(gold.HERE / "calibration" / "rag.jsonl")
    assert len(cal) >= 50 and all(r["id"].startswith("c") for r in cal)


def test_gold_locations_contain_the_reference_text():
    import re

    import pymupdf
    norm = lambda t: re.sub(r"\s+", " ", t).strip()  # noqa: E731
    held = gold.read_jsonl(gold.HERE / "heldout" / "rag.jsonl")
    direct = next(r for r in held if r["type"] == "direct")
    g = direct["gold"][0]
    with pymupdf.open(gold.PDF) as doc:
        text = norm(doc[g["page"] - 1].get_text("text", clip=pymupdf.Rect(*g["bbox"])))
    assert text == norm(direct["reference_answer"])


@pytest.fixture
def copy(tmp_path, monkeypatch):
    dst = tmp_path / "gold"
    shutil.copytree(gold.HERE, dst)
    monkeypatch.setattr(gold, "HERE", dst)
    monkeypatch.setattr(gold, "PDF", dst / "corpus" / "intro_ml.pdf")
    return dst


def test_modified_frozen_file_is_detected(copy):
    (copy / "heldout" / "rag.jsonl").write_text((copy / "heldout" / "rag.jsonl").read_text() + "\n")
    with pytest.raises(SystemExit, match="frozen file modified"):
        gold.check_manifest()
    assert any("frozen file modified" in p for p in gold.verify())


def test_rebuild_and_refreeze_refused_once_frozen(copy, capsys):
    assert gold.main(["build.py", "build"]) == 1
    assert gold.main(["build.py", "freeze"]) == 1


def test_every_split_file_is_hash_checked(copy):
    for rel in ("dev/rag.jsonl", "calibration/dedup.jsonl", "heldout/claims.jsonl"):
        path = copy / rel
        original = path.read_text()
        path.write_text(original + "\n")
        with pytest.raises(SystemExit, match="frozen file modified"):
            gold.check_manifest()
        path.write_text(original)
    (copy / "calibration" / "extra.jsonl").write_text("{}\n")           # a split file the manifest does not list
    with pytest.raises(SystemExit, match="not in MANIFEST"):
        gold.check_manifest()


def test_slice5_files_cannot_be_rewritten_or_refrozen(copy):
    assert gold.main(["build.py", "build5"]) == 1
    assert gold.main(["build.py", "freeze5"]) == 0 and gold.verify() == []        # idempotent when nothing changed
    (copy / "heldout" / "synonyms.jsonl").write_text("{}\n")
    assert gold.main(["build.py", "freeze5"]) == 1                                # changed frozen file: refused


def test_label_sets_and_splits_are_disjoint():
    rows = gold.build_slice5()
    cal_q = {r["question"] for r in rows["calibration/rag.jsonl"]}
    others = {r["question"] for s in ("dev", "heldout") for r in gold.read_jsonl(gold.HERE / s / "rag.jsonl")}
    assert not cal_q & others
    claims = {r["label"] for r in rows["heldout/claims.jsonl"]}
    assert claims == {"supported", "partial", "unsupported", "contradicted"}
    held_terms = {t[0] for t in gold.TOPICS[10:]}
    assert all(r["a"]["name"] in held_terms and r["b"]["name"] in held_terms for r in rows["heldout/prereqs.jsonl"])
