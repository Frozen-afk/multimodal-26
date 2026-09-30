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
    assert set(manifest["sha256"]) == {"corpus/intro_ml.pdf", "heldout/rag.jsonl"}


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
