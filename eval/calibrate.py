"""Calibrate thresholds per scoring model on the calibration split only; store
score distributions and the chosen value in `thresholds`. SPEC §2.3.

    python eval/calibrate.py cluster_distance eval/gold/calibration/synonyms.jsonl
    python eval/calibrate.py tag_min_cosine   eval/gold/calibration/synonyms.jsonl
    python eval/calibrate.py edge_confidence  eval/gold/calibration/prereqs.jsonl
    python eval/calibrate.py crosslink_cosine eval/gold/calibration/crosslinks.jsonl

Covers cluster_distance, tag_min_cosine and crosslink_cosine (embedder) and edge_confidence (verifier). The others
(sufficiency, dedup_stem_cosine) arrive with slice 5.

File formats (one JSON object per line):
  synonyms.jsonl  {"kind": "pair",  "a": "name: definition", "b": "name: definition", "same": true}
                  {"kind": "match", "candidate": "name: definition", "canonical": "name: definition", "match": true}
  crosslinks.jsonl {"keyframe": "AI description of a video frame", "page": "text or AI description of a slide/page unit",
                   "linked": true | false}   (labelled pairs: same idea shown in both, or not)
  prereqs.jsonl   {"a": {"name", "definition"}, "b": {...}, "evidence": ["passage text", ...],
                   "label": "a_prereq_of_b" | "b_prereq_of_a" | "none"}

Refuses any file under heldout/ and any frozen file whose hash differs from MANIFEST.json. The chosen
threshold is stored for the model that produced the scores and activates (the previous row is deactivated).
A threshold is only used with the model it was calibrated on.
"""

import argparse
import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MANIFEST = HERE / "gold" / "MANIFEST.json"
QUANTILES = (5, 25, 50, 75, 95)
MIN_TAG_PRECISION = 0.9


class CalibrationError(RuntimeError):
    pass


def check_file(path: Path) -> str:
    """Refuse heldout and modified frozen files; returns the file's sha256."""
    path = Path(path).resolve()
    if "heldout" in path.parts:
        raise CalibrationError(f"{path}: heldout data is for final numbers only, never for calibration")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if MANIFEST.exists():
        frozen = json.loads(MANIFEST.read_text()).get("sha256", {})
        rel = path.relative_to((HERE / "gold").resolve()).as_posix() if path.is_relative_to((HERE / "gold").resolve()) else None
        if rel in frozen and frozen[rel] != digest:
            raise CalibrationError(f"{path} is frozen in MANIFEST.json but its hash changed")
    return digest


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def distribution(classes: dict[str, list[float]]) -> dict:
    return {name: {"n": len(v), **{f"q{q}": float(np.percentile(v, q)) for q in QUANTILES}} if v else {"n": 0}
            for name, v in classes.items()}


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def _cuts(scores: list[float]) -> list[float]:
    """Candidate thresholds: midpoints between distinct observed scores, plus one beyond each end."""
    u = sorted(set(scores))
    return [u[0] - 1e-6, *[(a + b) / 2 for a, b in pairwise(u)], u[-1] + 1e-6]


def best_distance_threshold(items: list[tuple[float, bool]]) -> tuple[float, dict]:
    """items = (cosine distance, same?). Predict 'same' when distance < t. Maximises pair F1."""
    best = None
    for t in _cuts([d for d, _ in items]):
        tp = sum(1 for d, s in items if d < t and s)
        fp = sum(1 for d, s in items if d < t and not s)
        fn = sum(1 for d, s in items if d >= t and s)
        p, r, f1 = _prf(tp, fp, fn)
        if best is None or f1 > best[1]["f1"] + 1e-12:
            best = (t, {"f1": f1, "precision": p, "recall": r})
    return best


def best_score_threshold(items: list[tuple[float, bool]], min_precision: float | None) -> tuple[float, dict]:
    """items = (score, positive?). Predict positive when score >= t.
    With `min_precision`: the highest recall among thresholds reaching that precision (ties: higher t);
    if none reaches it, the most precise threshold is returned and metrics say so. Otherwise max F1."""
    rows = []
    for t in _cuts([s for s, _ in items]):
        tp = sum(1 for s, y in items if s >= t and y)
        fp = sum(1 for s, y in items if s >= t and not y)
        fn = sum(1 for s, y in items if s < t and y)
        p, r, f1 = _prf(tp, fp, fn)
        rows.append((t, {"f1": f1, "precision": p, "recall": r}))
    if min_precision is None:
        return max(rows, key=lambda x: (x[1]["f1"], -x[0]))
    ok = [x for x in rows if x[1]["precision"] >= min_precision and x[1]["recall"] > 0]
    if ok:
        return max(ok, key=lambda x: (x[1]["recall"], x[0]))
    t, m = max(rows, key=lambda x: (x[1]["precision"], x[0]))
    return t, {**m, "precision_target_met": False}


def cos(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))


def calibrate_cluster_distance(rows: list[dict], embed) -> dict:
    pairs = [r for r in rows if r.get("kind") == "pair"]
    if not pairs:
        raise CalibrationError("no 'pair' rows in the calibration file")
    va = embed([r["a"] for r in pairs])
    vb = embed([r["b"] for r in pairs])
    items = [(1.0 - cos(x, y), bool(r["same"])) for x, y, r in zip(va, vb, pairs, strict=True)]
    if not any(s for _, s in items) or all(s for _, s in items):
        raise CalibrationError("pairs need both synonym and non-synonym examples")
    value, metrics = best_distance_threshold(items)
    return {"value": value, "objective": "max_pair_f1", "n": len(items), "metrics": metrics,
            "distribution": distribution({"same": [d for d, s in items if s], "different": [d for d, s in items if not s]})}


def calibrate_tag_min_cosine(rows: list[dict], embed) -> dict:
    ms = [r for r in rows if r.get("kind") == "match"]
    if not ms:
        raise CalibrationError("no 'match' rows in the calibration file")
    vc = embed([r["candidate"] for r in ms])
    vk = embed([r["canonical"] for r in ms])
    items = [(cos(x, y), bool(r["match"])) for x, y, r in zip(vc, vk, ms, strict=True)]
    if not any(s for _, s in items) or all(s for _, s in items):
        raise CalibrationError("matches need both correct and incorrect examples")
    value, metrics = best_score_threshold(items, MIN_TAG_PRECISION)
    return {"value": value, "objective": f"max_recall_at_precision_{MIN_TAG_PRECISION}", "n": len(items), "metrics": metrics,
            "distribution": distribution({"match": [s for s, y in items if y], "no_match": [s for s, y in items if not y]})}


def calibrate_crosslink_cosine(rows: list[dict], embed) -> dict:
    """Keyframe description vs slide/page unit: link when cosine >= t. Maximises F1 of the 'linked' label."""
    if not rows:
        raise CalibrationError("empty calibration file")
    vk = embed([r["keyframe"] for r in rows])
    vp = embed([r["page"] for r in rows])
    items = [(cos(x, y), bool(r["linked"])) for x, y, r in zip(vk, vp, rows, strict=True)]
    if not any(y for _, y in items) or all(y for _, y in items):
        raise CalibrationError("crosslink pairs need both linked and unlinked examples")
    value, metrics = best_score_threshold(items, None)
    return {"value": value, "objective": "max_f1", "n": len(items), "metrics": metrics,
            "distribution": distribution({"linked": [s for s, y in items if y], "unlinked": [s for s, y in items if not y]})}


def verdicts_for(rows: list[dict], verify) -> list[tuple[str, float]]:
    """verify(candidates_text) -> list of (relation, confidence) in index order."""
    out = []
    for i, r in enumerate(rows):
        ev = "\n".join(f"[U{j}] {t}" for j, t in enumerate(r["evidence"], 1))
        text = (f"Candidate idx 0:\nA: {r['a']['name']}: {r['a']['definition']}\n"
                f"B: {r['b']['name']}: {r['b']['definition']}\nEvidence passages:\n{ev}")
        out.append(verify(text))
    return out


def calibrate_edge_confidence(rows: list[dict], verify) -> dict:
    if not rows:
        raise CalibrationError("empty calibration file")
    preds = verdicts_for(rows, verify)
    # an edge counts as found only with the gold direction; any other accepted relation is a false positive
    items = [(conf if rel != "none" else 0.0, rel == r["label"] and r["label"] != "none")
             for (rel, conf), r in zip(preds, rows, strict=True)]
    if not any(y for _, y in items):
        raise CalibrationError("no true prerequisite pairs were recovered by the verifier; nothing to calibrate")
    value, metrics = best_score_threshold(items, None)
    pos = [c for (c, y) in items if y]
    neg = [c for (c, y) in items if not y]
    return {"value": value, "objective": "max_edge_f1", "n": len(items), "metrics": metrics,
            "distribution": distribution({"correct": pos, "other": neg})}


def store(conn, name: str, model_id: int, result: dict, sha: str) -> int:
    """Deactivate the active row for (name, model) and insert the calibrated one."""
    from psycopg.types.json import Jsonb
    conn.execute("UPDATE thresholds SET active = false WHERE name = %s AND model_id = %s AND active", (name, model_id))
    return conn.execute(
        """INSERT INTO thresholds (name, model_id, value, method, objective, calibration_sha, n_samples, distribution, metrics)
           VALUES (%s, %s, %s, 'calibrated', %s, %s, %s, %s, %s) RETURNING id""",
        (name, model_id, result["value"], result["objective"], sha, result["n"], Jsonb(result["distribution"]),
         Jsonb(result["metrics"]))).fetchone()["id"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("threshold", choices=["cluster_distance", "tag_min_cosine", "edge_confidence", "crosslink_cosine"])
    ap.add_argument("file", type=Path)
    args = ap.parse_args(argv)
    try:
        sha = check_file(args.file)
    except CalibrationError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    rows = read_jsonl(args.file)

    from app import db
    from app.config import Settings
    from app.llm import Models
    from app.models import EdgeVerdicts
    settings = Settings()
    db.migrate(settings.database_url)
    pool = db.open_pool(settings.database_url)
    models = Models(settings, pool)
    try:
        if args.threshold == "edge_confidence":
            def verify(text):
                v = models.complete("verify", "verify_prereqs", {"candidates": text}, EdgeVerdicts, fresh=True).output.verdicts
                return (v[0].relation, v[0].confidence) if v else ("none", 0.0)
            result, role = calibrate_edge_confidence(rows, verify), "verify"
        else:
            fn = {"cluster_distance": calibrate_cluster_distance, "tag_min_cosine": calibrate_tag_min_cosine,
                  "crosslink_cosine": calibrate_crosslink_cosine}[args.threshold]
            result, role = fn(rows, models.embed), "embed"
        with pool.connection() as conn:
            tid = store(conn, args.threshold, models.model_id(role), result, sha)
    finally:
        db.close_pool()
    print(json.dumps({"threshold": args.threshold, "id": tid, "value": result["value"], "n": result["n"],
                      "metrics": result["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
