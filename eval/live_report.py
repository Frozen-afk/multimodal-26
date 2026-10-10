"""Live course evaluation report: the answers a user selected from normal tutor chat (frozen snapshots from
backend/app/evaluation.py), scored and written through the existing report pipeline (`report.py`, `rag_eval.py`).

Two modes:
  diagnostic  no gold labels are read. Judge-based faithfulness, answer relevancy, context precision and claim support,
              citation validity, refusal outcomes and latency. Always FINAL: NO; gold metrics are "not computed".
  formal      every question carries a reference answer, an answerable/off-material label, a category and (answerable)
              source locations. Adds context recall, citation precision/recall, location accuracy and refusal
              precision/recall/F1. FINAL: YES only when `integrity()` passes every check.

Nothing here reruns the tutor or invents a label: a metric without its inputs is `None` ("n/a") with the reason.
Files (never overwritten; the run directory must be new): system_evaluation.json, system_evaluation.md,
rag_question_results.csv, rag_summary.csv, charts/*.svg, system_evaluation.zip, and personalization_results.csv with
two more charts only when a saved simulation result is attached.

    python eval/live_report.py --self-check     # invented answers, stub judge, no database, no model
"""

import argparse
import csv
import json
import re
import tempfile
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import common
import numpy as np
import rag_eval
import report

MODES = ("diagnostic", "formal")
LIVE = "live"                                    # the one "retrieval mode" of the payload: whatever chat really ran
LABELS = ("answerable", "off_material")
CATEGORIES = rag_eval.TYPES
JUDGE_KEYS = ("faithfulness", "answer_relevancy", "context_precision", "judge_support_rate")
GOLD_KEYS = ("context_recall", *report.REFUSAL, *report.CITATION, *report.LOCATION)


def _latency(rs: list[dict]) -> list[float]:
    return [r["latency_ms"] for r in rs if r.get("latency_ms") is not None]


EXTRA = {
    "judge_support_rate": rag_eval.STATS["judge_support_rate"],
    "citation_validity": lambda rs: rag_eval._ratio(sum(r["n_valid_citations"] for r in rs), sum(r["score"]["n_cit"] for r in rs)),
    "refusal_rate": lambda rs: float(np.mean([r["refused"] for r in rs])) if rs else None,
    "latency_ms_mean": lambda rs: float(np.mean(_latency(rs))) if _latency(rs) else None,
    "latency_ms_median": lambda rs: float(np.median(_latency(rs))) if _latency(rs) else None,
    "latency_ms_p95": lambda rs: float(np.percentile(_latency(rs), 95)) if _latency(rs) else None,
}


# --- annotations ----------------------------------------------------------------------------------------------------------

def missing_annotations(item: dict) -> list[str]:
    """What formal mode still needs for this question. An off-material question has no reference answer or location."""
    missing = []
    if item.get("expected") not in LABELS:
        missing.append("answerable/off-material label")
    if item.get("category") not in CATEGORIES:
        missing.append("category")
    if item.get("expected") == "answerable":
        if not (item.get("reference_answer") or "").strip():
            missing.append("reference answer")
        if not item.get("gold"):
            missing.append("source location")
    return missing


def gold_of(item: dict) -> list[dict]:
    """Annotated locations in the form rag_eval.loc_match reads: {source, page[, bbox]} or {source, t}. A slide is a page.
    ponytail: matched by filename like the gold dataset; two sources with one filename in a course are not told apart."""
    out = []
    for g in item.get("gold") or []:
        loc = {"source": g["source"]}
        if g.get("t") is not None:
            loc["t"] = float(g["t"])
        else:
            loc["page"] = int(g["page"])
            if g.get("bbox"):
                loc["bbox"] = [float(x) for x in g["bbox"]]
        out.append(loc)
    return out


# --- scoring --------------------------------------------------------------------------------------------------------------

def score_item(models, settings, item: dict, mode: str, judge: bool) -> dict:
    """One record shaped like rag_eval.run_question's, from the frozen snapshot. Diagnostic mode never reads a label."""
    snap = item["snapshot"]
    formal = mode == "formal"
    gold = gold_of(item) if formal else []
    cits = snap["citations"]
    shown = [c for c in snap["claims"] if c["disposition"] == "source"]
    ret = snap["retrieval"]
    rec = {"id": f"answer_{snap['answer_id']}", "answer_id": snap["answer_id"], "retrieval_id": ret["id"],
           "type": ("off_material" if item["expected"] == "off_material" else item["category"]) if formal else "unlabelled",
           "question": snap["question"], "refused": snap["refused"], "refusal_reason": snap["refusal_reason"],
           "sufficient": ret["sufficient"], "top_rerank_score": ret["top_rerank_score"], "threshold_id": ret["threshold_id"],
           "retrieval_mode": ret["mode"], "verification_level": snap["verification_level"],
           "citations": [{k: c.get(k) for k in ("unit_id", "filename", "page", "bbox", "t_start", "t_end", "modality")} for c in cits],
           "n_valid_citations": sum(bool(c["valid"]) for c in cits), "latency_ms": snap["latency_ms"],
           "n_claims": len(shown), "score": rag_eval.score_answer(cits, gold),
           "judge_supported": 0, "shipped_labelled": 0, "shipped_supported": 0,
           **{k: None for k in report.RAGAS}, "judged": False, "judge_error": None}
    if not judge:
        return rec
    texts = {u["unit_id"]: u["text"] for u in ret["units"]}
    ans = SimpleNamespace(refused=snap["refused"],
                          claims=[SimpleNamespace(kind="source", text=c["text"], citation_ids=c["citation_ids"]) for c in shown])
    q = {"question": snap["question"], "gold": gold, "reference_answer": (item.get("reference_answer") or "") if formal else ""}
    try:
        rec.update(rag_eval.ragas(models, settings, q, ans, SimpleNamespace(texts=texts, units=[SimpleNamespace(unit_id=u) for u in texts]),
                                  precision_without_gold=not formal and not snap["refused"]))
        if shown:
            own = {**texts, **{c["unit_id"]: c["text"] for c in cits}}
            verdicts = rag_eval.label_claims(models, settings, [(c["text"], [u for u in c["citation_ids"] if u in own]) for c in shown],
                                             own, "judge")
            rec["judge_supported"] = sum(v == "supported" for v in verdicts)
        rec["judged"] = True
    except Exception as e:  # noqa: BLE001 - one failed judge call must not lose the report; the failure is reported
        rec.update({k: None for k in report.RAGAS})
        rec["judge_error"] = f"{type(e).__name__}: {e}"[:300]
    return rec


def not_computed(reason: str) -> dict:
    return {"value": None, "ci95": None, "n": 0, "not_computed": reason}


def aggregate(records: list[dict], mode: str, judge: bool, n_boot: int, seed: int) -> dict:
    out = {}
    for k, fn in {**{k: rag_eval.STATS[k] for k in report.METRICS}, **EXTRA}.items():
        if k in GOLD_KEYS and mode != "formal":
            out[k] = not_computed("needs gold annotations: formal mode only")
        elif (k in JUDGE_KEYS or k == "context_recall") and not judge:
            out[k] = not_computed("no judge model configured (JUDGE__*)")
        else:
            out[k] = common.with_ci(records, fn, n_boot, seed)
    out["answered"], out["n_questions"] = sum(not r["refused"] for r in records), len(records)
    return out


def evaluate(models, settings, items: list[dict], mode: str, *, judge: bool = True, n_boot: int = 1000, seed: int = 0,
             progress=None) -> dict:
    """Score every frozen item. `progress(done, total)` is called after each one. Returns the `results` of the payload."""
    if mode not in MODES:
        raise report.ReportRefused(f"unknown mode {mode!r}")
    if not items:
        raise report.ReportRefused("the session has no selected answers")
    if mode == "formal":
        bad = {i["snapshot"]["answer_id"]: m for i in items if (m := missing_annotations(i))}
        if bad:
            raise report.ReportRefused("formal mode needs complete annotations; missing: "
                                       + "; ".join(f"answer {a}: {', '.join(m)}" for a, m in bad.items()))
    records = []
    for n, item in enumerate(items, 1):
        records.append(score_item(models, settings, item, mode, judge))
        if progress:
            progress(n, len(items))
    return {"modes": {LIVE: {"metrics": aggregate(records, mode, judge, n_boot, seed), "records": records}},
            "n_questions": len(records), "threshold_ids": sorted({r["threshold_id"] for r in records if r["threshold_id"]}),
            "refusal_outcomes": dict(Counter(r["refusal_reason"] or "answered" for r in records)),
            "failures": [{"answer_id": r["answer_id"], "error": r["judge_error"]} for r in records if r["judge_error"]]}


def annotations_of(items: list[dict]) -> list[dict]:
    return [{k: i.get(k) for k in ("expected", "category", "reference_answer", "gold", "human_reviewed", "reviewed_by")}
            | {"answer_id": i["snapshot"]["answer_id"]} for i in items]


def payload(results: dict, prov: dict, items: list[dict], *, mode: str, course_id: int, session_id: int, frozen_sha256: str,
            judge: bool) -> dict:
    """The rag-shaped payload report.py's exporters read, plus the `live` block (session, answers, annotations)."""
    return {"split": "live", "reportable": False, "status": common.status(prov, heldout=False), "provenance": prov,
            "results": results, "changed_after_heldout": [],
            "live": {"mode": mode, "course_id": course_id, "session_id": session_id, "judge_used": judge,
                     "answer_ids": [i["snapshot"]["answer_id"] for i in items], "frozen_sha256": frozen_sha256,
                     "frozen_sha256_now": report.digest([i["snapshot"] for i in items]),
                     "annotations": annotations_of(items) if mode == "formal" else [],     # diagnostic reads no label
                     "answer_models": sorted({f"{r['model']}@{r['version']}" for i in items for r in i["snapshot"]["model_runs"]
                                              if r["role"] == "gen"}),
                     "snapshots": [i["snapshot"] for i in items]}}


# --- finality ---------------------------------------------------------------------------------------------------------------

def integrity(rag: dict, sim: dict | None) -> dict:
    """FINAL: YES only for a formal report whose every check holds (the model, judge, threshold and commit checks are
    report.model_checks, the ones the dataset evaluation uses). A diagnostic report fails `formal_mode` by definition."""
    rp, live, res = rag["provenance"], rag["live"], rag["results"]
    ann = live["annotations"]
    provisional = sorted(set(rp["provisional_thresholds_in_use"]) | set(sim["provenance"]["provisional_thresholds_in_use"] if sim else []))
    shared = report.model_checks(rp, provisional)
    incomplete = {a["answer_id"]: m for a in ann if (m := missing_annotations(a))}
    reviewed = sum(bool(a.get("human_reviewed")) and bool(a.get("reviewed_by")) for a in ann)
    current = f"{rp['models'].get('gen', {}).get('name')}@{rp['models'].get('gen', {}).get('version')}"
    records = res["modes"][LIVE]["records"]
    checks = [
        ("formal_mode", live["mode"] == "formal",
         f"mode {live['mode']!r}" + ("" if live["mode"] == "formal" else ": judge-based diagnostic without gold labels, never final")),
        shared["real_models"], shared["independent_judge"], shared["calibrated_thresholds"],
        ("frozen_answers_unchanged", bool(live["frozen_sha256"]) and live["frozen_sha256"] == live["frozen_sha256_now"],
         f"{len(live['answer_ids'])} answers frozen as {str(live['frozen_sha256'])[:12]}"),
        ("complete_annotations", bool(ann) and not incomplete,
         "no annotations read" if not ann else f"{len(ann) - len(incomplete)} of {len(ann)} questions fully annotated"
         + (f"; missing: {incomplete}" if incomplete else "")),
        ("human_reviewed_labels", bool(ann) and reviewed == len(ann),
         f"{reviewed} of {len(ann)} annotations carry human_reviewed + reviewed_by"),
        ("judge_metrics_complete", live["judge_used"] and all(r["judged"] for r in records),
         f"{sum(r['judged'] for r in records)} of {len(records)} answers judged" + ("" if live["judge_used"] else " (no judge configured)")),
        ("answer_models_match", live["answer_models"] in ([], [current]),
         f"answers generated by {live['answer_models'] or 'no generator (all refused before generation)'}; configured gen {current}"),
    ]
    if sim:
        sp = sim["provenance"]
        same = sp["provider"] == rp["provider"] and sp["git"]["commit"] == rp["git"]["commit"]
        checks.append(("personalization_final", bool(sim["status"]["final"]) and same,
                       f"attached simulation: status {sim['status']['status']!r}, provider {sp['provider']!r}, commit {sp['git']['commit']}"))
    checks.append(shared["clean_commit"])
    return report.verdict(checks)


# --- tables and markdown ----------------------------------------------------------------------------------------------------

def question_rows(rag: dict) -> list[dict]:
    rows = report.question_rows(rag)
    for row, r in zip(rows, rag["results"]["modes"][LIVE]["records"], strict=True):
        row.update({"answer_id": r["answer_id"], "retrieval_mode": r["retrieval_mode"], "latency_ms": r["latency_ms"],
                    "citation_validity": rag_eval._ratio(r["n_valid_citations"], r["score"]["n_cit"]), "judge_error": r["judge_error"]})
        if rag["live"]["mode"] != "formal":            # no label was read: an expected outcome would be invented
            row.update({"expected_refusal": None, "refusal_correct": None, "citation_precision": None, "citation_recall": None})
    return rows


def summary_rows(rag: dict, categories: dict) -> list[dict]:
    rows = report.summary_rows(rag, categories)
    for k in EXTRA:
        v, lo, hi, n = report.ci(rag["results"]["modes"][LIVE]["metrics"][k])
        rows.append({"mode": LIVE, "scope": "dataset", "category": "all", "metric": k, "value": v, "ci95_low": lo, "ci95_high": hi, "n": n})
    return rows


def find_simulation(results_dir: Path = common.RESULTS) -> tuple[dict, Path] | None:
    """The newest saved simulate_*.json (eval/simulate.py or run_all.py output). Nothing is run."""
    best = None
    for p in Path(results_dir).rglob("simulate_*.json"):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("kind") == "simulate" and (best is None or d.get("created_at", "") > best[0].get("created_at", "")):
            best = (d, p)
    return best


def _cell(text: str, n: int = 70) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= n else text[:n - 1] + "…"


def markdown(doc: dict) -> str:
    rag, sim, integ, live = doc["rag"], doc["simulate"], doc["integrity"], doc["rag"]["live"]
    prov, res = rag["provenance"], rag["results"]
    m, records = res["modes"][LIVE]["metrics"], res["modes"][LIVE]["records"]
    formal = live["mode"] == "formal"
    f, fc, table = common.fmt, common.fmt_ci, common.md_table
    cell = lambda k: fc(m[k]) if m[k].get("value") is not None else f"n/a ({m[k].get('not_computed') or 'no applicable answer'})"  # noqa: E731
    lines = [f"# Live course evaluation ({live['mode']}) - {integ['label']}", "",
             f"**{integ['label']}** | mode `{live['mode']}` | course {live['course_id']} | session {live['session_id']} | "
             f"run `{doc['run_id']}` | created {doc['created_at']}", ""]
    if not formal:
        lines += ["> **Diagnostic report: judge-based and non-final.** The scores are a judge model's opinion of live tutor "
                  "answers. No reference answer, expected refusal or gold source location was read, so context recall, citation "
                  "precision/recall, location accuracy and refusal precision/recall/F1 are **not computed**. Do not quote these "
                  "numbers as system performance.", ""]
    if not integ["final"]:
        lines += ["> **These results are not final.** Failed checks: "
                  + "; ".join(f"`{c['name']}` ({c['detail']})" for c in integ["checks"] if not c["ok"]) + ".", ""]
    lines += ["## Result integrity", "", table(["check", "passed", "detail"], [[c["name"], "yes" if c["ok"] else "NO", c["detail"]]
                                                                              for c in integ["checks"]]), "",
              "## Provenance", "",
              f"- course `{live['course_id']}`, evaluation session `{live['session_id']}`, {len(live['answer_ids'])} selected answers: "
              f"{', '.join(str(a) for a in live['answer_ids'])}",
              f"- git commit `{prov['git']['commit']}`{' (dirty tree)' if prov['git']['dirty'] else ''}; provider `{prov['provider']}`",
              f"- dataset hash `{doc['provenance']['dataset_sha256']}` (frozen answers `{live['frozen_sha256']}`"
              + (", plus the annotations" if formal else "; annotations not read") + ")",
              f"- answers generated by: {', '.join(live['answer_models']) or 'no generator run (all refused before generation)'}",
              f"- bootstrap: {prov['seeds']}", "",
              table(["role", "model", "family", "version"], [[r, s.get("name"), s.get("family"), s.get("version")] for r, s in prov["models"].items()]), ""]
    j = prov.get("judge")
    lines += ["- judge: " + ("**not configured**: judge-based metrics are n/a" if not j else
                              f"`{j['model']}` (family {j['family']}); shares a family with: {j['shares_family_with'] or 'none'}"),
              "- prompts: " + ", ".join(f"`{n}.v{d['version']}` ({d['sha256'][:10]})" for n, d in prov["prompts"].items()), "",
              table(["threshold", "id", "value", "method", "model", "calibration set", "n"],
                    [[t["name"], t["id"], f(float(t["value"])), t["method"], t.get("model"), str(t.get("calibration_sha") or "")[:10],
                      t.get("n_samples")] for t in doc["thresholds"]]), "",
              "## Method", "",
              "The selected answers are the tutor's real chat answers, frozen when the first report of the session started "
              "(question, shown claims, citations, retrieved passages, refusal state, model runs, latency). The tutor is not "
              "rerun. Scores use the same code as the dataset evaluation (`eval/rag_eval.py`):", "",
              "- **Faithfulness**: share of the shown course claims the judge finds supported by the retrieved passages.",
              "- **Answer relevancy**: does the answer address the question (judge, 0 or 1).",
              "- **Context precision**: average precision of the ranked retrieved passages by judged relevance "
              + ("(answerable questions with a gold location)." if formal else "(answered questions; no gold is involved)."),
              "- **Judge support rate**: shown course claims the judge finds supported by their own citations.",
              "- **Citation validity**: citations that point at a located unit of a current source of this course. It says the "
              "citation can be opened, not that it is the right one.",
              "- **Refusal outcomes**: counts of answered and refused questions, with the refusal reason.",
              "- **Latency**: wall time of the chat turn in milliseconds, for answers that recorded it."]
    if formal:
        lines += ["- **Context recall**: share of the reference-answer sentences the judge finds supported by the retrieved passages.",
                  "- **Citation precision / recall, location accuracy**: citations against the reviewer's source locations "
                  "(page or slide; video time +-15 s; region = page match and bbox IoU >= 0.3). The first citation is the "
                  "lowest unit id cited by the first shown course claim.",
                  "- **Refusal precision / recall / F1**: a refusal is the positive prediction, `off_material` the positive class."]
    dist = doc["dataset"]["category_distribution"]
    lines += ["", "## Questions", "", f"{res['n_questions']} selected answers ({m['answered']} answered, "
              f"{res['n_questions'] - m['answered']} refused). Refusal outcomes: "
              + ", ".join(f"{k} {v}" for k, v in sorted(res["refusal_outcomes"].items())) + ".", ""]
    if formal:
        lines += [table(["category", "questions"], [[t, n] for t, n in dist.items()]), ""]
    keys = (*report.RAGAS, "judge_support_rate", "citation_validity", "refusal_rate", *report.REFUSAL, *report.CITATION,
            *report.LOCATION, "latency_ms_mean", "latency_ms_median", "latency_ms_p95")
    lines += [f"## Results ({'judge-based, non-final' if not formal else integ['label']}; 95% bootstrap CI over questions)", "",
              table(["metric", "value [95% CI]", "n"], [[k, cell(k), m[k]["n"]] for k in keys]), "",
              "![RAG metrics](charts/rag_metrics.svg)", "", "![Refusal](charts/refusal.svg)", ""]
    if formal and doc["rag_by_category"][LIVE]:
        lines += ["## Per-category results", "",
                  table(["category", "n", *report.CATEGORY_STATS], [[t, c["n"]] + [fc(c[k]) for k in report.CATEGORY_STATS]
                                                                    for t, c in doc["rag_by_category"][LIVE].items()]), ""]
    cols = ["faithfulness", "answer_relevancy", "context_precision"] + (["context_recall"] if formal else [])
    lines += ["## Per-question results", "",
              table(["answer", "category", "refused", "latency ms", *cols, "citations (valid)", "question"],
                    [[r["answer_id"], r["type"], "yes" if r["refused"] else "no", r["latency_ms"] if r["latency_ms"] is not None else "n/a",
                      *[f(r[k]) for k in cols], f"{r['score']['n_cit']} ({r['n_valid_citations']})", _cell(r["question"])] for r in records]), "",
              "All columns: `rag_question_results.csv`; aggregates: `rag_summary.csv`.", ""]
    if res["failures"]:
        lines += ["## Failures", "", table(["answer", "error"], [[x["answer_id"], _cell(x["error"], 160)] for x in res["failures"]]), ""]
    pers = doc["personalization"]
    lines += ["## Personalization (simulated students)", ""]
    if sim is None:
        lines += [f"**Not included.** {pers['reason']} No personalization value is reported.", ""]
    else:
        sp, sres = sim["provenance"], sim["results"]
        pols = list(sres["policies"])
        lines += [f"Attached, not rerun: `{pers['source']}` (created {sim.get('created_at')}, split `{sim['split']}`, provider "
                  f"`{sp['provider']}`, commit `{sp['git']['commit']}`, status **{sim['status']['status']}**). It simulates students on "
                  "the bundled gold course, not on this course.", "",
                  table(["metric", *pols], [[k] + [fc(sres["policies"][p].get(k)) for p in pols] for k in report.SIM_KEYS]), "",
                  "![Mastery gain](charts/mastery_gain.svg)", "", "![Repetition rate](charts/repetition_rate.svg)", "",
                  "Sessions, calibration and paired differences: `personalization_results.csv`.", ""]
    limits = [f"`{c['name']}` failed: {c['detail']}." for c in integ["checks"] if not c["ok"]]
    limits += ["The questions are the ones a user chose to ask and select; they are not a sample of any defined population.",
               "Judge-based scores are a model's judgement with simplified RAGAS-style definitions. Answer relevancy is 0/1.",
               "Only course claims are judged; general-knowledge blocks of an enriched tutor answer are not scored.",
               f"{len(records)} questions give wide intervals; latency covers {len(_latency(records))} "
               f"of {len(records)} answers (older answers recorded none)."]
    if formal and not (dist.get("off_material") and len(dist) > 1):
        limits.append("Refusal precision/recall need both off-material and answerable questions; with one class they are n/a.")
    lines += ["## Limitations", ""] + [f"- {x}" for x in limits] + [""]
    return "\n".join(lines)


# --- writing ----------------------------------------------------------------------------------------------------------------

def write(rag: dict, sim: dict | None, out_dir: Path, personalization: dict) -> dict[str, Path]:
    """Write every artifact into the new directory `out_dir` (FileExistsError if it exists) and zip them."""
    out_dir = Path(out_dir)
    (out_dir / "charts").mkdir(parents=True)                       # an existing run directory is never reused
    integ = integrity(rag, sim)
    run_id, live = out_dir.resolve().name, rag["live"]
    prov = {**report.provenance_row(run_id, integ, rag, sim), "evaluation_mode": live["mode"], "course_id": live["course_id"],
            "session_id": live["session_id"], "answer_ids": " ".join(str(a) for a in live["answer_ids"]),
            "judge": (rag["provenance"].get("judge") or {}).get("model")}
    seeds = rag["provenance"]["seeds"]
    records = rag["results"]["modes"][LIVE]["records"]
    formal = live["mode"] == "formal"
    categories = {LIVE: report.by_category(records, int(seeds["n_boot"]), int(seeds["bootstrap"])) if formal else {}}
    counts = Counter(r["type"] for r in records)
    doc = {"schema_version": common.SCHEMA_VERSION, "kind": "system_evaluation", "source": "live_session", "mode": live["mode"],
           "run_id": run_id, "created_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"), "final": integ["final"],
           "final_label": integ["label"], "integrity": integ, "provenance": prov, "thresholds": report.thresholds_of(rag, sim),
           "dataset": {"split": "live", "course_id": live["course_id"], "session_id": live["session_id"],
                       "answer_ids": live["answer_ids"], "n_questions": len(records),
                       "category_distribution": {t: counts[t] for t in CATEGORIES if counts[t]}},
           "rag_by_category": categories, "failures": rag["results"]["failures"], "personalization": personalization,
           "rag": rag, "simulate": sim}
    chart_svgs = report.charts(rag, sim, prov)
    paths = {"json": out_dir / "system_evaluation.json", "markdown": out_dir / "system_evaluation.md",
             "rag_questions": out_dir / "rag_question_results.csv", "rag_summary": out_dir / "rag_summary.csv",
             **({"personalization": out_dir / "personalization_results.csv"} if sim else {}),
             **{f"chart_{name}": out_dir / "charts" / f"{name}.svg" for name in chart_svgs}}
    doc["artifacts"] = {k: str(p.relative_to(out_dir)) for k, p in paths.items()} | {"zip": "system_evaluation.zip"}
    report.write_csv(paths["rag_questions"], question_rows(rag), prov)
    report.write_csv(paths["rag_summary"], summary_rows(rag, categories), prov)
    if sim:
        report.write_csv(paths["personalization"], report.personalization_rows(sim), prov)
    for name, svg in chart_svgs.items():
        with open(paths[f"chart_{name}"], "x") as fh:
            fh.write(svg)
    with open(paths["markdown"], "x") as fh:
        fh.write(markdown(doc))
    with open(paths["json"], "x") as fh:
        fh.write(json.dumps(doc, indent=2, default=str) + "\n")
    paths["zip"] = out_dir / "system_evaluation.zip"
    with zipfile.ZipFile(paths["zip"], "x", zipfile.ZIP_DEFLATED) as z:
        for p in paths.values():
            if p != paths["zip"]:
                z.write(p, f"{run_id}/{p.relative_to(out_dir)}")
    return paths


# --- self-check -------------------------------------------------------------------------------------------------------------

class _StubJudge:
    """Deterministic judge for the self-check: answers the two judge prompts from the indexes in the prompt text."""

    def complete(self, role, prompt, variables, schema, fresh=False):
        assert role == "judge", role
        if prompt == "judge_relevance":
            n = variables["items"].count("Item idx ")
            return SimpleNamespace(output=schema(verdicts=[{"idx": i, "relevant": i % 3 != 2} for i in range(n)]))
        blocks = re.split(r"(?:^|\n\n)Claim idx \d+: ", variables["claims"])[1:]
        return SimpleNamespace(output=schema(verdicts=[
            {"idx": i, "verdict": "supported" if i % 2 == 0 else "partial",
             "supporting_unit_ids": [int(u) for u in re.findall(r"\[U(\d+)\]", b)[:1]] if i % 2 == 0 else []}
            for i, b in enumerate(blocks)]))


def sample_items() -> list[dict]:
    """Four invented frozen answers (two answered from a PDF, one from a video, one refused) with full annotations."""
    def unit(u, filename, page=None, t=None):
        return {"unit_id": u, "rank": u, "text": f"Passage {u} about topic {u}.", "filename": filename, "page": page, "t_start": t}

    def cite(u, filename, page=None, bbox=None, t=None):
        return {"unit_id": u, "source_id": 1 if page else 2, "filename": filename, "page": page, "bbox": bbox, "t_start": t,
                "t_end": t + 20 if t is not None else None, "modality": "text" if page else "transcript",
                "text": f"Passage {u} about topic {u}.", "valid": True, "retrieved": True}
    items = []
    for n in range(4):
        refused, video = n == 3, n == 2
        units = [unit(10 * n + k, "lecture.mp4" if video else "notes.pdf", None if video else n + 1, 30.0 * k if video else None)
                 for k in (1, 2, 3)]
        cits = [] if refused else [cite(10 * n + 1, "lecture.mp4", t=30.0) if video else cite(10 * n + 1, "notes.pdf", n + 1, [50, 60, 300, 120])]
        snap = {"answer_id": 100 + n, "course_id": 7, "question": f"Invented question {n}?", "created_at": "2026-01-01T00:00:00Z",
                "refused": refused, "refusal_reason": "insufficient_evidence" if refused else None, "category": None,
                "latency_ms": None if n == 0 else 900 + 100 * n, "verification_level": 0 if refused else 3,
                "claims": [] if refused else [{"idx": k, "text": f"Claim {k} of answer {n}.", "proposed_kind": "source", "verdict": "supported",
                                               "disposition": "source", "citation_ids": [10 * n + 1]} for k in (0, 1)],
                "citations": cits,
                "retrieval": {"id": 500 + n, "mode": "full", "scope": {}, "sufficient": not refused, "top_rerank_score": 0.6,
                              "threshold_id": 1, "category": None, "units": units},
                "model_runs": [] if refused else [{"id": n, "role": "gen", "model": "fake-gen", "family": "fake-gen", "version": "1",
                                                   "prompt": "tutor_answer", "prompt_version": 4, "status": "ok", "latency_ms": 800,
                                                   "tokens_in": 100, "tokens_out": 50}]}
        gold = [] if refused else [{"source_id": 2, "source": "lecture.mp4", "kind": "video", "t": 35.0}] if video else \
            [{"source_id": 1, "source": "notes.pdf", "kind": "pdf", "page": n + 1, "bbox": [48, 58, 310, 125]}]
        items.append({"snapshot": snap, "expected": "off_material" if refused else "answerable",
                      "category": "off_material" if refused else "direct", "gold": gold,
                      "reference_answer": "" if refused else f"Passage {10 * n + 1} about topic {10 * n + 1}. It is explained there.",
                      "human_reviewed": True, "reviewed_by": "self-check"})
    return items


def sample_provenance(provider: str = "fake", **over) -> dict:
    return {"git": common.git_info(), "manifest_sha256": {"session_1/answers": "0" * 64}, "provider": provider,
            "models": {r: {"kind": "llm", "name": f"fake-{r}", "family": f"fake-{r}", "version": "1"}
                       for r in ("gen", "verify", "vlm", "judge", "embed", "rerank")},
            "prompts": {"tutor_answer": {"version": 4, "sha256": "0" * 64}, "judge_relevance": {"version": 1, "sha256": "1" * 64}},
            "thresholds": [{"id": 1, "name": "sufficiency", "value": 0.5, "method": "calibrated", "model": "fake-rerank",
                            "calibration_sha": "2" * 64, "n_samples": 51, "provisional": False}],
            "provisional_thresholds_in_use": [], "learner_params": {"version": 1, "sha256": None}, "seeds": {"bootstrap": 0, "n_boot": 50},
            "judge": {"model": "fake-judge", "family": "fake-judge", "shares_family_with": []}, "warnings": [], **over}


def self_check(root: Path) -> list[Path]:
    import xml.etree.ElementTree as ET
    items, settings = sample_items(), SimpleNamespace(claim_verify_batch_size=12)
    frozen = report.digest([i["snapshot"] for i in items])

    def build(mode, prov=None, its=items, judge=True):
        res = evaluate(_StubJudge(), settings, its, mode, judge=judge, n_boot=50)
        return payload(res, prov or sample_provenance(), its, mode=mode, course_id=7, session_id=1, frozen_sha256=frozen, judge=judge)
    none = {"included": False, "reason": "Not requested."}
    written = []

    # diagnostic: no label is read, nothing gold-based is computed, never final
    blank = [{**i, "expected": None, "category": None, "gold": [], "reference_answer": None} for i in items]
    assert json.dumps(build("diagnostic")["results"], sort_keys=True) == json.dumps(build("diagnostic", its=blank)["results"], sort_keys=True)
    diag = build("diagnostic")
    paths = write(diag, None, root / "run_diagnostic", none)
    written += paths.values()
    doc = json.loads(paths["json"].read_text())
    m = doc["rag"]["results"]["modes"][LIVE]["metrics"]
    assert doc["final"] is False and doc["final_label"] == "FINAL: NO" and doc["mode"] == "diagnostic"
    assert all(m[k]["value"] is None and m[k]["not_computed"] for k in GOLD_KEYS), "gold metric computed without gold"
    assert all(m[k]["value"] is not None for k in (*JUDGE_KEYS, "citation_validity", "refusal_rate", "latency_ms_mean"))
    assert m["latency_ms_mean"]["value"] == 1100 and doc["rag"]["live"]["annotations"] == []
    md = paths["markdown"].read_text()
    assert md.startswith("# Live course evaluation (diagnostic) - FINAL: NO") and "judge-based and non-final" in md
    assert "**Not included.**" in md and "personalization" not in paths and not (root / "run_diagnostic" / "charts" / "mastery_gain.svg").exists()
    rows = list(csv.DictReader(open(paths["rag_questions"], newline="")))
    assert len(rows) == 4 and all(r["expected_refusal"] == "" and r["final"] == "FINAL: NO" and r["course_id"] == "7" for r in rows)
    assert rows[0]["answer_ids"] == "100 101 102 103" and rows[0]["git_commit"] and rows[0]["dataset_sha256"] and rows[0]["judge"] == "fake-judge"
    assert all(r["context_recall"] == "" and r["citation_precision"] == "" for r in rows)
    with zipfile.ZipFile(paths["zip"]) as z:
        assert {n.split("/", 1)[1] for n in z.namelist()} == {str(p.relative_to(root / "run_diagnostic")) for k, p in paths.items() if k != "zip"}
    for k, p in paths.items():
        if k.startswith("chart_"):
            assert ET.parse(p).getroot().tag.endswith("svg"), k
    try:                                                         # a second report never replaces the first
        write(diag, None, root / "run_diagnostic", none)
        raise AssertionError("overwrote an existing report")
    except FileExistsError:
        pass
    # without a judge the judge metrics are n/a, not zero
    nj = build("diagnostic", judge=False)["results"]["modes"][LIVE]["metrics"]
    assert nj["faithfulness"]["value"] is None and nj["citation_validity"]["value"] == 1.0

    # formal: gold metrics appear; a fake provider is still FINAL: NO
    formal = build("formal")
    sim = report.sample()[1]
    paths = write(formal, sim, root / "run_formal", {"included": True, "source": "self-check sample"})
    written += paths.values()
    doc = json.loads(paths["json"].read_text())
    m = doc["rag"]["results"]["modes"][LIVE]["metrics"]
    assert doc["final"] is False and all(m[k]["value"] is not None for k in GOLD_KEYS), [k for k in GOLD_KEYS if m[k]["value"] is None]
    assert m["refusal_f1"]["value"] == 1.0 and m["citation_recall_micro"]["value"] == 1.0 and m["location_accuracy_region"]["value"] == 1.0
    failed = {c["name"] for c in doc["integrity"]["checks"] if not c["ok"]}
    assert "real_models" in failed and "personalization_final" in failed and "formal_mode" not in failed, failed
    assert paths["personalization"].exists() and paths["chart_mastery_gain"].exists()
    assert "FINAL: NO" in paths["markdown"].read_text() and "Attached, not rerun" in paths["markdown"].read_text()

    # the gate: FINAL: YES needs a formal report, real models, a clean commit and human review of every annotation
    clean = sample_provenance("real", git={"commit": "0" * 40, "dirty": False},
                              models={r: {"kind": "llm", "name": "fake-gen" if r == "gen" else f"m-{r}", "family": r, "version": "1"}
                                      for r in ("gen", "verify", "vlm", "judge", "embed", "rerank")})
    assert integrity(build("formal", clean), None)["final"] is True
    assert integrity(build("diagnostic", clean), None)["final"] is False
    unreviewed = [{**i, "human_reviewed": False} for i in items[:1]] + items[1:]
    assert {c["name"] for c in integrity(build("formal", clean, unreviewed), None)["checks"] if not c["ok"]} == {"human_reviewed_labels"}
    tampered = build("formal", clean)
    tampered["live"]["frozen_sha256"] = "f" * 64
    assert integrity(tampered, None)["final"] is False
    try:                                                         # a missing annotation stops a formal report
        build("formal", clean, [{**items[0], "reference_answer": " ", "gold": []}] + items[1:])
        raise AssertionError("formal report built without annotations")
    except report.ReportRefused as e:
        assert "reference answer" in str(e) and "source location" in str(e)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-check", action="store_true", required=True,
                    help="write a diagnostic and a formal FINAL: NO report from invented answers and verify them")
    ap.add_argument("--output", type=Path, help="new directory for the two sample run directories")
    args = ap.parse_args(argv)
    for p in self_check(args.output or Path(tempfile.mkdtemp(prefix="live_evaluation_selfcheck_"))):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
