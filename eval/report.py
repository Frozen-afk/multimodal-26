"""Report-ready system evaluation: one run directory with JSON, CSV, Markdown and SVG charts, built from the payloads of
`rag_eval.run` and `simulate.run`. Nothing here calls a model or recomputes a score differently: aggregates come from
`rag_eval.STATS`, `common.with_ci` and the simulate summary.

    python eval/run_all.py --provider real --output eval/results/<run-name>     # the whole evaluation, then this report
    python eval/report.py rag_*.json simulate_*.json --output <new directory>   # rebuild the report from saved payloads
    python eval/report.py --self-check                                          # small deterministic sample, no database

Files (never overwritten; an existing file stops the run): system_evaluation.json, system_evaluation.md,
rag_question_results.csv (one row per question and retrieval mode), rag_summary.csv, personalization_results.csv,
charts/{rag_metrics,retrieval_ablation,refusal,mastery_gain,repetition_rate}.svg.

`FINAL: YES` needs every check of `integrity()`; anything else is `FINAL: NO`. Charts need no plotting package.
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from html import escape
from pathlib import Path

import common
import numpy as np
import rag_eval
import simulate

RAGAS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
REFUSAL = ("refusal_precision", "refusal_recall", "refusal_f1")
CITATION = ("citation_precision_micro", "citation_recall_micro", "citation_precision_macro", "citation_recall_macro")
LOCATION = ("location_accuracy_source", "location_accuracy_page", "location_accuracy_region")
METRICS = (*RAGAS, *REFUSAL, *CITATION, *LOCATION)
# refusal precision/recall/F1 need both classes, so a single category gets the refusal rate and refusal accuracy instead
CATEGORY_STATS = {
    **{k: rag_eval.STATS[k] for k in (*RAGAS, *CITATION, *LOCATION)},
    "refusal_rate": lambda rs: float(np.mean([r["refused"] for r in rs])),
    "refusal_accuracy": lambda rs: float(np.mean([r["refused"] == (r["type"] == "off_material") for r in rs])),
}
ABLATION = ("context_precision", "context_recall", "citation_precision_micro", "citation_recall_micro", "location_accuracy_page",
            "faithfulness")
SIM_KEYS = ("served", "gain_per_session", "net_change_per_session", "repetition_rate", "auc_p", "rmse_p", "rmse_m", "coverage",
            "misconception_recall", "misconception_recall_exposed")
CHARTS = ("rag_metrics", "retrieval_ablation", "refusal", "mastery_gain", "repetition_rate")
REQUIRED_ROLES = ("gen", "verify", "embed", "rerank")


class ReportRefused(RuntimeError):
    pass


def ci(d: dict | None) -> tuple:
    """(value, low, high, n) of a with_ci() dict."""
    d = d or {}
    lo, hi = d.get("ci95") or (None, None)
    return d.get("value"), lo, hi, d.get("n")


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# --- result integrity ---------------------------------------------------------------------------------------------------

def model_checks(rp: dict, provisional: list[str]) -> dict[str, tuple]:
    """The checks that depend only on the run's models, thresholds and commit (shared with live_report.integrity)."""
    judge = rp.get("judge")
    missing = [r for r in REQUIRED_ROLES if r not in rp["models"]]
    return {
        "real_models": ("real_models", rp["provider"] == "real" and not missing,
                        f"provider {rp['provider']!r}" + (f"; roles missing: {missing}" if missing else "")),
        "independent_judge": ("independent_judge", bool(judge) and not judge["shares_family_with"],
                              "no judge configured" if not judge else f"judge {judge['model']} ({judge['family']}); shares a family with: "
                                                                      f"{judge['shares_family_with'] or 'none'}"),
        "calibrated_thresholds": ("calibrated_thresholds", bool(rp["thresholds"]) and not provisional,
                                  f"provisional: {provisional}" if provisional else f"{len(rp['thresholds'])} thresholds recorded, none provisional"),
        "clean_commit": ("clean_commit", bool(rp["git"]["commit"]) and not rp["git"]["dirty"],
                         f"commit {rp['git']['commit']}" + (" with uncommitted changes" if rp["git"]["dirty"] else "")),
    }


def verdict(checks: list[tuple]) -> dict:
    final = all(ok for _, ok, _ in checks)
    return {"final": final, "label": "FINAL: YES" if final else "FINAL: NO",
            "checks": [{"name": n, "ok": bool(ok), "detail": d} for n, ok, d in checks]}


def integrity(rag: dict, sim: dict) -> dict:
    """Is this run final? Refuses mixed runs; every check must hold for FINAL: YES (fail closed)."""
    rp, sp = rag["provenance"], sim["provenance"]
    for what, a, b in (("provider", rp["provider"], sp["provider"]), ("git commit", rp["git"]["commit"], sp["git"]["commit"]),
                       ("gold manifest", rp["manifest_sha256"], sp["manifest_sha256"])):
        if a != b:
            raise ReportRefused(f"RAG and simulation results come from different runs ({what} differs); they are never mixed")
    manifest = json.loads((common.GOLD / "MANIFEST.json").read_text())
    on_disk = {rel: hashlib.sha256((common.GOLD / rel).read_bytes()).hexdigest() if (common.GOLD / rel).exists() else None
               for rel in rp["manifest_sha256"]}
    changed = sorted(rel for rel, sha in rp["manifest_sha256"].items() if on_disk[rel] != sha)
    claims_path = common.GOLD / "heldout" / "claims.jsonl"
    claims = common.read_jsonl(claims_path) if claims_path.exists() else []
    reviewed = sum(bool(c.get("human_reviewed")) and bool(c.get("reviewed_by")) for c in claims)
    heldout_n = len(common.read_jsonl(common.GOLD / "heldout" / "rag.jsonl"))
    shared = model_checks(rp, sorted(set(rp["provisional_thresholds_in_use"]) | set(sp["provisional_thresholds_in_use"])))
    checks = [
        shared["real_models"], shared["independent_judge"], shared["calibrated_thresholds"],
        ("manifest_hashes_match", bool(manifest.get("frozen")) and bool(rp["manifest_sha256"]) and not changed,
         f"changed since the run: {changed}" if changed else f"{len(on_disk)} frozen files re-hashed"),
        ("human_reviewed_labels", bool(claims) and reviewed == len(claims),
         f"{reviewed} of {len(claims)} heldout claim labels carry human_reviewed + reviewed_by"),
        ("real_course_data", manifest.get("synthetic") is False,
         "MANIFEST.json does not declare \"synthetic\": false; the bundled gold course is generated by eval/gold/build.py"),
        ("complete_heldout_split", rag["split"] == "heldout" and sim["split"] == "heldout" and rag["results"]["n_questions"] == heldout_n,
         f"RAG split {rag['split']!r} with {rag['results']['n_questions']} of {heldout_n} heldout questions; simulation split {sim['split']!r}"),
        shared["clean_commit"],
    ]
    return verdict(checks)


def thresholds_of(rag: dict, sim: dict | None) -> list[dict]:
    return list({t["id"]: t for p in (rag, sim) if p for t in p["provenance"]["thresholds"]}.values())


def provenance_row(run_id: str, integ: dict, rag: dict, sim: dict | None) -> dict:
    """The provenance every CSV row and chart carries (the JSON has the full records). `sim` is None when a live
    report (live_report.py) carries no simulation."""
    p, cfg = rag["provenance"], sim["results"]["config"] if sim else {}
    return {
        "run_id": run_id, "final": integ["label"], "provider": p["provider"], "git_commit": p["git"]["commit"],
        "git_dirty": p["git"]["dirty"], "dataset_sha256": digest(p["manifest_sha256"]),
        "models": "; ".join(f"{r}={m.get('name')}@{m.get('version')}" for r, m in p["models"].items()),
        "prompts": "; ".join(f"{n}.v{d['version']}" for n, d in p["prompts"].items()),
        "thresholds": "; ".join(f"{t['name']}#{t['id']}" for t in thresholds_of(rag, sim)),
        "seeds": json.dumps({"rag": p["seeds"], "simulate": sim["provenance"]["seeds"] if sim else None}, sort_keys=True),
        "config": json.dumps({"rag_split": rag["split"], "simulate_split": sim["split"] if sim else None, "students": cfg.get("n_students"),
                              "sessions": cfg.get("sessions"), "per_session": cfg.get("per_session")}, sort_keys=True),
    }


# --- tables -------------------------------------------------------------------------------------------------------------

def by_category(records: list[dict], n_boot: int, seed: int) -> dict:
    out = {}
    for t in rag_eval.TYPES:
        rs = [r for r in records if r["type"] == t]
        if rs:
            out[t] = {"n": len(rs), **{k: common.with_ci(rs, fn, n_boot, seed) for k, fn in CATEGORY_STATS.items()}}
    return out


def _share(hits: list) -> float | None:
    return sum(hits) / len(hits) if hits else None


def question_rows(rag: dict) -> list[dict]:
    rows = []
    for mode, d in rag["results"]["modes"].items():
        for r in d["records"]:
            s = r["score"]
            rows.append({
                "mode": mode, "question_id": r["id"], "category": r["type"], "question": r["question"],
                "expected_refusal": r["type"] == "off_material", "refused": r["refused"],
                "refusal_correct": r["refused"] == (r["type"] == "off_material"), "refusal_reason": r.get("refusal_reason"),
                "retrieval_sufficient": r.get("sufficient"), "top_rerank_score": r.get("top_rerank_score"),
                "threshold_id": r.get("threshold_id"), "verification_level": r.get("verification_level"),
                **{k: r.get(k) for k in RAGAS},
                "n_citations": s["n_cit"], "n_gold_locations": s["n_gold"],
                "citation_precision": _share(s["cit_hit"]["page"]), "citation_recall": _share(s["gold_hit"]["page"]),
                "source_correct": s["top1"]["source"], "page_or_time_correct": s["top1"]["page"], "region_correct": s["top1"]["region"],
                "n_claims": r["n_claims"], "judge_supported_claims": r["judge_supported"]})
    return rows


def summary_rows(rag: dict, categories: dict) -> list[dict]:
    def row(mode, scope, category, metric, d, n=None):
        v, lo, hi, dn = ci(d)
        return {"mode": mode, "scope": scope, "category": category, "metric": metric, "value": v, "ci95_low": lo, "ci95_high": hi,
                "n": dn if n is None else n}
    rows = []
    for mode, d in rag["results"]["modes"].items():
        rows += [row(mode, "dataset", "all", k, d["metrics"][k]) for k in METRICS]
        for cat, c in categories[mode].items():
            rows += [row(mode, "category", cat, k, c[k], c["n"]) for k in CATEGORY_STATS]
    return rows


def personalization_rows(sim: dict) -> list[dict]:
    def row(policy, scope, index, metric, d, n=None):
        v, lo, hi, dn = ci(d)
        return {"policy": policy, "scope": scope, "index": index, "metric": metric, "value": v, "ci95_low": lo, "ci95_high": hi,
                "n": dn if n is None else n}
    res, rows = sim["results"], []
    for policy, s in res["policies"].items():
        rows += [row(policy, "overall", "", k, s.get(k)) for k in SIM_KEYS]
        rows += [row(policy, "session", g["session"], "mastery_gain", g["gain"]) for g in s.get("gain_by_session", [])]
        rows += [row(policy, "session", a["session"], "prediction_auc", a["auc"]) for a in s["auc_by_session"]]
        for c in s["calibration_curve"]:
            label = f"{c['lo']:.1f}-{c['hi']:.1f}"
            rows += [row(policy, "calibration_bin", label, "mean_predicted_p", {"value": c["mean_p"]}, c["n"]),
                     row(policy, "calibration_bin", label, "observed_correct_rate", {"value": c["observed"]}, c["n"])]
    for name, c in res["comparisons"].items():
        rows += [row(name, "paired_difference", "", k, d) for k, d in c.items()]
    return rows


def write_csv(path: Path, rows: list[dict], prov: dict) -> None:
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*rows[0], *prov] if rows else list(prov))
        w.writeheader()
        w.writerows({**r, **prov} for r in rows)


# --- charts (plain SVG) -------------------------------------------------------------------------------------------------

COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")          # fixed categorical order, light surface
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def bar_chart(title: str, groups: list, series: list, cell, footer: str, unit: bool = True) -> str:
    """Grouped bars with 95% CI whiskers. `cell(group, series)` returns a with_ci() dict or None; `unit` fixes the axis to 0..1."""
    W, H, L, R, T, B = 860, 440, 64, 20, 68, 92
    data = {(g, s): ci(cell(g, s)) for g in groups for s in series}
    nums = [x for v, lo, hi, _ in data.values() for x in (v, lo, hi) if x is not None]
    lo, hi = min([0.0, *nums]), max([0.0, *nums])
    hi = 1.0 if unit and hi <= 1.0 else hi + (hi - lo) * 0.15
    lo = lo - (hi - lo) * 0.15 if lo < 0 else lo
    if hi <= lo:
        hi = lo + 1.0

    def y(v: float) -> float:
        return T + (hi - v) / (hi - lo) * (H - T - B)
    gw = (W - L - R) / len(groups)
    bw = min(48.0, (gw * 0.8 - 2 * (len(series) - 1)) / len(series))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="system-ui, sans-serif">',
           f"<title>{escape(title)}</title>", f"<desc>{escape(footer)}</desc>", f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
           f'<text x="{L}" y="26" font-size="15" font-weight="600" fill="{INK}">{escape(title)}</text>']
    for i, s in enumerate(series if len(series) > 1 else []):
        out += [f'<rect x="{L + i * 150}" y="40" width="12" height="12" rx="2" fill="{COLORS[i]}"/>',
                f'<text x="{L + i * 150 + 18}" y="50" font-size="12" fill="{MUTED}">{escape(str(s))}</text>']
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        out += [f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>',
                f'<text x="{L - 8}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{v:.3g}</text>']
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{MUTED}"/>')
    for gi, g in enumerate(groups):
        gx = L + gi * gw
        x0 = gx + (gw - (len(series) * bw + 2 * (len(series) - 1))) / 2
        words = str(g).replace("_", " ").split() or [""]
        lines = words if len(str(g)) * 6.5 > gw else [" ".join(words)]
        out.append(f'<text x="{gx + gw / 2:.1f}" y="{H - B + 18}" font-size="11" text-anchor="middle" fill="{MUTED}">'
                   + "".join(f'<tspan x="{gx + gw / 2:.1f}" dy="{13 if j else 0}">{escape(w)}</tspan>' for j, w in enumerate(lines)) + "</text>")
        for si, s in enumerate(series):
            v, clo, chi, n = data[(g, s)]
            x = x0 + si * (bw + 2)
            if v is None:
                out.append(f'<text x="{x + bw / 2:.1f}" y="{y(0) - 4:.1f}" font-size="10" text-anchor="middle" fill="{MUTED}">n/a</text>')
                continue
            tip = f"{g} / {s}: {common.fmt_ci({'value': v, 'ci95': (clo, chi) if clo is not None else None})} (n={n})"
            out.append(f'<rect x="{x:.1f}" y="{min(y(v), y(0)):.1f}" width="{bw:.1f}" height="{abs(y(v) - y(0)):.1f}" rx="3" '
                       f'fill="{COLORS[si]}"><title>{escape(tip)}</title></rect>')
            if clo is not None:
                out.append(f'<line x1="{x + bw / 2:.1f}" x2="{x + bw / 2:.1f}" y1="{y(clo):.1f}" y2="{y(chi):.1f}" stroke="{INK}" stroke-width="1.25"/>')
            if len(data) <= 12:
                top = min(y(v), y(chi) if chi is not None else y(v))
                out.append(f'<text x="{x + bw / 2:.1f}" y="{top - 5:.1f}" font-size="11" text-anchor="middle" fill="{INK}">{v:.3f}</text>')
    out += [f'<text x="{L}" y="{H - 12}" font-size="10" fill="{MUTED}">{escape(footer)}</text>', "</svg>"]
    return "\n".join(out) + "\n"


def charts(rag: dict, sim: dict | None, prov: dict) -> dict[str, str]:
    """The five charts; without a simulation (`sim` None, live reports) only the three RAG charts."""
    modes, pols = rag["results"]["modes"], sim["results"]["policies"] if sim else {}
    head = "full" if "full" in modes else list(modes)[-1]
    foot = (f"{prov['final']} | provider {prov['provider']} | commit {str(prov['git_commit'])[:10]} | run {prov['run_id']} | "
            "whiskers: 95% bootstrap CI")
    sessions = [g["session"] for g in next(iter(pols.values())).get("gain_by_session", [])] if pols else []
    gains = {(g["session"], p): g["gain"] for p, s in pols.items() for g in s.get("gain_by_session", [])}
    out = {
        "rag_metrics": bar_chart(f"RAG metrics, retrieval mode {head}", [*RAGAS, "citation_precision_micro", "citation_recall_micro",
                                 "location_accuracy_page"], [head], lambda g, s: modes[s]["metrics"][g], foot),
        "retrieval_ablation": bar_chart("Retrieval ablation", list(ABLATION), list(modes), lambda g, s: modes[s]["metrics"][g], foot),
        "refusal": bar_chart("Off-material refusal by retrieval mode", list(REFUSAL), list(modes),
                             lambda g, s: modes[s]["metrics"][g], foot)}
    return out if sim is None else {
        **out,
        "mastery_gain": bar_chart("True mastery gain by session and policy (simulated students)", [f"session {s}" for s in sessions] or ["no data"],
                                  list(pols), lambda g, s: gains.get((int(g.split()[1]), s)) if sessions else None, foot, unit=False),
        "repetition_rate": bar_chart("Question repetition rate by policy (simulated students)", ["repetition rate"], list(pols),
                                     lambda g, s: pols[s].get("repetition_rate"), foot),
    }


# --- markdown -----------------------------------------------------------------------------------------------------------

METHOD = """## Methodology and metric definitions

**What RAGAS evaluates.** RAGAS scores a retrieval-augmented answer along two axes with an LLM judge: is the *answer*
grounded in and relevant to what was retrieved, and did the *retrieval* bring the right context. The four metrics below
are computed by `eval/rag_eval.py` as simplified RAGAS-style definitions using the `judge` role and the product's own
verification code; they are not the scores of the `ragas` package (that package is used only by `eval/course_benchmark.py`).

- **Faithfulness**: share of the claims shown in an answer that the judge finds supported by the retrieved context.
  Refused answers have no claims and are left out. 1.0 = nothing in the answer goes beyond the retrieved material.
- **Answer relevancy**: does the answer address the question, judged 0 or 1 per answered question; the mean is reported.
- **Context precision**: average precision of the ranked retrieved units by judged relevance to the question
  (questions with a gold location). High = relevant units are ranked first.
- **Context recall**: share of the reference-answer sentences the judge finds supported by the retrieved context.
  High = retrieval found what a complete answer needs.
- **Citation precision / recall**: cited locations that match a gold location / gold locations matched by a citation.
  Micro pools citations over questions; macro averages per question and counts a refusal of an answerable question as 0.
- **Location accuracy**: the first citation matches a gold location at source level (same file), page/timestamp level
  (same page, or the cited video span overlaps gold time +-15 s) and region level (page match and bbox IoU >= 0.3).
- **Off-material refusal**: a refusal is the positive prediction and `off_material` questions are the positive class;
  every other category (ambiguous included) should be answered. Precision = correct refusals / all refusals,
  recall = refused off-material questions / all off-material questions, F1 = their harmonic mean. Per category the
  report gives the refusal rate and refusal accuracy, because precision and recall need both classes.
- **Retrieval ablation**: the same questions run through `vector`, `hybrid`, `rerank` and `full` retrieval.
- **Confidence intervals**: 95% percentile bootstrap, resampling questions (RAG) or students (simulation).

**Simulated personalization.** `eval/simulate.py` samples students with hidden per-concept abilities, a learning rate,
a forgetting half-life and injected misconceptions, answering through a 3PL response model that differs from the
system's learner model on purpose. The same students (same seed) practise for several sessions under three policies:
`adaptive` (the product's selection), `random` (uniform over the bank) and `syllabus` (syllabus order, easy to hard).
Selection, grading and the learner model run for real; only the answers are simulated. **Mastery gain per session** is
the change in the mean true mastery `sigmoid(a)` over all concepts within a session. **Repetition rate** is the share of
questions after the first assessment that repeat an earlier one (same rendered question, same signature, or stem cosine
above the dedup threshold). **Prediction AUC** and the **calibration curve** compare the learner model's predicted
probability of a correct answer with the simulated outcome. Policy differences are paired by student seed.
"""


def markdown(doc: dict) -> str:
    rag, sim, integ, prov = doc["rag"], doc["simulate"], doc["integrity"], doc["rag"]["provenance"]
    modes, res = rag["results"]["modes"], sim["results"]
    head = "full" if "full" in modes else list(modes)[-1]
    f, fc, table = common.fmt, common.fmt_ci, common.md_table
    lines = [f"# System evaluation - {integ['label']}", "", f"**{integ['label']}** | run `{doc['run_id']}` | created {doc['created_at']}", ""]
    if not integ["final"]:
        lines += ["> **These results are not final and must not be quoted as system or model performance.** Failed checks: "
                  + "; ".join(f"`{c['name']}` ({c['detail']})" for c in integ["checks"] if not c["ok"]) + ".", ""]
    if rag.get("changed_after_heldout"):
        lines += [f"> **Note:** earlier heldout results exist from other commits ({rag['changed_after_heldout']}); "
                  "the pipeline changed after heldout numbers were seen.", ""]
    lines += ["## Result integrity", "", table(["check", "passed", "detail"], [[c["name"], "yes" if c["ok"] else "NO", c["detail"]]
                                                                              for c in integ["checks"]]), "",
              "## Provenance", "",
              f"- git commit `{prov['git']['commit']}`{' (dirty tree)' if prov['git']['dirty'] else ''}; provider `{prov['provider']}`",
              f"- dataset: `eval/gold` manifest digest `{doc['provenance']['dataset_sha256']}` ({len(prov['manifest_sha256'])} files; "
              "per-file sha256 in the JSON)",
              f"- seeds: RAG {prov['seeds']}; simulation {sim['provenance']['seeds']}",
              f"- learner params v{sim['provenance']['learner_params']['version']}", "",
              table(["role", "model", "family", "version"], [[r, m.get("name"), m.get("family"), m.get("version")] for r, m in prov["models"].items()]), ""]
    j = prov.get("judge")
    lines += ["- judge: " + ("**not configured**" if not j else f"`{j['model']}` (family {j['family']}); shares a family with: "
                              f"{j['shares_family_with'] or 'none'}"),
              "- prompts: " + ", ".join(f"`{n}.v{d['version']}` ({d['sha256'][:10]})" for n, d in prov["prompts"].items()), "",
              table(["threshold", "id", "value", "method", "model", "calibration set", "n"],
                    [[t["name"], t["id"], f(float(t["value"])), t["method"], t.get("model"), str(t.get("calibration_sha") or "")[:10],
                      t.get("n_samples")] for t in doc["thresholds"]]), "", METHOD,
              "## Test set", ""]
    dist, n_q = doc["dataset"]["category_distribution"], doc["dataset"]["n_questions"]
    cfg = res["config"]
    lines += [f"{n_q} questions from the `{rag['split']}` split, each run in {len(modes)} retrieval modes.", "",
              table(["category", "questions", "share"], [[t, n, f(n / n_q, 2)] for t, n in dist.items()]), "",
              f"Simulation: {cfg['n_students']} students (seeds {cfg['seeds'][0]}..{cfg['seeds'][-1]}, `{sim['split']}` seeds) x "
              f"{cfg['sessions']} sessions x {cfg['per_session']} questions, {len(res['policies'])} policies; bank of "
              f"{cfg['bank_questions']} mcq/numeric questions over {cfg['concepts']} concepts.", "",
              f"## RAG results (mode `{head}`, complete dataset, 95% CI)", "",
              table(["metric", "value [95% CI]"], [[k, fc(modes[head]["metrics"][k])] for k in METRICS]), "",
              "![RAG metrics](charts/rag_metrics.svg)", "", "## Retrieval ablation", "",
              table(["metric", *modes], [[k] + [fc(modes[m]["metrics"][k]) for m in modes] for k in METRICS if k not in REFUSAL]), "",
              "![Retrieval ablation](charts/retrieval_ablation.svg)", "", "## Off-material refusal", "",
              table(["metric", *modes], [[k] + [fc(modes[m]["metrics"][k]) for m in modes] for k in REFUSAL]), "",
              "![Refusal](charts/refusal.svg)", "", f"## Per-category results (mode `{head}`)", "",
              table(["category", "n", *CATEGORY_STATS], [[t, c["n"]] + [fc(c[k]) for k in CATEGORY_STATS]
                                                         for t, c in doc["rag_by_category"][head].items()]), "",
              "Other modes and the per-question rows: `rag_summary.csv`, `rag_question_results.csv`.", "",
              "## Personalization (simulated students, mean over students, 95% CI)", ""]
    pols = list(res["policies"])
    lines += [table(["metric", *pols], [[k] + [fc(res["policies"][p].get(k)) for p in pols] for k in SIM_KEYS]), ""]
    if any(res["policies"][p].get("gain_by_session") for p in pols):
        lines += ["Mastery gain by session:", "", table(["session", *pols], [
            [s + 1] + [fc(res["policies"][p]["gain_by_session"][s]["gain"]) for p in pols] for s in range(cfg["sessions"])]), ""]
    lines += ["Prediction AUC by session:", "", table(["session", *pols], [
        [s + 1] + [fc(res["policies"][p]["auc_by_session"][s]["auc"]) for p in pols] for s in range(cfg["sessions"])]), ""]
    if res["comparisons"]:
        keys = list(next(iter(res["comparisons"].values())))
        lines += ["Adaptive minus baseline, paired by student:", "",
                  table(["metric", *res["comparisons"]], [[k] + [fc(c[k]) for c in res["comparisons"].values()] for k in keys]), ""]
    if "adaptive" in res["policies"]:
        lines += ["Calibration of the predicted probability (adaptive):", "", table(["bin", "n", "mean p", "observed"], [
            [f"{c['lo']:.1f}-{c['hi']:.1f}", c["n"], f(c["mean_p"]), f(c["observed"])] for c in res["policies"]["adaptive"]["calibration_curve"]]), ""]
    lines += ["![Mastery gain](charts/mastery_gain.svg)", "", "![Repetition rate](charts/repetition_rate.svg)", "",
              "## Limitations", ""]
    limits = [f"`{c['name']}` failed: {c['detail']}." for c in integ["checks"] if not c["ok"]]
    limits += ["The RAGAS-style metrics are judge-model judgements with simplified definitions; a weak judge or one that shares a "
               "family with the generator or verifier lowers their reliability. Answer relevancy is a 0/1 judgement.",
               "Only the strict course-only answer path is measured; the enriched tutor chat is not covered.",
               "Per-category intervals rest on few questions and are wide; a category with no applicable question shows n/a.",
               "Simulated students follow an assumed response and learning model; the results say how the policies behave on that "
               "model, not how real students learn. Only mcq and numeric questions are simulated."]
    if not res.get("comparisons_fully_covered", True):
        limits.append("At least one policy served fewer questions than requested (bank exhaustion): "
                      + ", ".join(f"{p} {c['min_served']}..{c['max_served']} of {c['expected_per_student']}" for p, c in res["coverage"].items())
                      + ". The policy comparison is not a matched-practice comparison.")
    lines += [f"- {x}" for x in limits] + ["", "## Conclusions", ""]
    if not integ["final"]:
        lines += ["- **Not final.** The numbers show that the evaluation pipeline runs and what it reports; they support no claim "
                  "about answer quality, retrieval quality or the adaptive policy."]
    for k in ("faithfulness", "context_recall", "citation_recall_micro"):
        vals = {m: ci(modes[m]["metrics"][k]) for m in modes if modes[m]["metrics"][k]["value"] is not None}
        if vals:
            best = max(vals, key=lambda m: vals[m][0])
            others = [v[2] for m, v in vals.items() if m != best and v[2] is not None]
            clear = bool(others) and vals[best][1] is not None and vals[best][1] > max(others)
            lines.append(f"- {k}: highest point estimate in mode `{best}` ({fc(modes[best]['metrics'][k])}); "
                         + ("its interval lies above every other mode." if clear else "the intervals overlap, so the modes are not separated."))
    lines.append(f"- Refusal F1 in mode `{head}`: {fc(modes[head]['metrics']['refusal_f1'])}.")
    for name, c in res["comparisons"].items():
        for k in ("gain_per_session", "repetition_rate"):
            v, lo, hi, _ = ci(c[k])
            if v is not None and lo is not None:
                lines.append(f"- {name}, {k}: {fc(c[k])}; " + ("the interval contains 0: no evidence of a difference."
                                                                if lo <= 0 <= hi else "the interval excludes 0."))
    return "\n".join(lines) + "\n"


# --- writing ------------------------------------------------------------------------------------------------------------

def write(rag: dict, sim: dict, out_dir: Path) -> dict[str, Path]:
    """Write every report artifact into `out_dir`. Existing files are never replaced (FileExistsError)."""
    out_dir = Path(out_dir)
    integ = integrity(rag, sim)
    (out_dir / "charts").mkdir(parents=True, exist_ok=True)
    run_id = out_dir.resolve().name
    prov = provenance_row(run_id, integ, rag, sim)
    seeds = rag["provenance"]["seeds"]
    n_boot, seed = int(seeds.get("n_boot", 1000)), int(seeds.get("bootstrap", 0))
    categories = {m: by_category(d["records"], n_boot, seed) for m, d in rag["results"]["modes"].items()}
    records = next(iter(rag["results"]["modes"].values()))["records"]
    counts = Counter(r["type"] for r in records)
    doc = {"schema_version": common.SCHEMA_VERSION, "kind": "system_evaluation", "run_id": run_id,
           "created_at": datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"), "final": integ["final"], "final_label": integ["label"],
           "integrity": integ, "provenance": prov, "thresholds": thresholds_of(rag, sim),
           "dataset": {"split": rag["split"], "n_questions": len(records),
                       "category_distribution": {t: counts[t] for t in rag_eval.TYPES if counts[t]}},
           "rag_by_category": categories, "rag": rag, "simulate": sim}
    paths = {"json": out_dir / "system_evaluation.json", "markdown": out_dir / "system_evaluation.md",
             "rag_questions": out_dir / "rag_question_results.csv", "rag_summary": out_dir / "rag_summary.csv",
             "personalization": out_dir / "personalization_results.csv",
             **{f"chart_{name}": out_dir / "charts" / f"{name}.svg" for name in CHARTS}}
    doc["artifacts"] = {k: str(p.relative_to(out_dir)) for k, p in paths.items()}
    write_csv(paths["rag_questions"], question_rows(rag), prov)
    write_csv(paths["rag_summary"], summary_rows(rag, categories), prov)
    write_csv(paths["personalization"], personalization_rows(sim), prov)
    for name, svg in charts(rag, sim, prov).items():
        with open(paths[f"chart_{name}"], "x") as fh:
            fh.write(svg)
    with open(paths["markdown"], "x") as fh:
        fh.write(markdown(doc))
    with open(paths["json"], "x") as fh:
        fh.write(json.dumps(doc, indent=2, default=str) + "\n")
    return paths


# --- self-check -----------------------------------------------------------------------------------------------------------

def sample() -> tuple[dict, dict]:
    """Small deterministic payloads (dev questions, invented answers) shaped like rag_eval.run / simulate.run output.
    Provider 'fake': exercises the exports only, measures nothing."""
    by_type: dict[str, list] = {}
    for q in common.read_jsonl(common.GOLD / "dev" / "rag.jsonl"):
        by_type.setdefault(q["type"], []).append(q)
    questions = [q for t in rag_eval.TYPES for q in by_type.get(t, [])[:2]]
    modes = {}
    for mi, mode in enumerate(rag_eval.MODES):
        records = []
        for i, q in enumerate(questions):
            refused = q["type"] == "off_material" or (i + mi) % 9 == 8
            g = q["gold"][0] if q["gold"] else None
            cits = [] if refused or not g else [{"filename": g["source"], "page": g.get("page", 0) + ((i + mi) % 4 == 3),
                                                 "bbox": g.get("bbox"), "t_start": None, "t_end": None}]
            score = None if refused else ((i * 7 + mi * 3) % 5) / 4
            records.append({"id": q["id"], "type": q["type"], "question": q["question"], "refused": refused,
                            "refusal_reason": "insufficient" if refused else None, "sufficient": not refused, "top_rerank_score": 0.5,
                            "threshold_id": 1, "verification_level": 2, "n_claims": 0 if refused else 2,
                            "judge_supported": 0 if refused else 1 + (i % 2), "shipped_labelled": 0, "shipped_supported": 0,
                            "score": rag_eval.score_answer(cits, q["gold"]), "faithfulness": score, "answer_relevancy": None if refused else 1.0,
                            "context_precision": score if q["gold"] else None, "context_recall": score})
        modes[mode] = {"metrics": rag_eval.aggregate(records, 50, 0), "by_type": rag_eval.by_type(records, 50, 0), "records": records}
    manifest = json.loads((common.GOLD / "MANIFEST.json").read_text())["sha256"]
    prov = {"git": common.git_info(), "manifest_sha256": manifest, "provider": "fake",
            "models": {r: {"kind": "llm", "name": f"fake-{r}", "family": f"fake-{r}", "version": "1"}
                       for r in ("gen", "verify", "vlm", "judge", "embed", "rerank")},
            "prompts": {"answer": {"version": 1, "sha256": "0" * 64}, "judge_relevance": {"version": 1, "sha256": "1" * 64}},
            "thresholds": [{"id": 1, "name": "sufficiency", "value": 0.5, "method": "calibrated", "model": "fake-rerank",
                            "calibration_sha": "2" * 64, "n_samples": 51, "provisional": False}],
            "provisional_thresholds_in_use": [], "learner_params": {"version": 1, "sha256": None}, "seeds": {"bootstrap": 0, "n_boot": 50},
            "judge": {"model": "fake-judge", "family": "fake-judge", "shares_family_with": []}, "warnings": []}
    rag = {"split": "dev", "reportable": False, "status": common.status(prov, heldout=False), "provenance": prov,
           "results": {"modes": modes, "n_questions": len(questions), "threshold_ids": [1]}, "changed_after_heldout": []}
    sessions, per_session, seeds = 3, 5, list(simulate.DEV_SEEDS)[:6]
    results = {}
    for pi, policy in enumerate(simulate.POLICIES):
        results[policy] = []
        for seed in seeds:
            rng = np.random.default_rng([seed, pi])
            attempts = [{"session": s, "p": float(p), "y": int(rng.random() < p)} for s in range(sessions) for p in rng.uniform(0.2, 0.9, per_session)]
            level = float(rng.uniform(0.3, 0.5))
            snaps = []
            for s in range(sessions):
                gain = float(rng.uniform(0.0, 0.04))
                snaps.append({"session": s, "true_before": level, "true_after": level + gain, "m": [0.5, 0.6], "truth": [0.45, 0.7],
                              "covered": [True, bool(rng.random() < 0.9)]})
                level += gain / 2
            results[policy].append({"seed": seed, "policy": policy, "attempts": attempts, "snapshots": snaps, "repeats": int(rng.integers(0, 4 + 3 * pi)),
                                    "later_attempts": (sessions - 1) * per_session, "injected": [1], "reported": [1] if seed % 2 else [], "exposed": [1]})
    expected = sessions * per_session
    res = {"config": {"sessions": sessions, "per_session": per_session, "types": simulate.TYPES, "n_students": len(seeds),
                      "seeds": [seeds[0], seeds[-1]], "bank_questions": 40, "concepts": 10, "misconception_pool": 4},
           "policies": {p: simulate.policy_summary(results[p], sessions, 50, 0) for p in simulate.POLICIES},
           "comparisons": {f"adaptive_minus_{b}": {k: simulate.paired_difference(results["adaptive"], results[b], k, 50, 0)
                                                   for k in ("gain_per_session", "repetition_rate", "auc_p")} for b in ("random", "syllabus")},
           "coverage": {p: {"expected_per_student": expected, "min_served": expected, "max_served": expected, "students_short": 0}
                        for p in simulate.POLICIES}, "comparisons_fully_covered": True}
    sim_prov = {**prov, "seeds": {"students": [seeds[0], seeds[-1]], "split": "dev", "item": simulate.ITEM_SEED}}
    sim = {"split": "dev", "reportable": False, "status": common.status(sim_prov, heldout=False), "provenance": sim_prov, "results": res}
    return rag, sim


def self_check(out_dir: Path) -> dict[str, Path]:
    import xml.etree.ElementTree as ET
    rag, sim = sample()
    paths = write(rag, sim, out_dir)
    doc = json.loads(paths["json"].read_text())
    assert doc["final"] is False and doc["final_label"] == "FINAL: NO" and doc["provenance"]["git_commit"]
    assert {c["name"] for c in doc["integrity"]["checks"] if not c["ok"]} >= {"real_models", "complete_heldout_split"}
    md = paths["markdown"].read_text()
    assert md.startswith("# System evaluation - FINAL: NO") and all(f"charts/{c}.svg" in md for c in CHARTS)
    n_q, n_modes = doc["dataset"]["n_questions"], len(rag_eval.MODES)
    for key, n_rows in (("rag_questions", n_q * n_modes), ("rag_summary", None), ("personalization", None)):
        rows = list(csv.DictReader(open(paths[key], newline="")))
        assert rows and (n_rows is None or len(rows) == n_rows), key
        assert all(r["final"] == "FINAL: NO" and r["provider"] == "fake" and r["git_commit"] and r["dataset_sha256"] for r in rows), key
    summary = list(csv.DictReader(open(paths["rag_summary"], newline="")))
    assert {r["category"] for r in summary} == {"all", *doc["dataset"]["category_distribution"]} == {"all", *rag_eval.TYPES}
    assert {r["mode"] for r in summary} == set(rag_eval.MODES) and {r["metric"] for r in summary} >= set(METRICS)
    pers = list(csv.DictReader(open(paths["personalization"], newline="")))
    assert {r["policy"] for r in pers} >= set(simulate.POLICIES)
    assert {"mastery_gain", "repetition_rate", "prediction_auc", "observed_correct_rate"} <= {r["metric"] for r in pers}
    for c in CHARTS:
        assert ET.parse(paths[f"chart_{c}"]).getroot().tag.endswith("svg"), c
    try:                                                         # a second report never replaces the first
        write(rag, sim, out_dir)
        raise AssertionError("overwrote an existing report")
    except FileExistsError:
        pass
    # a real provider alone is not final: the bundled gold course is synthetic and its claim labels are constructed
    real = [{**p, "split": "heldout", "provenance": {**p["provenance"], "provider": "real"}} for p in (rag, sim)]
    failed = {c["name"] for c in integrity(*real)["checks"] if not c["ok"]}
    assert "real_models" not in failed and {"human_reviewed_labels", "real_course_data"} <= failed, failed
    try:                                                         # fake and real payloads are never combined
        integrity(real[0], sim)
        raise AssertionError("mixed providers accepted")
    except ReportRefused:
        pass
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rag_json", nargs="?", type=Path)
    ap.add_argument("simulate_json", nargs="?", type=Path)
    ap.add_argument("--output", type=Path, help="new run directory for the report")
    ap.add_argument("--self-check", action="store_true", help="write a FINAL: NO report from a small deterministic sample and verify it")
    args = ap.parse_args(argv)
    try:
        if args.self_check:
            paths = self_check(args.output or Path(tempfile.mkdtemp(prefix="system_evaluation_selfcheck_")))
        elif args.rag_json and args.simulate_json and args.output:
            paths = write(json.loads(args.rag_json.read_text()), json.loads(args.simulate_json.read_text()), args.output)
        else:
            ap.error("give rag_json, simulate_json and --output, or --self-check")
    except (ReportRefused, FileExistsError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    for p in paths.values():
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
