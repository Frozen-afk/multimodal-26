"""RAG evaluation: citation precision/recall, location accuracy (source, page/time, region), claim-support accuracy,
judge-scale support and RAGAS-style metrics (judge role), refusal, and taxonomy metrics, for each retrieval ablation
(vector | hybrid | rerank | full). SPEC §12.2.

    python eval/rag_eval.py --course-id N                  # heldout split, all four modes, real models from the environment
    python eval/rag_eval.py --course-id N --split dev      # dev iteration (results are marked not reportable)
    python eval/run_all.py --provider fake                 # the whole chain with deterministic stand-ins (PENDING results)

`--tune` is for iterating on the pipeline and is refused for the heldout split. Nothing here writes a threshold.
Location matching (SPEC §12.2): source = same file; page = same file and page (video: the cited [t_start, t_end] overlaps
[t_gold - 15, t_gold + 15]); region = page match and IoU(cited bbox, gold bbox) >= 0.3 (only where the gold has a bbox).
Claim and context metrics are simplified RAGAS-style definitions computed with the `judge` role (see docs/evaluation.md).
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import common
import numpy as np

MODES = ("vector", "hybrid", "rerank", "full")
TYPES = ("direct", "multi_source", "diagram", "prerequisite", "numerical", "ambiguous", "off_material")
IOU_MIN = 0.3
TIME_WINDOW = 15.0
LABELS = ("supported", "partial", "unsupported", "contradicted")


class EvalRefused(RuntimeError):
    pass


# --- location matching ------------------------------------------------------------------------------------------------

def iou(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def loc_match(cit: dict, gold: dict, level: str) -> bool | None:
    """Does citation `cit` (filename, page, bbox, t_start, t_end) match gold location `gold` at `level`?
    None = not defined (region level where the gold has no bbox)."""
    if level == "region" and "bbox" not in gold:
        return None
    if cit.get("filename") != gold["source"]:
        return False
    if level == "source":
        return True
    if "t" in gold:                                                   # video
        if cit.get("t_start") is None or cit.get("t_end") is None or level == "region":
            return False
        return cit["t_start"] <= gold["t"] + TIME_WINDOW and cit["t_end"] >= gold["t"] - TIME_WINDOW
    if cit.get("page") != gold.get("page"):
        return False
    if level == "page":
        return True
    return bool(cit.get("bbox")) and iou(cit["bbox"], gold["bbox"]) >= IOU_MIN


def score_answer(citations: list[dict], gold: list[dict]) -> dict:
    """Per-answer hit vectors at each level. `cit_hit[level][i]`: citation i matches some gold; `gold_hit[level][j]`: gold j
    is matched by some citation; `top1[level]`: the first citation matches some gold. Region entries cover only golds with a bbox."""
    out = {"n_cit": len(citations), "n_gold": len(gold), "cit_hit": {}, "gold_hit": {}, "top1": {}}
    for level in ("source", "page", "region"):
        relevant = [g for g in gold if level != "region" or "bbox" in g]
        out["cit_hit"][level] = [any(loc_match(c, g, level) for g in relevant) for c in citations]
        out["gold_hit"][level] = [any(loc_match(c, g, level) for c in citations) for g in relevant]
        out["top1"][level] = (any(loc_match(citations[0], g, level) for g in relevant) if citations else False) if relevant else None
    return out


# --- aggregates over per-answer records -----------------------------------------------------------------------------------

def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def citation_micro(records: list[dict], level: str = "page") -> dict:
    hits = sum(sum(r["score"]["cit_hit"][level]) for r in records)
    cited = sum(len(r["score"]["cit_hit"][level]) for r in records)
    matched = sum(sum(r["score"]["gold_hit"][level]) for r in records)
    gold = sum(len(r["score"]["gold_hit"][level]) for r in records)
    return {"precision": _ratio(hits, cited), "recall": _ratio(matched, gold)}


def citation_macro(records: list[dict], level: str = "page") -> dict:
    """Mean over answers with gold. No citations (a refusal) counts as precision 0 and recall 0: a missed answer."""
    rs = [r for r in records if r["score"]["gold_hit"][level]]
    if not rs:
        return {"precision": None, "recall": None}
    p = [(_ratio(sum(r["score"]["cit_hit"][level]), len(r["score"]["cit_hit"][level])) or 0.0) for r in rs]
    rec = [sum(r["score"]["gold_hit"][level]) / len(r["score"]["gold_hit"][level]) for r in rs]
    return {"precision": float(np.mean(p)), "recall": float(np.mean(rec))}


def top1_accuracy(records: list[dict], level: str) -> float | None:
    rs = [r["score"]["top1"][level] for r in records if r["score"]["top1"][level] is not None]
    return float(np.mean(rs)) if rs else None


def refusal_prf(records: list[dict]) -> dict:
    tp = sum(r["refused"] and r["type"] == "off_material" for r in records)
    fp = sum(r["refused"] and r["type"] != "off_material" for r in records)
    fn = sum(not r["refused"] and r["type"] == "off_material" for r in records)
    return common.prf(tp, fp, fn)


def _field(records: list[dict], key: str) -> float | None:
    vals = [r[key] for r in records if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


# stat functions over a list of records (used for point estimates and bootstrap CIs)
STATS = {
    "citation_precision_micro": lambda rs: citation_micro(rs)["precision"],
    "citation_recall_micro": lambda rs: citation_micro(rs)["recall"],
    "citation_precision_macro": lambda rs: citation_macro(rs)["precision"],
    "citation_recall_macro": lambda rs: citation_macro(rs)["recall"],
    "citation_precision_micro_region": lambda rs: citation_micro(rs, "region")["precision"],
    "citation_recall_micro_region": lambda rs: citation_micro(rs, "region")["recall"],
    "location_accuracy_source": lambda rs: top1_accuracy(rs, "source"),
    "location_accuracy_page": lambda rs: top1_accuracy(rs, "page"),
    "location_accuracy_region": lambda rs: top1_accuracy(rs, "region"),
    "refusal_precision": lambda rs: refusal_prf(rs)["precision"],
    "refusal_recall": lambda rs: refusal_prf(rs)["recall"],
    "refusal_f1": lambda rs: refusal_prf(rs)["f1"],
    "faithfulness": lambda rs: _field(rs, "faithfulness"),
    "answer_relevancy": lambda rs: _field(rs, "answer_relevancy"),
    "context_precision": lambda rs: _field(rs, "context_precision"),
    "context_recall": lambda rs: _field(rs, "context_recall"),
    "judge_support_rate": lambda rs: _ratio(sum(r["judge_supported"] for r in rs), sum(r["n_claims"] for r in rs)),
    "shipped_claim_support_rate": lambda rs: _ratio(sum(r["shipped_supported"] for r in rs), sum(r["shipped_labelled"] for r in rs)),
    "shipped_claims_labelled_share": lambda rs: _ratio(sum(r["shipped_labelled"] for r in rs), sum(r["n_claims"] for r in rs)),
}


def aggregate(records: list[dict], n_boot: int, seed: int) -> dict:
    out = {name: common.with_ci(records, fn, n_boot, seed) for name, fn in STATS.items()}
    out["answered"] = sum(not r["refused"] for r in records)
    out["n_questions"] = len(records)
    return out


def by_type(records: list[dict], n_boot: int, seed: int) -> dict:
    keys = ("citation_precision_micro", "citation_recall_micro", "location_accuracy_page", "faithfulness")
    out = {}
    for t in TYPES:
        rs = [r for r in records if r["type"] == t]
        if rs:
            out[t] = {"n": len(rs), "refusal_rate": sum(r["refused"] for r in rs) / len(rs),
                      **{k: common.with_ci(rs, STATS[k], n_boot, seed) for k in keys}}
    return out


# --- claims ---------------------------------------------------------------------------------------------------------------

def norm_claim(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def units_at(conn, course_id: int, location: dict) -> list[int]:
    """Source-origin units of the cited file and page (or the video segment containing t): what a human labeller saw."""
    if "page" in location:
        rows = conn.execute(
            """SELECT c.id FROM content_units c JOIN sources s ON s.id = c.source_id
               WHERE c.course_id = %s AND s.filename = %s AND c.page = %s AND c.origin = 'source' AND c.retired_at IS NULL
               ORDER BY c.id""", (course_id, location["source"], location["page"])).fetchall()
    else:
        rows = conn.execute(
            """SELECT c.id FROM content_units c JOIN sources s ON s.id = c.source_id
               WHERE c.course_id = %s AND s.filename = %s AND c.origin = 'source' AND c.retired_at IS NULL
                     AND c.t_start <= %s AND c.t_end >= %s ORDER BY c.id""",
            (course_id, location["source"], location["t"], location["t"])).fetchall()
    return [r["id"] for r in rows]


def label_claims(models, settings, claims: list[tuple[str, list[int]]], texts: dict[int, str], role: str) -> list[str]:
    """Verdicts of the verifier (role='verify', the system's own check) or the judge for (claim, cited unit ids) pairs.
    Uses grounding.verify_batch, so the system check and the judge run the same prompt and the same fail-closed rules."""
    from app.grounding import Judged, verify_batch
    batch = max(1, settings.claim_verify_batch_size)
    judged = [Judged(i, t, "source", list(ids)) for i, (t, ids) in enumerate(claims)]
    for i in range(0, len(judged), batch):
        chunk = judged[i:i + batch]
        live = [j for j in chunk if j.cited]
        for j in chunk:
            if not j.cited:
                j.verdict = "unsupported"          # nothing to check the claim against
        if live:
            verify_batch(models, live, texts, role)
    return [j.verdict or "unsupported" for j in judged]


def claim_support(pool, models, settings, course_id: int, labelled: list[dict], judge: bool) -> dict:
    """The system's claim verdicts against the labels of claims.jsonl (cited locations resolved to units)."""
    with pool.connection() as conn:
        items, texts = [], {}
        for r in labelled:
            ids = sorted({u for loc in r["cited_locations"] for u in units_at(conn, course_id, loc)})
            texts.update({x["id"]: x["text"] for x in conn.execute(
                "SELECT id, text FROM content_units WHERE id = ANY(%s)", (ids,))})
            items.append((r["claim"], ids))
    human = [r["label"] for r in labelled]
    system = label_claims(models, settings, items, texts, "verify")
    truth = [h == "supported" for h in human]
    pred = [s == "supported" for s in system]
    tp = sum(t and p for t, p in zip(truth, pred, strict=True))
    fp = sum(p and not t for t, p in zip(truth, pred, strict=True))
    fn = sum(t and not p for t, p in zip(truth, pred, strict=True))
    out = {"n": len(labelled), "label_counts": dict(Counter(human)),
           "accuracy": common.with_ci(list(zip(truth, pred, strict=True)), lambda xs: float(np.mean([a == b for a, b in xs]))),
           "supported": common.prf(tp, fp, fn), "confusion": dict(Counter(f"{h}->{s}" for h, s in zip(human, system, strict=True)))}
    if judge:
        jl = label_claims(models, settings, items, texts, "judge")
        out["judge_agreement"] = {"kappa_4class": common.cohen_kappa(human, jl),
                                  "kappa_supported_vs_rest": common.cohen_kappa([h == "supported" for h in human],
                                                                                  [j == "supported" for j in jl]),
                                  "accuracy_supported_vs_rest": float(np.mean([(h == "supported") == (j == "supported")
                                                                                for h, j in zip(human, jl, strict=True)]))}
    return out


# --- one question -----------------------------------------------------------------------------------------------------

def judge_relevance(models, items: list[tuple[str, str]]) -> list[bool]:
    from app.models import RelevanceVerdicts
    if not items:
        return []
    shown = "\n\n".join(f"Item idx {i}:\nQuestion: {q}\nText: {t}" for i, (q, t) in enumerate(items))
    done = models.complete("judge", "judge_relevance", {"items": shown}, RelevanceVerdicts, fresh=True)
    got = {v.idx: v.relevant for v in done.output.verdicts}
    return [got.get(i, False) for i in range(len(items))]        # a missing verdict counts as not relevant


def ragas(models, settings, q: dict, ans, retrieval, *, precision_without_gold: bool = False) -> dict:
    """Simplified RAGAS (judge role). faithfulness: share of shown claims the judge finds supported by the whole retrieved
    context; answer relevancy: does the answer address the question (0/1); context precision: average precision over the
    ranked retrieved units by judged relevance; context recall: share of reference-answer sentences the judge finds supported
    by the retrieved context. `precision_without_gold` (live diagnostic reports only) ranks the retrieved units of a
    question that has no gold location; the dataset evaluation never sets it."""
    texts, ids = retrieval.texts, [u.unit_id for u in retrieval.units]
    out = {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "context_recall": None}
    shown = [c for c in (ans.claims if not ans.refused else []) if c.kind == "source"]
    if shown:
        verdicts = label_claims(models, settings, [(c.text, ids) for c in shown], texts, "judge")
        out["faithfulness"] = sum(v == "supported" for v in verdicts) / len(verdicts)
        out["answer_relevancy"] = float(judge_relevance(models, [(q["question"], " ".join(c.text for c in shown))])[0])
    if (q["gold"] or precision_without_gold) and ids:
        rel = judge_relevance(models, [(q["question"], texts[u]) for u in ids])
        hits, ap = 0, 0.0
        for k, r in enumerate(rel, 1):
            if r:
                hits += 1
                ap += hits / k
        out["context_precision"] = ap / hits if hits else 0.0
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", q.get("reference_answer", "").strip()) if s]
    if sentences and ids:
        verdicts = label_claims(models, settings, [(s, ids) for s in sentences], texts, "judge")
        out["context_recall"] = sum(v == "supported" for v in verdicts) / len(verdicts)
    return out


def run_question(pool, models, settings, course_id: int, q: dict, mode: str, labels: dict[str, str], judge: bool) -> dict:
    from app import grounding, retrieval
    with pool.connection() as conn:
        ret = retrieval.search(conn, models, settings, q["question"], course_id, mode=mode)
        ans = grounding.answer(conn, models, settings, q["question"], ret)
        conn.commit()
        thr = conn.execute("SELECT sufficiency_threshold_id AS t FROM retrievals WHERE id = %s", (ret.id,)).fetchone()["t"]
    cits = [c.model_dump() for c in ans.citations]
    shown = [c for c in ans.claims if c.kind == "source"]
    rec = {"id": q["id"], "retrieval_id": ret.id, "answer_id": ans.answer_id,
           "type": q["type"], "question": q["question"], "refused": ans.refused,
           "refusal_reason": ans.refusal_reason, "sufficient": ret.sufficient, "top_rerank_score": ret.top_rerank_score,
           "threshold_id": thr, "verification_level": int(ans.verification_level),
           "citations": [{k: c.get(k) for k in ("unit_id", "filename", "page", "bbox", "t_start", "t_end", "modality")} for c in cits],
           "claims": [{"text": c.text, "citation_ids": c.citation_ids} for c in shown],
           "n_claims": len(shown), "score": score_answer(cits, q["gold"]),
           "judge_supported": 0, "shipped_labelled": 0, "shipped_supported": 0}
    matched = [labels.get(norm_claim(c.text)) for c in shown]
    rec["shipped_labelled"] = sum(m is not None for m in matched)
    rec["shipped_supported"] = sum(m == "supported" for m in matched)
    if judge:
        rec.update(ragas(models, settings, q, ans, ret))
        if shown:
            verdicts = label_claims(models, settings, [(c.text, c.citation_ids) for c in shown], ret.texts, "judge")
            rec["judge_supported"] = sum(v == "supported" for v in verdicts)
    return rec


# --- taxonomy metrics -------------------------------------------------------------------------------------------------

def pair_f1(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(t and p for t, p in pairs)
    fp = sum(p and not t for t, p in pairs)
    fn = sum(t and not p for t, p in pairs)
    return {**common.prf(tp, fp, fn), "n": len(pairs)}


def taxonomy_metrics(pool, models, settings, course_id: int, *, heldout_dir: Path | None = None) -> dict:
    """Heldout taxonomy numbers: synonym pair F1 of the real clustering, tag-match precision/recall at the calibrated
    threshold, prerequisite-edge precision/recall against prereqs.jsonl and against the gold corpus' own prerequisite
    table (the built graph), untagged / needs-review fractions and the size warnings."""
    from app import retrieval, taxonomy, taxonomy_api
    from calibrate import cos, verdicts_for
    heldout = heldout_dir or (common.GOLD / "heldout")
    gold = common.gold_build()
    syn = common.read_jsonl(heldout / "synonyms.jsonl")
    pairs = [r for r in syn if r["kind"] == "pair"]
    matches = [r for r in syn if r["kind"] == "match"]
    prereqs = common.read_jsonl(heldout / "prereqs.jsonl")
    with pool.connection() as conn:
        embed_id, verify_id = models.model_id("embed"), models.model_id("verify")
        cluster_t = retrieval.get_threshold(conn, settings, "cluster_distance", embed_id)
        tag_t = retrieval.get_threshold(conn, settings, "tag_min_cosine", embed_id)
        edge_t = retrieval.get_threshold(conn, settings, "edge_confidence", verify_id)
        conn.commit()
    texts = sorted({t for r in pairs for t in (r["a"], r["b"])})
    vec = np.array(models.embed(texts))
    label = dict(zip(texts, taxonomy.cluster(vec, float(cluster_t["value"])), strict=True))
    syn_f1 = pair_f1([(bool(r["same"]), label[r["a"]] == label[r["b"]]) for r in pairs])
    vc, vk = models.embed([r["candidate"] for r in matches]), models.embed([r["canonical"] for r in matches])
    tag = pair_f1([(bool(r["match"]), cos(x, y) >= float(tag_t["value"])) for x, y, r in zip(vc, vk, matches, strict=True)])

    def verify(text):
        from app.models import EdgeVerdicts
        v = models.complete("verify", "verify_prereqs", {"candidates": text}, EdgeVerdicts, fresh=True).output.verdicts
        return (v[0].relation, v[0].confidence) if v else ("none", 0.0)
    preds = verdicts_for(prereqs, verify)
    tp = fp = fn = 0
    for (rel, conf), r in zip(preds, prereqs, strict=True):
        accepted = rel != "none" and conf >= float(edge_t["value"])
        hit = accepted and rel == r["label"]
        tp += hit
        fp += accepted and not hit
        fn += r["label"] != "none" and not hit
    with pool.connection() as conn:
        out = taxonomy_api.taxonomy_out(conn, course_id)
        edges = {(r["a"], r["b"]) for r in conn.execute(
            """SELECT sc.name AS a, dc.name AS b FROM concept_edges e JOIN concepts sc ON sc.id = e.src
               JOIN concepts dc ON dc.id = e.dst JOIN courses c ON c.active_taxonomy_version_id = e.taxonomy_version_id
               WHERE c.id = %s AND e.status = 'accepted'""", (course_id,)).fetchall()}
    truth = {(t[6], t[0]) for t in gold.TOPICS if t[6]}
    s = out.stats
    return {
        "thresholds": {"cluster_distance": cluster_t["id"], "tag_min_cosine": tag_t["id"], "edge_confidence": edge_t["id"]},
        "synonym_pairs_clustering": syn_f1, "tag_matches": tag,
        "prereq_pairs": {**common.prf(tp, fp, fn), "n": len(prereqs)},
        "course_graph_edges": {**common.prf(len(edges & truth), len(edges - truth), len(truth - edges)),
                               "accepted": len(edges), "gold": len(truth)},
        "units": s.units, "untagged_fraction": s.untagged / s.units if s.units else None,
        "needs_review_fraction": s.needs_review / s.units if s.units else None,
        "concepts": s.concepts, "topics": s.topics, "warnings": list(out.warnings),
    }


# --- driver ---------------------------------------------------------------------------------------------------------------

def evaluate(pool, models, settings, course_id: int, *, split: str = "heldout", modes=MODES, judge: bool = True,
             n_boot: int = 1000, seed: int = 0, limit: int | None = None) -> dict:
    """Run every mode over the split's questions. Returns the metrics payload (no provenance)."""
    if split not in ("dev", "heldout"):
        raise EvalRefused(f"rag_eval runs on dev or heldout only, not {split!r} (calibration data belongs to calibrate.py)")
    common.check_gold()
    questions = common.read_jsonl(common.GOLD / split / "rag.jsonl")[:limit]
    claims_path = common.GOLD / "heldout" / "claims.jsonl"
    labelled = common.read_jsonl(claims_path) if split == "heldout" and claims_path.exists() else []
    labels = {norm_claim(r["claim"]): r["label"] for r in labelled}
    result = {"modes": {}, "n_questions": len(questions)}
    thr_ids: set[int] = set()
    for mode in modes:
        records = [run_question(pool, models, settings, course_id, q, mode, labels, judge) for q in questions]
        thr_ids |= {r["threshold_id"] for r in records if r["threshold_id"]}
        result["modes"][mode] = {"metrics": aggregate(records, n_boot, seed), "by_type": by_type(records, n_boot, seed),
                                 "records": records}
    result["threshold_ids"] = sorted(thr_ids)
    if labelled:
        result["claim_support"] = claim_support(pool, models, settings, course_id, labelled, judge)
    if split == "heldout":
        result["taxonomy"] = taxonomy_metrics(pool, models, settings, course_id)
    return result


def markdown(payload: dict) -> str:
    st, res = payload["status"], payload["results"]
    prov = payload["provenance"]
    lines = [f"# RAG evaluation ({payload['split']}) - {st['status']}", "", common.banner(st).rstrip(), ""]
    lines += [f"- commit `{prov['git']['commit']}`{' (dirty tree)' if prov['git']['dirty'] else ''}; provider `{prov['provider']}`; "
              f"seeds {prov['seeds']}; questions {res['n_questions']}",
              "- models: " + ", ".join(f"{r}={m['name']} ({m['family']})" for r, m in prov["models"].items()),
              "- thresholds: " + ", ".join(f"{t['name']}#{t['id']}={t['value']:.3f} ({t['method']})" for t in prov["thresholds"]),
              f"- judge `{prov['judge']['model']}` ({prov['judge']['family']}); shares a family with: "
              f"{prov['judge']['shares_family_with'] or 'none'}",
              f"- manifest: {len(prov['manifest_sha256'])} files hashed; prompts pinned: {len(prov['prompts'])}", ""]
    if payload.get("changed_after_heldout"):
        lines += ["> **Note:** earlier heldout results exist from a different commit "
                  f"({payload['changed_after_heldout']}); the pipeline changed after heldout numbers were seen.", ""]
    modes = list(res["modes"])
    rows = lambda keys: [[k] + [common.fmt_ci(res["modes"][m]["metrics"][k]) for m in modes] for k in keys]   # noqa: E731
    lines += ["## Retrieval ablations (95% bootstrap CI)", "",
              common.md_table(["metric", *modes], rows([
                  "citation_precision_micro", "citation_recall_micro", "citation_precision_macro", "citation_recall_macro",
                  "citation_precision_micro_region", "citation_recall_micro_region", "location_accuracy_source",
                  "location_accuracy_page", "location_accuracy_region", "refusal_precision", "refusal_recall", "refusal_f1"])), "",
              "## Claims and RAGAS-style metrics (judge role)", "",
              common.md_table(["metric", *modes], rows([
                  "faithfulness", "answer_relevancy", "context_precision", "context_recall", "judge_support_rate",
                  "shipped_claim_support_rate", "shipped_claims_labelled_share"])), ""]
    for m in modes:
        bt = res["modes"][m]["by_type"]
        lines += [f"### Per type, mode `{m}`", "", common.md_table(
            ["type", "n", "refusal rate", "cit. precision", "cit. recall", "page accuracy"],
            [[t, d["n"], common.fmt(d["refusal_rate"]), common.fmt_ci(d["citation_precision_micro"]),
              common.fmt_ci(d["citation_recall_micro"]), common.fmt_ci(d["location_accuracy_page"])] for t, d in bt.items()]), ""]
    cs = res.get("claim_support")
    if cs:
        lines += ["## Claim-support accuracy (claims.jsonl)", "",
                  f"- labels: {cs['label_counts']} (n={cs['n']}; labels are constructed, see docs/evaluation.md)",
                  f"- system verdict accuracy {common.fmt_ci(cs['accuracy'])}; supported precision {common.fmt(cs['supported']['precision'])}, "
                  f"recall {common.fmt(cs['supported']['recall'])}"]
        if "judge_agreement" in cs:
            ja = cs["judge_agreement"]
            lines.append(f"- judge vs labels: kappa (4 classes) {common.fmt(ja['kappa_4class'])}, kappa (supported vs rest) "
                         f"{common.fmt(ja['kappa_supported_vs_rest'])}")
        lines.append("")
    tx = res.get("taxonomy")
    if tx:
        f = common.fmt
        lines += ["## Taxonomy (heldout)", "", common.md_table(["metric", "precision", "recall", "f1", "n"], [
            ["synonym pairs (clustering)", f(tx["synonym_pairs_clustering"]["precision"]), f(tx["synonym_pairs_clustering"]["recall"]),
             f(tx["synonym_pairs_clustering"]["f1"]), tx["synonym_pairs_clustering"]["n"]],
            ["tag matches", f(tx["tag_matches"]["precision"]), f(tx["tag_matches"]["recall"]), f(tx["tag_matches"]["f1"]), tx["tag_matches"]["n"]],
            ["prerequisite pairs (prereqs.jsonl)", f(tx["prereq_pairs"]["precision"]), f(tx["prereq_pairs"]["recall"]),
             f(tx["prereq_pairs"]["f1"]), tx["prereq_pairs"]["n"]],
            ["course graph edges vs gold table", f(tx["course_graph_edges"]["precision"]), f(tx["course_graph_edges"]["recall"]),
             f(tx["course_graph_edges"]["f1"]), tx["course_graph_edges"]["gold"]]]), "",
            f"- untagged {f(tx['untagged_fraction'])}, needs review {f(tx['needs_review_fraction'])} of {tx['units']} units; "
            f"{tx['concepts']} concepts, {tx['topics']} topics", f"- size warnings: {tx['warnings'] or 'none'}", ""]
    return "\n".join(lines)


def run(pool, models, settings, course_id: int, *, provider: str, split: str = "heldout", out_dir: Path = common.RESULTS,
        n_boot: int = 1000, seed: int = 0, limit: int | None = None, allow_provisional: bool = False, judge: bool = True,
        modes=MODES) -> tuple[dict, Path, Path]:
    if judge and settings.judge is None:
        raise EvalRefused("no judge model configured (JUDGE__*): judge-based evaluation stays PENDING until an independent "
                          "judge model or endpoint is chosen (NEEDED.md, judge section)")
    results = evaluate(pool, models, settings, course_id, split=split, modes=modes, judge=judge, n_boot=n_boot, seed=seed, limit=limit)
    with pool.connection() as conn:
        prov = common.provenance(conn, settings, provider=provider, seeds={"bootstrap": seed, "n_boot": n_boot},
                                 threshold_ids=results["threshold_ids"] + list(results.get("taxonomy", {}).get("thresholds", {}).values()))
    st = common.status(prov, heldout=split == "heldout")
    if prov["provisional_thresholds_in_use"] and split == "heldout" and not allow_provisional:
        raise EvalRefused(f"provisional thresholds in use {prov['provisional_thresholds_in_use']}: calibrate them "
                          "(eval/calibrate.py) or pass --allow-provisional to write a result marked PENDING")
    prior = common.prior_heldout(out_dir, "rag") if split == "heldout" else []
    changed = [p["commit"] for p in prior if p["commit"] != prov["git"]["commit"]]
    payload = {"split": split, "reportable": split == "heldout", "status": st, "provenance": prov, "results": results,
               "prior_heldout_reports": prior, "changed_after_heldout": sorted(set(changed))}
    jpath, mpath = common.write_results("rag", payload, markdown(payload), out_dir)
    return payload, jpath, mpath


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--course-id", type=int, required=True)
    ap.add_argument("--split", choices=["dev", "heldout", "calibration"], default="heldout")
    ap.add_argument("--tune", action="store_true", help="iterate on the pipeline; refused for heldout")
    ap.add_argument("--out", type=Path, default=common.RESULTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-provisional", action="store_true")
    args = ap.parse_args(argv)
    if args.tune and args.split != "dev":
        print(f"refused: --tune is only for the dev split, not {args.split!r}", file=sys.stderr)
        return 2
    if args.split == "calibration":
        print("refused: calibration data is used only by eval/calibrate.py", file=sys.stderr)
        return 2
    from app import db
    from app.config import Settings
    from app.llm import Models
    settings = Settings()
    db.migrate(settings.database_url)
    pool = db.open_pool(settings.database_url)
    try:
        payload, jpath, mpath = run(pool, Models(settings, pool), settings, args.course_id, provider="real", split=args.split,
                                    out_dir=args.out, n_boot=args.n_boot, seed=args.seed, limit=args.limit,
                                    allow_provisional=args.allow_provisional)
    except EvalRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    finally:
        db.close_pool()
    print(f"{payload['status']['status']}: {jpath}\n{mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
