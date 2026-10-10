"""Simulated students (3PL ground truth that differs from the system's model) across sessions; adaptive vs random vs
syllabus-order policies on the real concept graph and question bank of a course. SPEC §12.3.

    python eval/simulate.py --course-id N                 # heldout seeds 10000..10029, 5 sessions x 15 questions
    python eval/simulate.py --course-id N --dev           # dev seeds (0..): for tuning learner params and the policy
    python eval/run_all.py --provider fake                # whole chain with deterministic stand-ins (PENDING results)

No HTTP and no LLM judgement: `selection` (adaptive), the question bank (random / syllabus), `grading.grade_attempt` and
`learner` run for real; only the student's answers are simulated. Short-answer questions need an LLM marker, so every
policy draws from the mcq and numeric questions of the bank.

Student (hidden truth): ability a_c ~ N(mu_c, 1) per concept, where mu_c is the student level capped at the mean of its
prerequisites + 0.5; learning rate eta ~ U(0.05, 0.25); forgetting half-life ~ U(2, 10) days (applied to what was learned,
a_c = a0_c + (a_c - a0_c) * 2^(-days/H)); 0-3 injected misconceptions. Response: P = g + (1 - g) * sigmoid(1.7 * alpha * (a - b_true)),
g = 0.25 for mcq and 0 otherwise, alpha ~ U(0.7, 1.5) and b_true = initial b + N(0, 0.5) per item, then slip 0.1 (P * 0.9).
A wrong mcq answer picks the distractor of an injected misconception with probability 0.7 when the question has one. After
each item a_c += eta * (1 - P) * w_c. Between sessions 1-3 days pass.
"""

import argparse
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import common
import numpy as np

POLICIES = ("adaptive", "random", "syllabus")
TYPES = ["mcq", "numeric"]
HELDOUT_SEEDS = range(10000, 11000)
DEV_SEEDS = range(0, 1000)
GUESS = {"mcq": 0.25, "numeric": 0.0}
SLIP = 0.1
P_MISCONCEPTION = 0.7
ITEM_SEED = 4242
T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
CURVE_BINS = 10


class SimulationRefused(RuntimeError):
    pass


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


# --- metrics (pure) ---------------------------------------------------------------------------------------------------

def rmse(pred: list[float], truth: list[float]) -> float | None:
    if not pred:
        return None
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(truth)) ** 2)))


def auc(p: list[float], y: list[int]) -> float | None:
    """Mann-Whitney AUC with average ranks for ties. None when one class is missing."""
    y = np.asarray(y)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = np.asarray(p)[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration_curve(p: list[float], y: list[int], bins: int = CURVE_BINS) -> list[dict]:
    p, y = np.asarray(p), np.asarray(y)
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = (p >= lo) & ((p < hi) if b < bins - 1 else (p <= hi))
        out.append({"lo": lo, "hi": hi, "n": int(sel.sum()), "mean_p": float(p[sel].mean()) if sel.any() else None,
                    "observed": float(y[sel].mean()) if sel.any() else None})
    return out


# --- hidden student ---------------------------------------------------------------------------------------------------

@dataclass
class Profile:
    seed: int
    a0: dict[int, float]
    eta: float
    half_life: float
    misconceptions: set[int]
    days: list[int]                      # days before each session after the first
    a: dict[int, float] = field(default_factory=dict)


def sample_profile(seed: int, concepts: list[int], prereqs: dict[int, list[int]], misconception_pool: list[int],
                   sessions: int) -> Profile:
    """Same seed, same student, whatever the policy. Concepts are processed in id order; a prerequisite's mean is its
    level mu (not its sampled ability), so the cap follows the graph without depending on sampling order."""
    rng = np.random.default_rng([seed, 0])
    level = float(rng.normal(0.0, 0.5))
    mu: dict[int, float] = {}

    def mean_of(c: int, seen=()) -> float:
        if c not in mu:
            pre = [p for p in prereqs.get(c, []) if p in concepts and p not in seen]
            mu[c] = level if not pre else min(level, float(np.mean([mean_of(p, (*seen, c)) for p in pre])) + 0.5)
        return mu[c]
    a0 = {c: float(rng.normal(mean_of(c), 1.0)) for c in concepts}
    k = int(rng.integers(0, 4))
    pool = sorted(misconception_pool)
    chosen = {int(m) for m in rng.choice(pool, size=min(k, len(pool)), replace=False)} if pool and k else set()
    return Profile(seed, a0, float(rng.uniform(0.05, 0.25)), float(rng.uniform(2, 10)), chosen,
                   [int(d) for d in rng.integers(1, 4, size=max(sessions - 1, 0))], dict(a0))


def item_truth(qid: int, b0: float) -> tuple[float, float]:
    """(alpha, b_true) of a question: a property of the item, identical for every student and policy."""
    rng = np.random.default_rng([ITEM_SEED, qid])
    return float(rng.uniform(0.7, 1.5)), b0 + float(rng.normal(0.0, 0.5))


def p_correct(prof: Profile, weights: dict[int, float], qtype: str, qid: int, b0: float) -> float:
    total = sum(weights.values())
    a = sum(w / total * prof.a[c] for c, w in weights.items())
    alpha, b_true = item_truth(qid, b0)
    g = GUESS[qtype]
    return float((g + (1 - g) * sigmoid(1.7 * alpha * (a - b_true))) * (1 - SLIP))


def learn(prof: Profile, weights: dict[int, float], p: float) -> None:
    total = sum(weights.values())
    for c, w in weights.items():
        prof.a[c] += prof.eta * (1 - p) * w / total


def forget(prof: Profile, days: float) -> None:
    f = 2.0 ** (-days / prof.half_life)
    for c in prof.a:
        prof.a[c] = prof.a0[c] + (prof.a[c] - prof.a0[c]) * f


# --- the course ---------------------------------------------------------------------------------------------------------

@dataclass
class Bank:
    questions: dict[int, dict]           # id -> {type, options, numeric_spec, stem, difficulty, b0, weights, order}
    misconception_pool: list[int]


def load_bank(conn, settings, course_id: int, version_id: int) -> Bank:
    from app.assessment import bank, selection
    graph = selection.load_graph(conn, version_id)
    rows = conn.execute(
        f"""SELECT q.id, q.type, q.stem, q.options, q.numeric_spec, q.difficulty_label, q.b
            FROM questions q JOIN verifications v ON v.id = q.verification_id
            WHERE q.course_id = %(course)s AND q.taxonomy_version_id = %(ver)s AND q.type = ANY(%(types)s) AND {bank.servable_sql()}
            ORDER BY q.id""", {"course": course_id, "ver": version_id, "types": TYPES, "min_level": int(settings.verify_min_level)}).fetchall()
    weights = selection._question_weights(conn, [r["id"] for r in rows], version_id)
    qs, pool = {}, set()
    for r in rows:
        w = weights.get(r["id"])
        if not w:
            continue
        main = max(w, key=lambda c: (w[c], -c))
        qs[r["id"]] = {**r, "b0": r["b"], "weights": w, "order": (graph.concepts[main]["syllabus_order"], main)}
        for o in r["options"] or []:
            if o.get("misconception_id"):
                pool.add(o["misconception_id"])
    return Bank(qs, sorted(pool))


def snapshot_items(conn, ids: list[int]) -> list[tuple]:
    return [(r["b"], r["b_var"], r["b_n"], r["id"]) for r in conn.execute(
        "SELECT id, b, b_var, b_n FROM questions WHERE id = ANY(%s)", (ids,))]


def restore_items(conn, snap: list[tuple]) -> None:
    for b, bv, bn, qid in snap:
        conn.execute("UPDATE questions SET b = %s, b_var = %s, b_n = %s WHERE id = %s", (b, bv, bn, qid))


# --- choosing questions (random and syllabus baselines) ---------------------------------------------------------------

def pick_random(bank: Bank, n: int, rng: np.random.Generator) -> list[int]:
    ids = sorted(bank.questions)
    return [int(ids[i]) for i in rng.integers(0, len(ids), n)]


def pick_syllabus(bank: Bank, n: int, session: int, sessions: int, pointers: dict[str, int]) -> list[int]:
    """Syllabus order, fixed difficulty ramp: the first third of the sessions use easy questions, the next third medium,
    the rest hard; within a difficulty the student walks the syllabus (concept order) and wraps around at the end."""
    from app.assessment.bank import DIFFICULTIES
    label = DIFFICULTIES[min(session * len(DIFFICULTIES) // max(sessions, 1), len(DIFFICULTIES) - 1)]
    pool = sorted((q for q, d in bank.questions.items() if d["difficulty_label"] == label), key=lambda q: (bank.questions[q]["order"], q))
    pool = pool or sorted(bank.questions, key=lambda q: (bank.questions[q]["order"], q))
    start = pointers.get(label, 0)
    pointers[label] = start + n
    return [pool[(start + i) % len(pool)] for i in range(n)]


# --- one student under one policy -------------------------------------------------------------------------------------

def run_student(pool, models, settings, course: dict, bank: Bank, graph, prof: Profile, policy: str, *, sessions: int,
                per_session: int) -> dict:
    import random as pyrandom

    from app import learner
    from app.assessment import grading, numeric, report, selection
    from app.models import AttemptIn
    params_version = settings.learner_params_version
    concepts = [c for c, r in graph.concepts.items() if r["kind"] == "concept"]
    rng = np.random.default_rng([prof.seed, 1])                         # response noise
    pick_rng = np.random.default_rng([prof.seed, 2])                    # random-policy draws
    num_rng = pyrandom.Random(prof.seed)
    solver_cache: dict[tuple, float] = {}
    attempts, snapshots, seen_misc, shown_misc = [], [], set(), set()
    pointers: dict[str, int] = {}
    now = T0
    with pool.connection() as conn:
        params = learner.load_params(conn, params_version)
        sid = conn.execute("INSERT INTO students (name) VALUES (%s) RETURNING id", (f"sim:{policy}:{prof.seed}",)).fetchone()["id"]
        conn.commit()
        for s in range(sessions):
            if s:
                days = prof.days[s - 1]
                now = now + timedelta(days=days)
                forget(prof, days)
            before = float(np.mean([sigmoid(prof.a[c]) for c in concepts]))
            if policy == "adaptive":
                try:
                    aid, attempt_ids = selection.create_assessment(conn, models, settings, sid, course["id"], "quiz", {}, per_session,
                                                                   types=TYPES, now=now)
                except selection.SelectionError:
                    break
            else:
                qids = pick_random(bank, per_session, pick_rng) if policy == "random" else \
                    pick_syllabus(bank, per_session, s, sessions, pointers)
                from psycopg.types.json import Jsonb
                aid = conn.execute(
                    """INSERT INTO assessments (student_id, course_id, taxonomy_version_id, kind, scope, selection_params)
                       VALUES (%s, %s, %s, 'quiz', %s, %s) RETURNING id""",
                    (sid, course["id"], course["active_taxonomy_version_id"], Jsonb({}), Jsonb({"policy": policy, "n": per_session}))).fetchone()["id"]
                attempt_ids = []
                for q in qids:
                    d = bank.questions[q]
                    draw = None
                    shown = d["stem"]
                    if d["type"] == "numeric":
                        spec = {k: tuple(v) for k, v in d["numeric_spec"]["params"].items()}
                        draw = numeric.draw_params(spec, num_rng)
                        shown = numeric.render_stem(d["stem"], draw)
                    attempt_ids.append(selection._insert_attempt(
                        conn, aid, sid, selection.Picked(q, draw, shown, 0.5),
                        selection.Choice(max(d["weights"], key=d["weights"].get), None, 0.0, 0.0, 0.0)))
            conn.commit()
            for k, at in enumerate(attempt_ids):
                row = conn.execute("SELECT a.question_id AS qid, a.params, q.type, q.options, q.numeric_spec, q.b FROM attempts a "
                                   "JOIN questions q ON q.id = a.question_id WHERE a.id = %s", (at,)).fetchone()
                qid = row["qid"]
                info = bank.questions.get(qid)
                if info is None:                                           # generated during the run: load its truth lazily
                    w = selection._question_weights(conn, [qid], course["active_taxonomy_version_id"])[qid]
                    info = bank.questions[qid] = {**row, "b0": row["b"], "weights": w, "order": (0, 0), "stem": "",
                                                  "difficulty_label": "medium"}
                weights = info["weights"]
                t_answer = now + timedelta(minutes=k)
                states = {c: st for c, (st, _) in learner.current_states(conn, sid, sorted(weights), params, t_answer).items()}
                p_sys = learner.predict(weights, states, row["b"], params, t_answer)
                p_true = p_correct(prof, weights, row["type"], qid, info["b0"])
                correct = bool(rng.random() < p_true)
                if row["type"] == "mcq":
                    opts = row["options"]
                    good = next(i for i, o in enumerate(opts) if o["correct"])
                    wrong = [i for i in range(len(opts)) if i != good]
                    if correct:
                        resp = AttemptIn(choice=good)
                    else:
                        mis = [i for i in wrong if opts[i].get("misconception_id") in prof.misconceptions]
                        for i in wrong:
                            if opts[i].get("misconception_id"):
                                shown_misc.add(report._root(conn, opts[i]["misconception_id"]))
                        use = bool(mis) and rng.random() < P_MISCONCEPTION
                        resp = AttemptIn(choice=int(mis[0] if use else wrong[int(rng.integers(0, len(wrong)))]))
                else:
                    key = (qid, tuple(sorted((row["params"] or {}).items())))
                    if key not in solver_cache:
                        solver_cache[key] = numeric.run_solver(row["numeric_spec"]["solver"], row["params"])
                    resp = AttemptIn(value=solver_cache[key] if correct else solver_cache[key] + 1000.0)
                grading.grade_attempt(conn, models, settings, at, resp, now=t_answer)
                learn(prof, weights, p_true)
                attempts.append({"session": s, "p": float(p_sys), "y": int(correct)})
            conn.commit()
            # end of session: system belief vs hidden truth for the concepts practiced so far
            now_end = now + timedelta(minutes=per_session)
            practiced = [r["concept_id"] for r in conn.execute(
                "SELECT concept_id FROM student_concepts WHERE student_id = %s AND n_obs > 0", (sid,))]
            sts = learner.current_states(conn, sid, practiced, params, now_end)
            snapshots.append({
                "session": s, "true_before": before, "true_after": float(np.mean([sigmoid(prof.a[c]) for c in concepts])),
                "m": [float(learner.mastery(st, params, now_end)) for st, _ in sts.values()],
                "truth": [float(sigmoid(prof.a[c])) for c in sts],
                "covered": [bool(abs(learner.theta_eff(st, params, now_end) - prof.a[c]) <= 2 * np.sqrt(learner.grown_var(st, params, now_end)))
                            for c, (st, _) in sts.items()]})
            rep = report.build_report(conn, settings, aid, now=now_end)
            seen_misc |= {report._root(conn, m["misconception_id"]) for m in rep.misconceptions}
            conn.commit()
        dedup = retrieval_threshold(conn, settings, models)
        repeats = conn.execute(
            """SELECT count(*) AS n FROM attempts at JOIN assessments s ON s.id = at.assessment_id JOIN questions q ON q.id = at.question_id
               WHERE at.student_id = %(s)s AND EXISTS (
                   SELECT 1 FROM attempts bt JOIN assessments s2 ON s2.id = bt.assessment_id JOIN questions q2 ON q2.id = bt.question_id
                   WHERE bt.student_id = at.student_id AND s2.id < s.id
                         AND (bt.rendered_stem = at.rendered_stem
                              OR (q2.id <> q.id AND (q2.signature = q.signature OR (q2.stem_embedding IS NOT NULL
                                  AND q.stem_embedding IS NOT NULL AND 1 - (q2.stem_embedding <=> q.stem_embedding) >= %(t)s)))))""",
            {"s": sid, "t": dedup}).fetchone()["n"]
        later = conn.execute("SELECT count(*) AS n FROM attempts at JOIN assessments s ON s.id = at.assessment_id WHERE at.student_id = %s "
                             "AND s.id > (SELECT min(id) FROM assessments WHERE student_id = %s)", (sid, sid)).fetchone()["n"]
        conn.commit()
    injected = {report_root(pool, m) for m in prof.misconceptions}
    return {"seed": prof.seed, "policy": policy, "attempts": attempts, "snapshots": snapshots, "repeats": repeats, "later_attempts": later,
            "injected": sorted(injected), "reported": sorted(seen_misc & injected), "exposed": sorted(shown_misc & injected)}


def report_root(pool, misconception_id: int) -> int:
    from app.assessment import report
    with pool.connection() as conn:
        return report._root(conn, misconception_id)


def retrieval_threshold(conn, settings, models) -> float:
    from app import retrieval
    return float(retrieval.get_threshold(conn, settings, "dedup_stem_cosine", models.model_id("embed"))["value"])


# --- aggregation ------------------------------------------------------------------------------------------------------

def student_metrics(r: dict) -> dict:
    p, y = [a["p"] for a in r["attempts"]], [a["y"] for a in r["attempts"]]
    m = [x for s in r["snapshots"][-1:] for x in s["m"]]
    truth = [x for s in r["snapshots"][-1:] for x in s["truth"]]
    cov = [x for s in r["snapshots"][-1:] for x in s["covered"]]
    snaps = r["snapshots"]
    gains = [s["true_after"] - s["true_before"] for s in snaps]
    n_sessions = len(snaps)
    return {
        "served": float(len(p)), "rmse_p": rmse(p, y), "auc_p": auc(p, y),
        "rmse_m": rmse(m, truth), "coverage": float(np.mean(cov)) if cov else None,
        "gain_per_session": float(np.mean(gains)) if gains else None,
        "net_change_per_session": (snaps[-1]["true_after"] - snaps[0]["true_before"]) / n_sessions if n_sessions else None,
        "repetition_rate": r["repeats"] / r["later_attempts"] if r["later_attempts"] else None,
        "misconception_recall": len(r["reported"]) / len(r["injected"]) if r["injected"] else None,
        "misconception_recall_exposed": len(r["reported"]) / len(r["exposed"]) if r["exposed"] else None,
    }


def mean_ci(vals: list, n_boot: int, seed: int) -> dict:
    vals = [v for v in vals if v is not None]
    return common.with_ci(vals, lambda xs: float(np.mean(xs)), n_boot, seed)


def policy_summary(results: list[dict], sessions: int, n_boot: int, seed: int) -> dict:
    per = [student_metrics(r) for r in results]
    out = {k: mean_ci([m[k] for m in per], n_boot, seed) for k in per[0]} if per else {}
    pooled_p = [a["p"] for r in results for a in r["attempts"]]
    pooled_y = [a["y"] for r in results for a in r["attempts"]]
    out["calibration_curve"] = calibration_curve(pooled_p, pooled_y)
    by_session = []
    for s in range(sessions):
        students = [[(a["p"], a["y"]) for a in r["attempts"] if a["session"] == s] for r in results]
        students = [x for x in students if x]

        def stat(xs):
            flat = [t for st in xs for t in st]
            return auc([p for p, _ in flat], [y for _, y in flat])
        by_session.append({"session": s + 1, "auc": common.with_ci(students, stat, n_boot, seed)})
    out["auc_by_session"] = by_session
    out["gain_by_session"] = [{"session": s + 1, "gain": mean_ci(
        [r["snapshots"][s]["true_after"] - r["snapshots"][s]["true_before"] for r in results if len(r["snapshots"]) > s], n_boot, seed)}
        for s in range(sessions)]
    out["n_students"] = len(results)
    out["n_attempts"] = len(pooled_p)
    return out


def paired_difference(a: list[dict], b: list[dict], key: str, n_boot: int, seed: int) -> dict:
    """adaptive - baseline on `key`, paired by seed (same student in both)."""
    ma, mb = {r["seed"]: student_metrics(r)[key] for r in a}, {r["seed"]: student_metrics(r)[key] for r in b}
    diffs = [ma[s] - mb[s] for s in ma if s in mb and ma[s] is not None and mb[s] is not None]
    return common.with_ci(diffs, lambda xs: float(np.mean(xs)), n_boot, seed)


# --- driver ------------------------------------------------------------------------------------------------------------

def simulate(pool, models, settings, course_id: int, *, seeds, sessions: int = 5, per_session: int = 15, policies=POLICIES,
             n_boot: int = 1000, bootstrap_seed: int = 0) -> dict:
    from app import courses
    from app.assessment import selection
    seeds = list(seeds)
    with pool.connection() as conn:
        course = courses.get_course(conn, course_id)
        if course["state"] not in courses.ASSESSMENT_STATES:
            raise SimulationRefused(f"course is {course['state']}; simulate needs a ready course")
        version_id = course["active_taxonomy_version_id"]
        graph = selection.load_graph(conn, version_id)
        bank = load_bank(conn, settings, course_id, version_id)
        if not bank.questions:
            raise SimulationRefused("the course has no servable mcq/numeric question")
        snap = snapshot_items(conn, list(bank.questions))
        conn.commit()
    concepts = [c for c, r in graph.concepts.items() if r["kind"] == "concept"]
    size_before = len(bank.questions)
    results: dict[str, list[dict]] = {}
    for policy in policies:
        results[policy] = []
        for seed in seeds:
            prof = sample_profile(seed, concepts, graph.prereqs, bank.misconception_pool, sessions)
            results[policy].append(run_student(pool, models, settings, course, bank, graph, prof, policy,
                                               sessions=sessions, per_session=per_session))
        with pool.connection() as conn:                  # every policy starts from the same item difficulties
            restore_items(conn, snap)
            conn.commit()
    summary = {p: policy_summary(results[p], sessions, n_boot, bootstrap_seed) for p in policies}
    comparisons = {}
    if "adaptive" in results:
        for base in ("random", "syllabus"):
            if base in results:
                comparisons[f"adaptive_minus_{base}"] = {
                    k: paired_difference(results["adaptive"], results[base], k, n_boot, bootstrap_seed)
                    for k in ("gain_per_session", "net_change_per_session", "repetition_rate", "rmse_p", "auc_p", "rmse_m")}
    expected = sessions * per_session
    coverage = {p: {"expected_per_student": expected,
                    "min_served": min((len(r["attempts"]) for r in results[p]), default=0),
                    "max_served": max((len(r["attempts"]) for r in results[p]), default=0),
                    "students_short": sum(len(r["attempts"]) < expected for r in results[p])} for p in policies}
    return {"config": {"sessions": sessions, "per_session": per_session, "types": TYPES, "n_students": len(seeds),
                       "seeds": [seeds[0], seeds[-1]] if seeds else [], "bank_questions": size_before,
                       "concepts": len(concepts), "misconception_pool": len(bank.misconception_pool)},
            "policies": summary, "comparisons": comparisons, "coverage": coverage,
            "comparisons_fully_covered": all(c["students_short"] == 0 for c in coverage.values()),
            "students": {p: [{k: v for k, v in r.items() if k != "snapshots"} for r in results[p]] for p in policies}}


def markdown(payload: dict) -> str:
    st, res, prov = payload["status"], payload["results"], payload["provenance"]
    cfg = res["config"]
    pols = list(res["policies"])
    lines = [f"# Simulated students ({payload['split']}) - {st['status']}", "", common.banner(st).rstrip(), "",
             f"- commit `{prov['git']['commit']}`{' (dirty tree)' if prov['git']['dirty'] else ''}; provider `{prov['provider']}`; "
             f"seeds {cfg['seeds'][0]}..{cfg['seeds'][1]} ({cfg['n_students']} students); {cfg['sessions']} sessions x {cfg['per_session']} questions",
             f"- bank: {cfg['bank_questions']} mcq/numeric questions over {cfg['concepts']} concepts; learner params v{prov['learner_params']['version']}",
             "- thresholds: " + ", ".join(f"{t['name']}#{t['id']}={t['value']:.3f} ({t['method']})" for t in prov["thresholds"]), ""]
    keys = [("served", "questions served per student"), ("gain_per_session", "true mastery gain per session"), ("net_change_per_session", "net mastery change per session"),
            ("rmse_p", "RMSE of p"), ("auc_p", "AUC of p"), ("rmse_m", "RMSE of m vs sigmoid(a)"), ("coverage", "confidence coverage (nominal 0.95)"),
            ("repetition_rate", "repetition rate"), ("misconception_recall", "misconception recall (all injected)"),
            ("misconception_recall_exposed", "misconception recall (exposed)")]
    lines += ["## Policies (mean over students, 95% bootstrap CI)", "",
              common.md_table(["metric", *pols], [[label] + [common.fmt_ci(res["policies"][p].get(k)) for p in pols] for k, label in keys]), ""]
    if res["comparisons"]:
        if not res.get("comparisons_fully_covered", True):
            lines += ["", ("> **Coverage limitation:** at least one policy served fewer than the requested questions. "
                      "Bank exhaustion or selection limits affect the comparison; this is not a matched-practice superiority result."), "",
                      common.md_table(["policy", "expected/student", "min served", "max served", "students short"],
                      [[p, c["expected_per_student"], c["min_served"], c["max_served"], c["students_short"]]
                       for p, c in res["coverage"].items()])]
        lines += ["## Adaptive minus baseline (paired by seed)", "",
                  common.md_table(["metric", *res["comparisons"]], [[k] + [common.fmt_ci(c[k]) for c in res["comparisons"].values()]
                                                                      for k in next(iter(res["comparisons"].values()))]), "",
                  "Whatever the sign: an interval that contains 0 is no evidence of a difference.", ""]
    lines += ["## AUC of p by session index", "",
              common.md_table(["session", *pols], [[s + 1] + [common.fmt_ci(res["policies"][p]["auc_by_session"][s]["auc"]) for p in pols]
                                                   for s in range(cfg["sessions"])]), "", "## Calibration of p (adaptive)", ""]
    if "adaptive" in res["policies"]:
        lines += [common.md_table(["bin", "n", "mean p", "observed"], [[f"{c['lo']:.1f}-{c['hi']:.1f}", c["n"], common.fmt(c["mean_p"]),
                                                                          common.fmt(c["observed"])] for c in res["policies"]["adaptive"]["calibration_curve"]]), ""]
    return "\n".join(lines)


def run(pool, models, settings, course_id: int, *, provider: str, split: str = "heldout", n_students: int = 30, sessions: int = 5,
        per_session: int = 15, out_dir: Path = common.RESULTS, n_boot: int = 1000, allow_provisional: bool = False) -> tuple[dict, Path, Path]:
    seeds_range = HELDOUT_SEEDS if split == "heldout" else DEV_SEEDS
    if n_students < 1 or n_students > len(seeds_range):
        raise SimulationRefused(f"n_students must be 1..{len(seeds_range)} for the {split} seeds")
    seeds = list(seeds_range)[:n_students]
    common.check_gold()
    res = simulate(pool, models, settings, course_id, seeds=seeds, sessions=sessions, per_session=per_session, n_boot=n_boot)
    with pool.connection() as conn:
        prov = common.provenance(conn, settings, provider=provider, seeds={"students": [seeds[0], seeds[-1]], "split": split, "item": ITEM_SEED})
    if prov["provisional_thresholds_in_use"] and split == "heldout" and not allow_provisional:
        raise SimulationRefused(f"provisional thresholds in use {prov['provisional_thresholds_in_use']}: calibrate first or pass --allow-provisional")
    st = common.status(prov, heldout=split == "heldout")
    payload = {"split": split, "reportable": split == "heldout", "status": st, "provenance": prov, "results": res}
    jpath, mpath = common.write_results("simulate", payload, markdown(payload), out_dir)
    return payload, jpath, mpath


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--course-id", type=int, required=True)
    ap.add_argument("--dev", action="store_true", help="dev seeds 0..999 (tuning); the default is heldout seeds 10000..10999")
    ap.add_argument("--students", type=int, default=30)
    ap.add_argument("--sessions", type=int, default=5)
    ap.add_argument("--per-session", type=int, default=15)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=common.RESULTS)
    ap.add_argument("--allow-provisional", action="store_true")
    args = ap.parse_args(argv)
    from app import db
    from app.config import Settings
    from app.llm import Models
    settings = Settings()
    db.migrate(settings.database_url)
    pool = db.open_pool(settings.database_url)
    try:
        payload, jpath, mpath = run(pool, Models(settings, pool), settings, args.course_id, provider="real",
                                    split="dev" if args.dev else "heldout", n_students=args.students, sessions=args.sessions,
                                    per_session=args.per_session, out_dir=args.out, n_boot=args.n_boot,
                                    allow_provisional=args.allow_provisional)
    except SimulationRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    finally:
        db.close_pool()
    print(f"{payload['status']['status']}: {jpath}\n{mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
