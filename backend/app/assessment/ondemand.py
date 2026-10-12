"""Questions written on demand for one quiz or exam. SPEC §10.1, §10.4.

A student asks for so many single-correct (mcq), multiple-select (msq) and numeric questions about a scope (usually
chosen files). `plan()` runs inside the request that creates the assessment and never calls a model:
  * the scope's concepts go round the topics, each topic's weakest / most due concept first, so a quiz covers every
    topic it can before repeating one;
  * each requested question becomes a slot (type, concept, difficulty from the student's state); types take turns and
    each slot takes the least-used concept that can carry its type (numeric needs equations in the concept's material);
  * a slot the verified bank can fill becomes an attempt at once; the rest are queued for one `generate_questions`
    job, which `assessments.generation_job_id` names.
The job writes one slot per claim (generate -> structural checks -> blind verification -> dedup, as bank.py), stores
the question in the bank and, in the same fenced transaction, adds it to the assessment, then yields so chat, voice
and other quizzes interleave. A slot whose concept yields nothing verified tries up to MAX_ALTERNATES other concepts
of the scope before it is counted as missing. Unverified questions are never shown. `generation()` reports progress.
"""

import logging
import random
from datetime import UTC, datetime

import psycopg
from psycopg.types.json import Jsonb

from app import jobs, learner
from app.assessment import bank, numeric
from app.assessment.selection import (
    Choice,
    Graph,
    Picked,
    _difficulty_for,
    _insert_attempt,
    _question_weights,
    choose_question,
    concept_table,
    load_graph,
    priority,
    scope_concepts,
)
from app.config import Settings
from app.llm import Models
from app.models import GenerationOut
from app.retrieval import get_threshold
from app.worker import Handler, JobContext

log = logging.getLogger("ondemand")

MAX_ALTERNATES = 2          # other concepts tried for a slot whose own concept yields no verified question
JOB_PRIORITY = 5            # above ingestion and the bank warm-up (a student is waiting), below voice (10)


class GenerationGone(Exception):
    """The assessment no longer exists."""


# --- Planning (in the create request) ---------------------------------------------------------------------------------

def _by_topic(graph: Graph, ranked: list[int]) -> list[int]:
    """Exam order: round robin over topics in syllabus order, each topic's concepts in ranked order."""
    groups: dict[int | None, list[int]] = {}
    for c in ranked:
        groups.setdefault(graph.concepts[c]["parent_id"], []).append(c)
    topics = sorted(groups, key=lambda t: (graph.concepts[t]["syllabus_order"] if t else -1, t or 0))
    out: list[int] = []
    while any(groups[t] for t in topics):
        out.extend(groups[t].pop(0) for t in topics if groups[t])
    return out


def plan(conn: psycopg.Connection, models: Models, settings: Settings, assessment_id: int,
         now: datetime | None = None) -> tuple[list[int], bool]:
    """Fill the assessment's requested counts from the bank and queue the rest. Returns (attempt ids added, whether a
    generation job was queued). Requested questions no concept can carry are recorded as `unavailable`."""
    now = now or datetime.now(UTC)
    a = conn.execute("SELECT * FROM assessments WHERE id = %s", (assessment_id,)).fetchone()
    counts: dict[str, int] = a["selection_params"]["counts"]
    params = learner.load_params(conn, settings.learner_params_version)
    graph = load_graph(conn, a["taxonomy_version_id"])
    concepts = scope_concepts(conn, graph, a["scope"])
    table = concept_table(conn, a["student_id"], graph, concepts, params, now)
    ranked = sorted(concepts, key=lambda c: (-priority(table[c][1], table[c][2]), c))
    order = _by_topic(graph, ranked)            # go round the topics, each topic's weakest / most due concept first
    with_units = [c for c in order if bank.concept_units(conn, c, limit=1)]
    dedup = get_threshold(conn, settings, "dedup_stem_cosine", models.model_id("embed"))["value"]
    rng = random.Random(assessment_id)

    unavailable: dict[str, int] = {}
    reasons: dict[str, str] = {}
    eligible: dict[str, list[int]] = {}
    for qtype in bank.GEN_TYPES:
        want = int(counts.get(qtype, 0))
        if want <= 0:
            continue
        try:
            bank.check_type_supported(settings, qtype)
        except bank.BankError:
            unavailable[qtype], reasons[qtype] = want, "not_configured"
            continue
        el = [c for c in with_units if qtype in bank.concept_types(conn, c, (qtype,))]
        if not el:
            unavailable[qtype], reasons[qtype] = want, "no_formulas" if qtype == "numeric" else "no_material"
            continue
        eligible[qtype] = el
    # Types in turn (mcq, msq, numeric, mcq, ...), and each question on the eligible concept used least so far, in
    # topic order: the questions spread over every topic and concept before any concept gets a second one.
    left = {t: int(counts[t]) for t in eligible}
    sequence: list[str] = []
    while any(left.values()):
        for t in bank.GEN_TYPES:
            if left.get(t):
                sequence.append(t)
                left[t] -= 1
    used: dict[int, int] = {}
    made: list[int] = []
    slots: list[dict] = []
    for qtype in sequence:
        el = eligible[qtype]
        ranked_el = sorted(el, key=lambda c: (used.get(c, 0), el.index(c)))
        c = ranked_el[0]
        used[c] = used.get(c, 0) + 1
        state, m, r = table[c]
        difficulty = _difficulty_for(learner.theta_eff(state, params, now))
        pick = choose_question(conn, settings, a["student_id"], a["course_id"], a["taxonomy_version_id"], c,
                               [qtype], params, now, dedup, rng, assessment_id=assessment_id)
        if pick is not None:
            made.append(_insert_attempt(conn, assessment_id, a["student_id"], pick, Choice(c, None, priority(m, r), m, r)))
        else:
            slots.append({"type": qtype, "concept_id": c, "difficulty": difficulty,
                          "alternates": ranked_el[1:1 + MAX_ALTERNATES]})
    conn.execute("UPDATE assessments SET selection_params = selection_params || %s WHERE id = %s",
                 (Jsonb({"unavailable": unavailable, "unavailable_reasons": reasons, "from_bank": len(made)}),
                  assessment_id))
    if not slots:
        return made, False
    job, _ = jobs.enqueue(conn, "generate_questions", a["course_id"], f"generate_questions:assessment:{assessment_id}",
                          payload={"assessment_id": assessment_id, "slots": slots}, priority=JOB_PRIORITY,
                          max_attempts=settings.job_max_attempts)
    conn.execute("UPDATE assessments SET generation_job_id = %s WHERE id = %s", (job["id"], assessment_id))
    return made, True


# --- The generate_questions job -----------------------------------------------------------------------------------------

def _attach(conn: psycopg.Connection, settings: Settings, a: dict, question_id: int, concept_id: int,
            now: datetime, rng: random.Random) -> int:
    """Add a freshly verified question to the assessment as its next attempt (numeric: drawn parameters)."""
    q = conn.execute("SELECT stem, b, type, numeric_spec FROM questions WHERE id = %s", (question_id,)).fetchone()
    params = learner.load_params(conn, settings.learner_params_version)
    draw, shown = None, q["stem"]
    if q["type"] == "numeric":
        draw = numeric.draw_params({k: tuple(v) for k, v in q["numeric_spec"]["params"].items()}, rng) or {}
        shown = numeric.render_stem(q["stem"], draw)
    weights = _question_weights(conn, [question_id], a["taxonomy_version_id"]).get(question_id) or {concept_id: 1.0}
    states = {c: s for c, (s, _) in learner.current_states(conn, a["student_id"], sorted(weights), params, now).items()}
    p = learner.predict(weights, states, q["b"], params, now)
    m = learner.mastery(states[concept_id], params, now) if concept_id in states else 0.5
    r = learner.retention(states[concept_id].h, states[concept_id].last, now) if concept_id in states else 1.0
    return _insert_attempt(conn, a["id"], a["student_id"], Picked(question_id, draw, shown, p),
                           Choice(concept_id, None, priority(m, r), m, r))


def _finish_if_answered(conn: psycopg.Connection, assessment_id: int) -> None:
    """Generation is over: the assessment is finished once nothing is left unanswered (grading saw it still writing)."""
    if not conn.execute("SELECT 1 FROM attempts WHERE assessment_id = %s AND score IS NULL LIMIT 1",
                        (assessment_id,)).fetchone() and conn.execute(
            "SELECT 1 FROM attempts WHERE assessment_id = %s LIMIT 1", (assessment_id,)).fetchone():
        conn.execute("UPDATE assessments SET finished_at = coalesce(finished_at, now()) WHERE id = %s", (assessment_id,))


def make_generate_questions(settings: Settings, models: Models) -> Handler:
    def generate_questions(ctx: JobContext) -> None:
        try:
            _run(ctx, settings, models)
        except jobs.LeaseLost:
            raise
        except Exception:
            if ctx.job["attempts"] >= ctx.job["max_attempts"]:     # last attempt: the job is about to be buried
                try:
                    with ctx.transaction() as conn:
                        _finish_if_answered(conn, ctx.job["payload"]["assessment_id"])
                except jobs.LeaseLost:
                    pass
            raise
    return generate_questions


def _run(jc: JobContext, settings: Settings, models: Models) -> None:
    job = jc.job
    aid = job["payload"]["assessment_id"]
    slots: list[dict] = job["payload"]["slots"]
    saved = job["checkpoint"] or {}
    index = min(max(int(saved.get("next_slot", 0)), 0), len(slots))
    made, missing = int(saved.get("made", 0)), dict(saved.get("missing", {}))
    with models.pool.connection() as conn:
        a = conn.execute("SELECT * FROM assessments WHERE id = %s", (aid,)).fetchone()
    if a is None:
        log.info("generate_questions: assessment %s is gone; stopping", aid)
        with jc.transaction() as conn:
            jc.finish(conn)
        return
    if index < len(slots):
        slot = slots[index]
        qtype = slot["type"]
        done = False
        for concept_id in [slot["concept_id"], *slot.get("alternates", [])]:
            jc.check_lease()
            with models.pool.connection() as conn:
                ctx = bank.load_context(conn, concept_id, qtype)
            if ctx is None:
                continue
            rng = random.Random(aid * 1009 + index)

            def store(cand: bank.Candidate, concept_id: int = concept_id, rng: random.Random = rng):
                with jc.transaction() as conn:
                    qid, status, reason = bank.store_candidate(conn, settings, cand)
                    if status == "verified":
                        _attach(conn, settings, a, qid, concept_id, datetime.now(UTC), rng)
                        _checkpoint(jc, conn, index + 1, len(slots), made + 1, missing)
                    return qid, status, reason
            if bank._try_loop(models, settings, ctx, slot["difficulty"], jc.id, store) is not None:
                done = True
                break
        if done:
            made += 1
        else:
            missing[qtype] = missing.get(qtype, 0) + 1
            log.info("generate_questions: assessment %s slot %d (%s) got no verified question", aid, index, qtype)
            with jc.transaction() as conn:
                _checkpoint(jc, conn, index + 1, len(slots), made, missing)
        index += 1
        if index < len(slots):
            with jc.transaction() as conn:
                jc.yield_to_queue(conn, progress=index / len(slots),
                                  checkpoint={"next_slot": index, "made": made, "missing": missing})
            return
    with jc.transaction() as conn:
        conn.execute("UPDATE jobs SET checkpoint = %s WHERE id = %s",
                     (Jsonb({"next_slot": len(slots), "made": made, "missing": missing}), jc.id))
        _finish_if_answered(conn, aid)
        jc.finish(conn)
    log.info("generate_questions: assessment %s done, %d written, missing %s", aid, made, missing)


def _checkpoint(jc: JobContext, conn: psycopg.Connection, next_slot: int, total: int, made: int, missing: dict) -> None:
    """Record a finished slot in the same transaction as its question, so a retry never writes it twice."""
    conn.execute("UPDATE jobs SET checkpoint = %s, progress = %s WHERE id = %s",
                 (Jsonb({"next_slot": next_slot, "made": made, "missing": missing}), min(0.99, next_slot / total), jc.id))


# --- Status ------------------------------------------------------------------------------------------------------------------

def is_writing(conn: psycopg.Connection, assessment_id: int) -> bool:
    """True while the assessment's generation job may still add questions."""
    return conn.execute(
        """SELECT 1 FROM assessments a JOIN jobs j ON j.id = a.generation_job_id
           WHERE a.id = %s AND j.status IN ('queued', 'running')""", (assessment_id,)).fetchone() is not None


def generation(conn: psycopg.Connection, assessment_id: int) -> GenerationOut | None:
    """Per-type progress of an assessment made with counts; None for one chosen entirely up front without counts."""
    a = conn.execute("SELECT selection_params, generation_job_id FROM assessments WHERE id = %s",
                     (assessment_id,)).fetchone()
    if a is None:
        raise GenerationGone(assessment_id)
    counts = a["selection_params"].get("counts")
    if counts is None:
        return None
    requested = {t: int(counts.get(t, 0)) for t in bank.GEN_TYPES}
    ready = dict.fromkeys(bank.GEN_TYPES, 0)
    for r in conn.execute("""SELECT q.type, count(*) AS n FROM attempts x JOIN questions q ON q.id = x.question_id
                             WHERE x.assessment_id = %s GROUP BY q.type""", (assessment_id,)):
        ready[r["type"]] = ready.get(r["type"], 0) + r["n"]
    job = conn.execute("SELECT status, progress, last_error FROM jobs WHERE id = %s",
                       (a["generation_job_id"],)).fetchone() if a["generation_job_id"] else None
    status = "done" if job is None or job["status"] == "succeeded" else (
        "writing" if job["status"] in ("queued", "running") else "stopped")
    missing = dict.fromkeys(bank.GEN_TYPES, 0)
    if status != "writing":
        missing = {t: max(0, requested[t] - ready.get(t, 0)) for t in bank.GEN_TYPES}
    else:
        for t, n in (a["selection_params"].get("unavailable") or {}).items():
            missing[t] = int(n)
    known = a["selection_params"].get("unavailable_reasons") or {}
    reasons = {t: known.get(t, "stopped" if status == "stopped" else "not_verified") for t in bank.GEN_TYPES if missing[t]}
    return GenerationOut(status=status, requested=requested, ready={t: ready.get(t, 0) for t in bank.GEN_TYPES},
                         missing=missing, progress=1.0 if status != "writing" else float(job["progress"]),
                         error=job["last_error"] if job and status == "stopped" else None, reasons=reasons)
