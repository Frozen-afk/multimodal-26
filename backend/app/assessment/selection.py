"""Pick next questions: desirable-difficulty zone, weakness, forgetting, prerequisite-first, no repeats. Also the
adaptive diagnostic. SPEC §10.4.

Everything here reads the learner state without writing it (`learner.current_states` returns the cold-start prior
a missing row would get); the first graded answer creates the row. What selection does write is the `assessments` row
(taxonomy version + selection params) and one `attempts` row per chosen question, with the predicted p.

Only questions that `bank.servable_sql` admits are candidates, so an unverified question, or one whose verification
level is below VERIFY_MIN_LEVEL, is never served. A quiz or exam with per-type `counts` takes what the bank has and
leaves the rest to a background job (ondemand.py); without counts (diagnostic, micro-check, the `n`/`types` API) a
concept with no candidate falls back to what is verified (`_try_concept`) and an urgent refill is queued. No request
ever writes a question.
"""

import math
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime

import psycopg
from psycopg.types.json import Jsonb

from app import courses, grounding, learner
from app.assessment import bank, numeric
from app.config import Settings
from app.llm import Models
from app.models import QuestionOut, VerificationLevel
from app.retrieval import get_threshold

P_TARGET = 0.675                   # middle of the desirable-difficulty zone
P_BAND = (0.6, 0.75)
W_WEAK, W_DUE = 0.6, 0.4           # priority = 0.6 * (1 - m) + 0.4 * (1 - R)
PREREQ_M = 0.5                     # substitute a weak concept's weak prerequisite below this mastery
KINDS = ("quiz", "exam", "diagnostic", "microcheck")


class SelectionError(Exception):
    """The request cannot be served (bad scope, no servable question). Maps to 422."""


class AssessmentNotAllowed(Exception):
    """The course state does not allow assessments (SPEC §3.2). Maps to 409."""


@dataclass(frozen=True)
class Choice:
    concept_id: int               # the concept the question will be about
    for_concept_id: int | None    # the weak concept this prerequisite check stands in for
    priority: float
    mastery: float
    retention: float

    @property
    def prerequisite_check(self) -> bool:
        return self.for_concept_id is not None


@dataclass
class Graph:
    concepts: dict[int, dict]                 # id -> {name, parent_id, syllabus_order}
    prereqs: dict[int, list[int]] = field(default_factory=dict)      # dst -> [src]
    dependents: dict[int, list[int]] = field(default_factory=dict)   # src -> [dst]


def load_graph(conn: psycopg.Connection, version_id: int) -> Graph:
    g = Graph({r["id"]: r for r in conn.execute(
        "SELECT id, name, parent_id, syllabus_order, kind FROM concepts WHERE taxonomy_version_id = %s"
        " ORDER BY syllabus_order, id", (version_id,))})
    for r in conn.execute("SELECT src, dst FROM prerequisites WHERE taxonomy_version_id = %s ORDER BY src, dst",
                          (version_id,)):
        g.prereqs.setdefault(r["dst"], []).append(r["src"])
        g.dependents.setdefault(r["src"], []).append(r["dst"])
    return g


SCOPE_KEYS = ("concept_ids", "topic_ids", "source_ids")


def check_scope(scope: dict) -> None:
    """Shape of a scope from the API: only the three known keys, each a list of integers."""
    if set(scope) - set(SCOPE_KEYS):
        raise SelectionError(f"unknown scope key {sorted(set(scope) - set(SCOPE_KEYS))[0]!r}; use {', '.join(SCOPE_KEYS)}")
    for k in SCOPE_KEYS:
        v = scope.get(k)
        if v is not None and not (isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v)):
            raise SelectionError(f"scope.{k} must be a list of integers")


def scope_concepts(conn: psycopg.Connection, graph: Graph, scope: dict) -> list[int]:
    """Concept ids selected by {concept_ids, topic_ids, source_ids}; an empty scope is the whole course. Sorted by
    syllabus order. Ids outside the active version are a SelectionError, never silently dropped."""
    check_scope(scope)
    everything = [c for c, r in graph.concepts.items() if r["kind"] == "concept"]
    if not everything:
        raise SelectionError("the active taxonomy has no concepts")
    if not any(scope.get(k) for k in ("concept_ids", "topic_ids", "source_ids")):
        return everything
    out: set[int] = set()
    for c in scope.get("concept_ids") or []:
        if c not in graph.concepts or graph.concepts[c]["kind"] != "concept":
            raise SelectionError(f"concept {c} is not in the active taxonomy")
        out.add(c)
    for t in scope.get("topic_ids") or []:
        if t not in graph.concepts or graph.concepts[t]["kind"] != "topic":
            raise SelectionError(f"topic {t} is not in the active taxonomy")
        out |= {c for c, r in graph.concepts.items() if r["parent_id"] == t}
    if scope.get("source_ids"):
        rows = conn.execute(
            """SELECT DISTINCT uc.concept_id FROM unit_concepts uc JOIN content_units u ON u.id = uc.unit_id
               JOIN sources s ON s.id = u.source_id
               WHERE uc.status = 'accepted' AND u.source_id = ANY(%s) AND uc.concept_id = ANY(%s)
                     AND u.retired_at IS NULL AND s.state = 'ready' AND s.retired_at IS NULL""",
            (scope["source_ids"], everything)).fetchall()
        out |= {r["concept_id"] for r in rows}
    if not out:
        raise SelectionError("the scope selects no concepts")
    return sorted(out, key=lambda c: (graph.concepts[c]["syllabus_order"], c))


def concept_table(conn: psycopg.Connection, student_id: int, graph: Graph, concept_ids: list[int], params: dict,
                  now: datetime) -> dict[int, tuple[learner.State, float, float]]:
    """(state, mastery, retention) per concept, including the prerequisites a substitution may reach."""
    ids = set(concept_ids)
    for c in concept_ids:
        ids |= set(graph.prereqs.get(c, []))
    states = learner.current_states(conn, student_id, sorted(ids), params, now)
    return {c: (s, learner.mastery(s, params, now), learner.retention(s.h, s.last, now)) for c, (s, _) in states.items()}


def priority(m: float, r: float) -> float:
    return W_WEAK * (1.0 - m) + W_DUE * (1.0 - r)


def rank_concepts(graph: Graph, table: dict[int, tuple[learner.State, float, float]], concept_ids: list[int], *,
                  substitute: bool = True) -> list[Choice]:
    """Priority order over `concept_ids`, best first (ties by id). With `substitute`, a concept below m = 0.5 whose
    accepted direct prerequisite is also below 0.5 is replaced by that prerequisite (the weakest one), even if it is
    outside the scope. A prerequisite reached twice keeps its highest-priority entry."""
    out: dict[int, Choice] = {}
    for c in concept_ids:
        _, m, r = table[c]
        target, for_c = c, None
        if substitute and m < PREREQ_M:
            weak = [p for p in graph.prereqs.get(c, []) if table[p][1] < PREREQ_M]
            if weak:
                target, for_c = min(weak, key=lambda p: (table[p][1], p)), c
        _, tm, tr = table[target]
        ch = Choice(target, for_c, priority(m, r), tm, tr)
        if target not in out or ch.priority > out[target].priority:
            out[target] = ch
    return sorted(out.values(), key=lambda ch: (-ch.priority, ch.concept_id))


# --- Choosing a question for a concept -------------------------------------------------------------------------------

def _candidates(conn: psycopg.Connection, settings: Settings, student_id: int, course_id: int, concept_id: int,
                types: list[str], dedup: float, difficulty: str | None = None, assessment_id: int | None = None
                ) -> list[dict]:
    """Servable, unseen questions for a concept. Seen = this student already has an attempt with the same signature,
    or whose stem has cosine >= the dedup threshold to it. A numeric question is the exception to its own past
    attempts (fresh parameters each time), never to another question's, and never inside one assessment."""
    return conn.execute(
        f"""SELECT q.id, q.type, q.stem, q.b, q.difficulty_label, q.numeric_spec, q.options, q.rubric, v.level
            FROM questions q JOIN verifications v ON v.id = q.verification_id
            JOIN question_concepts qc ON qc.question_id = q.id
            WHERE qc.concept_id = %(c)s AND q.course_id = %(course)s AND q.type = ANY(%(types)s)
                  AND (%(diff)s::text IS NULL OR q.difficulty_label = %(diff)s) AND {bank.servable_sql()}
                  AND NOT EXISTS (SELECT 1 FROM attempts x WHERE x.assessment_id = %(aid)s AND x.question_id = q.id)
                  AND NOT EXISTS (
                      SELECT 1 FROM attempts a JOIN questions pq ON pq.id = a.question_id
                      WHERE a.student_id = %(s)s AND NOT (q.type = 'numeric' AND pq.id = q.id)
                            AND (pq.signature = q.signature
                                 OR (pq.stem_embedding IS NOT NULL AND q.stem_embedding IS NOT NULL
                                     AND 1 - (pq.stem_embedding <=> q.stem_embedding) >= %(dedup)s)))
            ORDER BY q.id""",
        {"c": concept_id, "course": course_id, "types": types, "diff": difficulty, "s": student_id, "dedup": dedup,
         "aid": assessment_id, "min_level": int(settings.verify_min_level)}).fetchall()


def _question_weights(conn: psycopg.Connection, question_ids: list[int], version_id: int) -> dict[int, dict[int, float]]:
    out: dict[int, dict[int, float]] = {}
    for r in conn.execute(
            """SELECT qc.question_id, qc.concept_id, qc.weight FROM question_concepts qc
               JOIN concepts c ON c.id = qc.concept_id WHERE qc.question_id = ANY(%s) AND c.taxonomy_version_id = %s""",
            (question_ids, version_id)):
        out.setdefault(r["question_id"], {})[r["concept_id"]] = r["weight"]
    return out


@dataclass
class Picked:
    question_id: int
    params: dict[str, float] | None
    rendered_stem: str
    predicted_p: float


def choose_question(conn: psycopg.Connection, settings: Settings, student_id: int, course_id: int, version_id: int,
                    concept_id: int, types: list[str], params: dict, now: datetime, dedup: float, rng: random.Random,
                    *, difficulty: str | None = None, type_counts: dict[str, int] | None = None,
                    type_order: list[str] | None = None, assessment_id: int | None = None) -> Picked | None:
    """The unseen question whose predicted p is closest to 0.675, preferring 0.6 <= p <= 0.75. `type_counts`
    (mixed exams and explicit type mixes) balances types first; `type_order` (diagnostic) prefers earlier types."""
    cands = _candidates(conn, settings, student_id, course_id, concept_id, types, dedup, difficulty, assessment_id)
    if not cands:
        return None
    weights = _question_weights(conn, [c["id"] for c in cands], version_id)
    ids = {cid for w in weights.values() for cid in w}
    states = {c: s for c, (s, _) in learner.current_states(conn, student_id, sorted(ids), params, now).items()}
    scored = []
    for c in cands:
        w = weights.get(c["id"])
        if not w:
            continue
        shown = c["stem"]
        draw = None
        if c["type"] == "numeric":
            spec = {k: tuple(v) for k, v in c["numeric_spec"]["params"].items()}
            past = [a["params"] for a in conn.execute(
                "SELECT params FROM attempts WHERE student_id = %s AND question_id = %s AND params IS NOT NULL",
                (student_id, c["id"]))]
            draw = numeric.draw_params(spec, rng, avoid=past)
            if draw is None:                                    # every variant already asked
                continue
            shown = numeric.render_stem(c["stem"], draw)
        p = learner.predict(w, states, c["b"], params, now)
        band = 0 if P_BAND[0] <= p <= P_BAND[1] else 1
        rank = (type_order.index(c["type"]) if type_order else 0, (type_counts or {}).get(c["type"], 0), band,
                abs(p - P_TARGET), c["id"])
        scored.append((rank, Picked(c["id"], draw, shown, p)))
    if not scored:
        return None
    return min(scored, key=lambda x: x[0])[1]


def _difficulty_for(states_mean: float, p_target: float = P_TARGET) -> str:
    """Difficulty label whose starting b gives a p nearest the target for a student at `states_mean`."""
    return min(bank.DIFFICULTIES, key=lambda d: abs(learner.sigmoid(states_mean - bank.DIFFICULTY_B[d]) - p_target))


def _refill(conn: psycopg.Connection, models: Models, settings: Settings, a: dict, concept_id: int, types: list[str],
            params: dict, now: datetime, difficulty: str | None) -> None:
    """Queue one more question for a concept the bank is short on (urgent, idempotent; `bank.enqueue_refill`). The
    first asked type the concept can carry: numeric only when its material has equations."""
    allowed = [t for t in bank.concept_types(conn, concept_id) if t in types and bank.type_supported(settings, t)]
    if not allowed:
        return
    state = learner.current_states(conn, a["student_id"], [concept_id], params, now)[concept_id][0]
    bank.enqueue_refill(models.pool, settings, a["course_id"], a["taxonomy_version_id"], concept_id, allowed[0],
                        difficulty or _difficulty_for(learner.theta_eff(state, params, now)))


# --- Assessments ---------------------------------------------------------------------------------------------------------

def _insert_attempt(conn: psycopg.Connection, assessment_id: int, student_id: int, pick: Picked, choice: Choice) -> int:
    return conn.execute(
        """INSERT INTO attempts (assessment_id, student_id, question_id, params, rendered_stem, predicted_p, selection)
           VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (assessment_id, student_id, pick.question_id, Jsonb(pick.params) if pick.params is not None else None,
         pick.rendered_stem, pick.predicted_p,
         Jsonb({"concept_id": choice.concept_id, "for_concept_id": choice.for_concept_id,
                "prerequisite_check": choice.prerequisite_check}))).fetchone()["id"]


def _try_concept(conn, models, settings, a: dict, choice: Choice, types: list[str], params, now, dedup, rng, *,
                 graph: Graph | None = None, type_counts=None, difficulty=None, type_order=None
                 ) -> tuple[Picked, Choice] | None:
    """A verified question for `choice`, never a newly written one (SPEC §10.4). When the bank lacks what was asked:
    1. the same concept at another difficulty (closest predicted p), 2. the same concept in another verified type,
    3. with `graph` (adaptive quiz only), a verified question on a direct prerequisite, marked "prerequisite check";
    4. None, so the caller serves fewer. A concept short of BANK_REFILL_THRESHOLD unseen questions gets an urgent
    refill queued for a later request. Returns the question and the choice it is served under."""
    def choose(concept_id: int, ts: list[str], diff: str | None) -> Picked | None:
        return choose_question(conn, settings, a["student_id"], a["course_id"], a["taxonomy_version_id"], concept_id,
                               ts, params, now, dedup, rng, difficulty=diff, type_counts=type_counts,
                               type_order=type_order if ts is types else None)
    c = choice.concept_id
    if len(_candidates(conn, settings, a["student_id"], a["course_id"], c, types, dedup)) < settings.bank_refill_threshold:
        _refill(conn, models, settings, a, c, types, params, now, difficulty)
    pick = choose(c, types, difficulty)
    if pick is None and difficulty is not None:
        pick = choose(c, types, None)
    if pick is None and (others := [t for t in bank.TYPES if t not in types]):
        pick = choose(c, others, None)
    if pick is not None:
        return pick, choice
    for p in graph.prereqs.get(c, []) if graph else []:
        if (pick := choose(p, list(bank.TYPES), None)) is not None:
            state = learner.current_states(conn, a["student_id"], [p], params, now)[p][0]
            return pick, Choice(p, choice.for_concept_id or c, choice.priority, learner.mastery(state, params, now),
                                learner.retention(state.h, state.last, now))
    return None


def next_questions(conn: psycopg.Connection, models: Models, settings: Settings, assessment_id: int, n: int, *,
                   types: list[str] | None = None, now: datetime | None = None) -> list[int]:
    """Choose up to `n` questions for an existing quiz / exam / microcheck assessment and store one attempt each.
    Returns the attempt ids, best first. Fewer than `n` (even zero) means the bank ran out for this scope; refills
    for the concepts that came up short are then on their way."""
    now = now or datetime.now(UTC)
    a = conn.execute("SELECT * FROM assessments WHERE id = %s", (assessment_id,)).fetchone()
    if a["kind"] == "diagnostic":
        raise SelectionError("a diagnostic chooses one question at a time (diagnostic_next)")
    params = learner.load_params(conn, settings.learner_params_version)
    graph = load_graph(conn, a["taxonomy_version_id"])
    concepts = scope_concepts(conn, graph, a["scope"])
    table = concept_table(conn, a["student_id"], graph, concepts, params, now)
    dedup = get_threshold(conn, settings, "dedup_stem_cosine", models.model_id("embed"))["value"]
    rng = random.Random(assessment_id)
    mixed = a["kind"] == "exam" or (types is not None and len(types) > 1)
    types = types or list(bank.GEN_TYPES)
    counts: dict[str, int] = {}
    made: list[int] = []

    def take(choice: Choice) -> bool:
        got = _try_concept(conn, models, settings, a, choice, types, params, now, dedup, rng,
                           graph=graph if a["kind"] == "quiz" else None, type_counts=counts if mixed else None)
        if got is None:
            return False
        pick, choice = got
        made.append(_insert_attempt(conn, assessment_id, a["student_id"], pick, choice))
        t = conn.execute("SELECT type FROM questions WHERE id = %s", (pick.question_id,)).fetchone()["type"]
        counts[t] = counts.get(t, 0) + 1
        return True

    if a["kind"] == "exam":
        _exam(graph, table, concepts, n, take)
    else:
        ranked = rank_concepts(graph, table, concepts, substitute=a["kind"] == "quiz")
        cap = math.ceil(n / 3)
        used: dict[int, int] = {}
        dead: set[int] = set()
        while len(made) < n:
            progressed = False
            for ch in ranked:
                if len(made) >= n:
                    break
                if used.get(ch.concept_id, 0) >= cap or ch.concept_id in dead:
                    continue
                if take(ch):
                    used[ch.concept_id] = used.get(ch.concept_id, 0) + 1
                    progressed = True
                else:
                    dead.add(ch.concept_id)
            if not progressed:
                break
    return made


def _exam(graph: Graph, table, concepts: list[int], n: int, take) -> None:
    """Fixed topic coverage in proportion to the number of concepts per topic, mixed types (via the type balance in
    `take`), no prerequisite substitution. Within a topic, weakest concepts first, cycling."""
    by_topic: dict[int | None, list[int]] = {}
    for c in concepts:
        by_topic.setdefault(graph.concepts[c]["parent_id"], []).append(c)
    topics = sorted(by_topic, key=lambda t: (graph.concepts[t]["syllabus_order"] if t else -1, t or 0))
    total = len(concepts)
    quota = {t: n * len(by_topic[t]) / total for t in topics}
    alloc = {t: int(quota[t]) for t in topics}
    for t in sorted(topics, key=lambda t: (-(quota[t] - alloc[t]), topics.index(t)))[: n - sum(alloc.values())]:
        alloc[t] += 1
    for t in topics:
        order = sorted(by_topic[t], key=lambda c: (-priority(table[c][1], table[c][2]), c))
        taken, idx, misses = 0, 0, 0
        while taken < alloc[t] and misses < len(order):
            c = order[idx % len(order)]
            idx += 1
            ch = Choice(c, None, priority(table[c][1], table[c][2]), table[c][1], table[c][2])
            if take(ch):
                taken, misses = taken + 1, 0
            else:
                misses += 1


# --- Diagnostic --------------------------------------------------------------------------------------------------------------

def _ancestors(graph: Graph, concept_ids: set[int]) -> set[int]:
    seen: set[int] = set()
    stack = list(concept_ids)
    while stack:
        for p in graph.prereqs.get(stack.pop(), []):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def diagnostic_frontier(graph: Graph, scope: list[int], results: dict[int, bool], unavailable: set[int]) -> list[int]:
    """Concepts the diagnostic may ask next, in syllabus order. It starts at the roots (no accepted prerequisite). A
    correct answer opens the concept's dependents and marks its prerequisites as known (skipped); a wrong answer stops
    the descent: a concept with a wrong prerequisite is not asked."""
    passed = {c for c, ok in results.items() if ok}
    failed = {c for c, ok in results.items() if not ok}
    skip = _ancestors(graph, passed) | set(results) | unavailable
    out = []
    for c in scope:
        if c in skip:
            continue
        pre = graph.prereqs.get(c, [])
        if any(p in failed for p in pre):
            continue
        if not pre or any(p in passed for p in pre):
            out.append(c)
    return out


def diagnostic_next(conn: psycopg.Connection, models: Models, settings: Settings, assessment_id: int,
                    now: datetime | None = None) -> int | None:
    """Attempt id of the next diagnostic question, or None when the diagnostic is over (no question left to ask, or
    the question budget is used). An unanswered attempt is returned again, so the call is safe to repeat."""
    now = now or datetime.now(UTC)
    a = conn.execute("SELECT * FROM assessments WHERE id = %s FOR UPDATE", (assessment_id,)).fetchone()
    rows = conn.execute("SELECT id, score, selection FROM attempts WHERE assessment_id = %s ORDER BY id",
                        (assessment_id,)).fetchall()
    pending = [r for r in rows if r["score"] is None]
    if pending:
        return pending[0]["id"]
    budget = min(a["selection_params"].get("n", settings.diagnostic_max_questions), settings.diagnostic_max_questions)
    if len(rows) >= budget:
        return None
    params = learner.load_params(conn, settings.learner_params_version)
    graph = load_graph(conn, a["taxonomy_version_id"])
    scope = scope_concepts(conn, graph, a["scope"])
    results = {r["selection"]["concept_id"]: r["score"] >= 0.5 for r in rows}
    unavailable = set(a["selection_params"].get("unavailable", []))
    dedup = get_threshold(conn, settings, "dedup_stem_cosine", models.model_id("embed"))["value"]
    rng = random.Random(assessment_id * 1009 + len(rows))
    for c in diagnostic_frontier(graph, scope, results, unavailable):
        table = concept_table(conn, a["student_id"], graph, [c], params, now)
        _, m, r = table[c]
        choice = Choice(c, None, priority(m, r), m, r)
        got = _try_concept(conn, models, settings, a, choice, list(bank.GEN_TYPES), params, now, dedup, rng,
                           difficulty="medium", type_order=list(bank.GEN_TYPES))   # no medium: any difficulty, closest p
        if got is not None:
            return _insert_attempt(conn, assessment_id, a["student_id"], *got)
        unavailable.add(c)
        conn.execute("UPDATE assessments SET selection_params = selection_params || %s WHERE id = %s",
                     (Jsonb({"unavailable": sorted(unavailable)}), assessment_id))
    return None


# --- Create -----------------------------------------------------------------------------------------------------------------------

def create_assessment(conn: psycopg.Connection, models: Models, settings: Settings, student_id: int, course_id: int,
                      kind: str, scope: dict, n: int, types: list[str] | None = None,
                      now: datetime | None = None, counts: dict[str, int] | None = None) -> tuple[int, list[int]]:
    """One transaction's worth of work: the assessment row (taxonomy version + selection params) and its first attempts.
    Returns (assessment id, attempt ids). Raises AssessmentNotAllowed (409) or SelectionError (422).

    With `counts` ({mcq, msq, numeric}: questions per type; quiz and exam only) the attempts are the questions the
    bank already had, and a `generate_questions` job is queued for the rest (ondemand.py). Nothing is generated here."""
    if kind not in KINDS:
        raise SelectionError(f"unknown assessment kind {kind!r}")
    if counts is not None and kind not in ("quiz", "exam"):
        raise SelectionError("question counts are for a quiz or an exam")
    course = courses.get_course(conn, course_id)
    if course["state"] not in courses.ASSESSMENT_STATES:
        raise AssessmentNotAllowed(f"course is {course['state']}; assessments need a ready course")
    version_id = course["active_taxonomy_version_id"]
    if not conn.execute("SELECT 1 FROM students WHERE id = %s", (student_id,)).fetchone():
        raise SelectionError(f"student {student_id} does not exist")
    dedup = get_threshold(conn, settings, "dedup_stem_cosine", models.model_id("embed"))
    policy = {"quiz": "adaptive", "exam": "exam", "diagnostic": "diagnostic", "microcheck": "adaptive_no_substitution"}[kind]
    if counts is not None:
        policy, n, types = "on_demand", sum(counts.values()), [t for t in bank.GEN_TYPES if counts.get(t)]
    n_eff = min(n, settings.diagnostic_max_questions) if kind == "diagnostic" else n
    sel_params = {"policy": policy, "n": n_eff, "types": types, "p_target": P_TARGET, "p_band": list(P_BAND),
                  "priority": {"weak": W_WEAK, "due": W_DUE}, "prerequisite_m": PREREQ_M,
                  "prerequisite_substitution": kind == "quiz" and counts is None, "dedup_stem_cosine": dedup["value"],
                  "dedup_threshold_id": dedup["id"], "learner_params_version": settings.learner_params_version,
                  "verify_min_level": int(settings.verify_min_level), "max_repeat_per_concept": math.ceil(n_eff / 3),
                  "diagnostic_max_questions": settings.diagnostic_max_questions if kind == "diagnostic" else None}
    if counts is not None:
        sel_params.update(counts={t: int(counts.get(t, 0)) for t in bank.GEN_TYPES}, max_repeat_per_concept=None)
    graph = load_graph(conn, version_id)
    scope_concepts(conn, graph, scope)                      # validates the scope before anything is written
    aid = conn.execute(
        """INSERT INTO assessments (student_id, course_id, taxonomy_version_id, kind, scope, selection_params)
           VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
        (student_id, course_id, version_id, kind, Jsonb(scope), Jsonb(sel_params))).fetchone()["id"]
    if counts is not None:
        from app.assessment import ondemand  # ondemand builds on this module
        made, queued = ondemand.plan(conn, models, settings, aid, now)
        if not made and not queued:
            raise SelectionError("the chosen material has no content these question types can be written from")
        return aid, made
    if kind == "diagnostic":
        first = diagnostic_next(conn, models, settings, aid, now)
        made = [first] if first else []
    else:
        made = next_questions(conn, models, settings, aid, n_eff, types=types, now=now)
    if not made:
        raise SelectionError("no servable question is available for this scope yet; questions are being written, try again shortly")
    return aid, made


def assessment_questions(conn: psycopg.Connection, assessment_id: int) -> list[QuestionOut]:
    """Every question of an assessment so far, in the order they were added."""
    return [question_out(conn, r["id"]) for r in conn.execute(
        "SELECT id FROM attempts WHERE assessment_id = %s ORDER BY id", (assessment_id,))]


# --- Student-facing view of an attempt ----------------------------------------------------------------------------------------

def question_out(conn: psycopg.Connection, attempt_id: int) -> QuestionOut:
    r = conn.execute(
        """SELECT a.id, a.rendered_stem, a.selection, q.id AS qid, q.type, q.options, q.difficulty_label, v.level,
                  a.assessment_id, a.score FROM attempts a JOIN questions q ON q.id = a.question_id
           JOIN verifications v ON v.id = q.verification_id WHERE a.id = %s""", (attempt_id,)).fetchone()
    version = conn.execute("SELECT taxonomy_version_id AS v FROM assessments WHERE id = %s", (r["assessment_id"],)).fetchone()["v"]
    names = [x["name"] for x in conn.execute(
        """SELECT c.name FROM question_concepts qc JOIN concepts c ON c.id = qc.concept_id
           WHERE qc.question_id = %s AND c.taxonomy_version_id = %s ORDER BY qc.weight DESC, c.id""",
        (r["qid"], version))]
    for_name = None
    if r["selection"].get("for_concept_id"):
        for_name = conn.execute("SELECT name FROM concepts WHERE id = %s", (r["selection"]["for_concept_id"],)).fetchone()["name"]
    unit_ids = [x["unit_id"] for x in conn.execute(
        "SELECT unit_id FROM question_sources WHERE question_id = %s ORDER BY unit_id", (r["qid"],))]
    cites = grounding.build_citations(conn, unit_ids)
    sources = [cites[u].model_copy(update={"excerpt": "", "linked": []}) for u in unit_ids if u in cites]
    return QuestionOut(
        attempt_id=r["id"], question_id=r["qid"], type=r["type"], stem=r["rendered_stem"],
        options=[o["text"] for o in r["options"]] if r["options"] else None, concept_names=names,
        difficulty=r["difficulty_label"], verification_level=VerificationLevel(r["level"]),
        prerequisite_check=bool(r["selection"].get("prerequisite_check")), for_concept=for_name,
        answered=r["score"] is not None, sources=sources)
