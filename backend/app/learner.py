"""Deterministic learner model: logistic ability per (student, concept) with uncertainty (EKF-style update,
weighted multi-concept evidence), forgetting, bounded half-life updates, prerequisite prior, passive exposure,
schedule and replay. Every change to `student_concepts` is written together with a `learner_events` row in the
same transaction. No LLM calls. SPEC §9.

The pure functions (`update`, `prior`, `retention`, ...) take plain values so the self-check and the tests need no
database. The database functions (`apply_observation`, `apply_passive`, `ensure_states`, `set_self_ratings`,
`replay`) lock the rows they touch, write the event and the projection together, and never commit: the caller owns
the transaction (they open a savepoint, so a failure inside leaves nothing behind).

Run `python -m app.learner` for the self-check.
"""

import math
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta

import psycopg
from psycopg.types.json import Jsonb

# SPEC §9 constants that are part of the rules, not of the tunable parameter set.
RATIO_MIN, RATIO_MAX = 0.7, 1.6      # bounds on one half-life step
PRIOR_PREREQ_OFFSET = 0.5            # theta0 = confidence-weighted prerequisite theta_eff - 0.5
PRIOR_RATING_SCALE = 0.75            # theta0 = (rating - 3) * 0.75
PRIOR_RATING_VAR = 0.8               # var0 multiplier when the prior comes from a self-rating
DUE_RETENTION = 0.7                  # a concept is due when R drops to 0.7
EVENT_KINDS = ("observation", "passive", "prior", "self_rating", "migration")


def sigmoid(x: float) -> float:
    x = max(-35.0, min(35.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def load_params(conn: psycopg.Connection, version: int) -> dict:
    row = conn.execute("SELECT params FROM learner_params WHERE version = %s", (version,)).fetchone()
    if row is None:
        raise LookupError(f"learner_params version {version} does not exist")
    return row["params"]


@dataclass(frozen=True)
class State:
    """One row of student_concepts."""
    theta: float
    var: float
    n: int
    h: float                              # half-life, days
    last: datetime | None
    exposure: int = 0
    self_rating: int | None = None


def retention(h: float, last: datetime | None, now: datetime, r_first: float | None = None) -> float:
    """R = 2^(-days/h). With no practice yet R = 1 (mastery display) or `r_first` when given."""
    if last is None:
        return 1.0 if r_first is None else r_first
    days = max(0.0, (now - last).total_seconds() / 86400.0)
    return 2.0 ** (-days / h)


def mastery(state: State, params: dict, now: datetime | None = None) -> float:
    """m = sigmoid(theta_eff), theta_eff = theta - lambda * (1 - R)."""
    r = retention(state.h, state.last, now or datetime.now(UTC))
    return sigmoid(state.theta - params["lambda"] * (1.0 - r))


def confidence(state: State, params: dict) -> float:
    return max(0.0, min(1.0, 1.0 - state.var / params["var0"]))


# --- Carryover across taxonomy versions (SPEC §6.3) ---------------------------------------------------

def merge_states(states: list[State], params: dict) -> State:
    """k old concepts -> 1 new. theta is the precision-weighted mean. var = min(var0, 1/sum(1/var_i) +
    variance of the theta_i): disagreement between the merged concepts adds uncertainty. h = min h_i,
    n = sum n_i, last = latest."""
    if len(states) == 1:
        return states[0]
    precision = sum(1.0 / s.var for s in states)
    theta = sum(s.theta / s.var for s in states) / precision
    mean = sum(s.theta for s in states) / len(states)
    spread = sum((s.theta - mean) ** 2 for s in states) / len(states)
    lasts = [s.last for s in states if s.last is not None]
    return State(theta=theta, var=min(params["var0"], 1.0 / precision + spread), n=sum(s.n for s in states),
                 h=min(s.h for s in states), last=max(lasts) if lasts else None,
                 exposure=sum(s.exposure for s in states),
                 self_rating=next((s.self_rating for s in states if s.self_rating is not None), None))


def split_state(state: State, weight: float, params: dict) -> State:
    """1 old -> k new with share `weight`: theta copied, var = min(var0, var / weight) (less evidence per
    part), n = round(n * weight), h and last copied."""
    return replace(state, var=min(params["var0"], state.var / weight), n=round(state.n * weight))


# --- Pure rules (SPEC §9) -----------------------------------------------------------------------------

def theta_eff(state: State, params: dict, now: datetime) -> float:
    """theta_eff = theta - lambda * (1 - R). With no practice yet R = 1, so theta_eff = theta."""
    return state.theta - params["lambda"] * (1.0 - retention(state.h, state.last, now))


def grown_var(state: State, params: dict, now: datetime) -> float:
    """Uncertainty grows with time since the last practice: var <- min(var0, var + q * days)."""
    if state.last is None:
        return state.var
    days = max(0.0, (now - state.last).total_seconds() / 86400.0)
    return min(params["var0"], state.var + params["q_per_day"] * days)


def normalize(weights: dict[int, float]) -> dict[int, float]:
    total = sum(weights.values())
    if not weights or total <= 0:
        raise ValueError("a question needs at least one concept weight")
    return {c: w / total for c, w in weights.items()}


def predict(weights: dict[int, float], states: dict[int, State], b: float, params: dict, now: datetime) -> float:
    """p = sigmoid(sum_c w_c * theta_eff_c - b), weights normalised to sum 1."""
    w = normalize(weights)
    return sigmoid(sum(w[c] * theta_eff(states[c], params, now) for c in w) - b)


def strength(qtype: str, params: dict) -> float:
    """Evidence strength s: mcq/numeric 1.0, short answer (LLM-marked) 0.8. Same in every assessment kind."""
    return params["s_short"] if qtype == "short" else params["s_mcq_numeric"]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class Update:
    states: dict[int, State]          # new state per concept
    b: float                          # new item difficulty
    var_b: float
    p: float                          # predicted probability used by the update
    evidence: dict[int, float]        # e_c = s * w_c


def update(states: dict[int, State], weights: dict[int, float], b: float, var_b: float, y: float, s: float,
           params: dict, now: datetime) -> Update:
    """One approximate Bayesian (EKF) step on the logistic model for a question with concept `weights`.

    Blame is split by tag weight and current uncertainty (K_c = var_c * g * w_c / S): a well-known concept
    moves little, an uncertain one moves more, and weaker evidence (lower s) moves every concept less.
    Every K_c >= 0, so the direction of each change follows the sign of (y - p)."""
    w = normalize(weights)
    grown = {c: grown_var(states[c], params, now) for c in w}
    p = predict(w, states, b, params, now)
    g = p * (1.0 - p)
    big_s = max(1e-12, sum((g * w[c]) ** 2 * grown[c] for c in w) + g * g * var_b + g / s)
    out: dict[int, State] = {}
    for c in sorted(w):
        st = states[c]
        h_c = g * w[c]
        k = grown[c] * h_c / big_s
        theta = st.theta + _clamp(k * (y - p), -params["delta_theta_max"], params["delta_theta_max"])
        var = max(params["var_min"], grown[c] * (1.0 - k * h_c))
        r = retention(st.h, st.last, now, params["r_first"])        # R at the time of the observation
        e = s * w[c]
        if y >= 0.5:
            ratio = 1.0 + params["a_up"] * e * (2.0 * y - 1.0) * (1.0 - r)
        else:
            ratio = 1.0 - params["a_down"] * e * (1.0 - 2.0 * y) * r
        ratio = _clamp(ratio, RATIO_MIN, RATIO_MAX)
        h = _clamp(st.h * ratio, params["h_min"], params["h_max"])
        out[c] = replace(st, theta=theta, var=var, n=st.n + 1, h=h, last=now)
    k_b = var_b * g / big_s
    new_b = b - k_b * (y - p)
    new_var_b = max(params["var_b_min"], var_b * (1.0 - k_b * g))
    return Update(out, new_b, new_var_b, p, {c: s * w[c] for c in sorted(w)})


def prior(prereqs: list[State], self_rating: int | None, params: dict, now: datetime) -> tuple[State, str]:
    """Cold-start state for a concept with no row. Returns (state, source).

    1. Some accepted prerequisite has n > 0: theta0 = confidence-weighted mean of their theta_eff - 0.5, var = var0.
    2. Else a self-rating: theta0 = (rating - 3) * 0.75, var = 0.8 * var0.
    3. Else theta0 = 0, var = var0. In every case h = h0."""
    practiced = [p for p in prereqs if p.n > 0]
    if practiced:
        conf = [confidence(p, params) for p in practiced]
        if sum(conf) <= 0:
            conf = [1.0] * len(practiced)
        theta = sum(c * theta_eff(p, params, now) for c, p in zip(conf, practiced, strict=True)) / sum(conf)
        return State(theta - PRIOR_PREREQ_OFFSET, params["var0"], 0, params["h0"], None, 0, self_rating), "prereq"
    if self_rating is not None:
        return (State((self_rating - 3) * PRIOR_RATING_SCALE, PRIOR_RATING_VAR * params["var0"], 0, params["h0"],
                      None, 0, self_rating), "self_rating")
    return State(0.0, params["var0"], 0, params["h0"], None, 0, None), "default"


def due_at(state: State) -> datetime | None:
    """When R drops to 0.7: last + h * log2(1 / 0.7). Never practiced = no due date."""
    if state.last is None:
        return None
    return state.last + timedelta(days=state.h * math.log2(1.0 / DUE_RETENTION))


def schedule(states: dict[int, State], params: dict, now: datetime, exam_date: date | None = None,
             daily_minutes: int = 60) -> list[tuple[int, date]]:
    """Order concepts by due date, then by lowest mastery. With an exam date, spread the due items evenly over the
    remaining days, at most daily_minutes/4 concepts per day. Returns (concept_id, day) pairs."""
    today = now.date()
    due = sorted(((c, due_at(s) or now) for c, s in states.items()),
                 key=lambda x: (x[1], mastery(states[x[0]], params, now), x[0]))
    if exam_date is None or exam_date <= today:
        return [(c, max(today, d.date())) for c, d in due]
    days = (exam_date - today).days
    cap = max(1, daily_minutes // 4)
    per_day = min(cap, max(1, math.ceil(len(due) / days))) if due else cap
    return [(c, today + timedelta(days=min(days - 1, i // per_day))) for i, (c, _) in enumerate(due)]


# --- Snapshots: what an event stores ------------------------------------------------------------------------

def snapshot(s: State) -> dict:
    return {"theta": s.theta, "theta_var": s.var, "half_life_days": s.h, "n_obs": s.n, "exposure": s.exposure,
            "last_practiced": s.last.isoformat() if s.last else None, "self_rating": s.self_rating}


def from_snapshot(d: dict) -> State:
    return State(d["theta"], d["theta_var"], d["n_obs"], d["half_life_days"],
                 datetime.fromisoformat(d["last_practiced"]) if d.get("last_practiced") else None,
                 d.get("exposure", 0), d.get("self_rating"))


def _row_state(r: dict) -> State:
    return State(r["theta"], r["theta_var"], r["n_obs"], r["half_life_days"], r["last_practiced"], r["exposure"],
                 r["self_rating"])


# --- Database: every state change is one event plus one projection write --------------------------------------

def load_states(conn: psycopg.Connection, student_id: int, concept_ids: list[int], *, lock: bool = False
                ) -> dict[int, State]:
    rows = conn.execute("SELECT * FROM student_concepts WHERE student_id = %s AND concept_id = ANY(%s)"
                        " ORDER BY concept_id" + (" FOR UPDATE" if lock else ""), (student_id, sorted(concept_ids)))
    return {r["concept_id"]: _row_state(r) for r in rows.fetchall()}


def _prereq_states(conn: psycopg.Connection, student_id: int, concept_ids: list[int]) -> dict[int, list[State]]:
    rows = conn.execute(
        """SELECT p.dst AS for_concept, sc.* FROM prerequisites p
           JOIN student_concepts sc ON sc.concept_id = p.src AND sc.student_id = %s
           WHERE p.dst = ANY(%s) ORDER BY p.dst, p.src""", (student_id, concept_ids)).fetchall()
    out: dict[int, list[State]] = {}
    for r in rows:
        out.setdefault(r["for_concept"], []).append(_row_state(r))
    return out


def current_states(conn: psycopg.Connection, student_id: int, concept_ids: list[int], params: dict, now: datetime,
                   ratings: dict[int, int] | None = None) -> dict[int, tuple[State, bool]]:
    """State per concept without writing anything: the stored row, or the cold-start prior a new row would get.
    The bool says whether the row exists."""
    have = load_states(conn, student_id, concept_ids)
    missing = [c for c in concept_ids if c not in have]
    pre = _prereq_states(conn, student_id, missing) if missing else {}
    out: dict[int, tuple[State, bool]] = {c: (s, True) for c, s in have.items()}
    for c in missing:
        out[c] = (prior(pre.get(c, []), (ratings or {}).get(c), params, now)[0], False)
    return out


def _commit(conn: psycopg.Connection, student_id: int, concept_id: int, before: State | None, after: State, kind: str,
            params_version: int, *, attempt_id: int | None = None, answer_id: int | None = None,
            weight: float | None = None, extra: dict | None = None) -> None:
    """The only writer of student_concepts: the event and the projection row go in together."""
    after_doc = {**snapshot(after), **(extra or {})}
    ev = conn.execute(
        """INSERT INTO learner_events (student_id, concept_id, kind, attempt_id, answer_id, evidence_weight, before,
                                       after, params_version)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (student_id, concept_id, kind, attempt_id, answer_id, weight,
         Jsonb(snapshot(before)) if before else None, Jsonb(after_doc), params_version)).fetchone()["id"]
    conn.execute(
        """INSERT INTO student_concepts (student_id, concept_id, theta, theta_var, n_obs, exposure, half_life_days,
                                         last_practiced, self_rating, last_event_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (student_id, concept_id) DO UPDATE SET
               theta = EXCLUDED.theta, theta_var = EXCLUDED.theta_var, n_obs = EXCLUDED.n_obs,
               exposure = EXCLUDED.exposure, half_life_days = EXCLUDED.half_life_days,
               last_practiced = EXCLUDED.last_practiced, self_rating = EXCLUDED.self_rating,
               last_event_id = EXCLUDED.last_event_id""",
        (student_id, concept_id, after.theta, after.var, after.n, after.exposure, after.h, after.last,
         after.self_rating, ev))


def _lock_student(conn: psycopg.Connection, student_id: int) -> None:
    """Serialise learner writes of one student (two tabs, a chat turn and a quiz answer at once)."""
    if conn.execute("SELECT 1 FROM students WHERE id = %s FOR UPDATE", (student_id,)).fetchone() is None:
        raise LookupError(f"student {student_id} does not exist")


def ensure_states(conn: psycopg.Connection, student_id: int, concept_ids: list[int], params_version: int,
                  params: dict, now: datetime) -> dict[int, State]:
    """Create the cold-start row (event kind `prior`) for every concept that has none. Returns all states."""
    concept_ids = sorted(set(concept_ids))
    with conn.transaction():
        _lock_student(conn, student_id)
        have = load_states(conn, student_id, concept_ids, lock=True)
        for c in [c for c in concept_ids if c not in have]:
            pre = _prereq_states(conn, student_id, [c]).get(c, [])
            st, source = prior(pre, None, params, now)
            _commit(conn, student_id, c, None, st, "prior", params_version, extra={"prior_source": source})
            have[c] = st
    return have


def set_self_ratings(conn: psycopg.Connection, student_id: int, ratings: dict[int, int], params_version: int,
                     params: dict, now: datetime) -> None:
    """Intake. A new concept gets its prior from the rating (unless a practiced prerequisite decides, SPEC §9);
    an existing row only records the rating. Event kind `self_rating` either way; theta of an existing row is
    never changed by a rating."""
    with conn.transaction():
        _lock_student(conn, student_id)
        have = load_states(conn, student_id, list(ratings), lock=True)
        for c in sorted(ratings):
            rating = ratings[c]
            if not 1 <= rating <= 5:
                raise ValueError(f"self-rating must be 1..5, got {rating}")
            if c in have:
                _commit(conn, student_id, c, have[c], replace(have[c], self_rating=rating), "self_rating",
                        params_version)
            else:
                pre = _prereq_states(conn, student_id, [c]).get(c, [])
                st, source = prior(pre, rating, params, now)
                _commit(conn, student_id, c, None, st, "self_rating", params_version, extra={"prior_source": source})


@dataclass(frozen=True)
class Observation:
    p: float
    before: dict[int, State]
    after: dict[int, State]
    b_before: float
    b_after: float


def apply_observation(conn: psycopg.Connection, student_id: int, attempt_id: int, question_id: int,
                      weights: dict[int, float], y: float, qtype: str, params_version: int, params: dict,
                      now: datetime) -> Observation:
    """Grade -> learner update. Locks the student and the question, creates missing priors, runs `update`, writes one
    `observation` event per concept plus the projection, and recalibrates the item's b. One savepoint: all or nothing."""
    if not 0.0 <= y <= 1.0:
        raise ValueError("score must be in [0, 1]")
    w = normalize(weights)
    with conn.transaction():
        ensure_states(conn, student_id, list(w), params_version, params, now)
        q = conn.execute("SELECT b, b_var, b_n FROM questions WHERE id = %s FOR UPDATE", (question_id,)).fetchone()
        states = load_states(conn, student_id, list(w), lock=True)
        up = update(states, w, q["b"], q["b_var"], y, strength(qtype, params), params, now)
        for c in sorted(w):
            _commit(conn, student_id, c, states[c], up.states[c], "observation", params_version,
                    attempt_id=attempt_id, weight=up.evidence[c],
                    extra={"inputs": {"y": y, "s": strength(qtype, params), "p": up.p, "w": w[c],
                                      "question_id": question_id, "b_before": q["b"], "b_after": up.b}})
        conn.execute("UPDATE questions SET b = %s, b_var = %s, b_n = b_n + 1 WHERE id = %s",
                     (up.b, up.var_b, question_id))
    return Observation(up.p, states, up.states, q["b"], up.b)


def apply_passive(conn: psycopg.Connection, student_id: int, answer_id: int, concept_ids: list[int],
                  params_version: int, params: dict, now: datetime) -> None:
    """Passive exposure (event `passive`): exposure += 1. theta, var and h never change."""
    if not concept_ids:
        return
    with conn.transaction():
        states = ensure_states(conn, student_id, concept_ids, params_version, params, now)
        states = load_states(conn, student_id, list(states), lock=True)
        for c in sorted(states):
            _commit(conn, student_id, c, states[c], replace(states[c], exposure=states[c].exposure + 1), "passive",
                    params_version, answer_id=answer_id)


# --- Replay ---------------------------------------------------------------------------------------------------

def replay(conn: psycopg.Connection, student_id: int, concept_ids: list[int] | None = None
           ) -> tuple[dict[int, State], dict[int, int], list[str]]:
    """Rebuild the projection from learner_events in id order. Returns (states, last event id per concept, problems).

    Each event's `before` must equal the state the previous event left for that concept (a chain with no gap),
    and each `after` becomes the state. A broken link is reported in `problems`."""
    q = "SELECT * FROM learner_events WHERE student_id = %s"
    args: list = [student_id]
    if concept_ids is not None:
        q += " AND concept_id = ANY(%s)"
        args.append(concept_ids)
    states: dict[int, State] = {}
    last_id: dict[int, int] = {}
    problems: list[str] = []
    for ev in conn.execute(q + " ORDER BY id", args):
        c = ev["concept_id"]
        if ev["before"] is None:
            if c in states:
                problems.append(f"event {ev['id']}: concept {c} already has state but the event has no `before`")
        elif c not in states:
            problems.append(f"event {ev['id']}: concept {c} has `before` but no earlier event")
        elif from_snapshot(ev["before"]) != states[c]:
            problems.append(f"event {ev['id']}: `before` does not match the state left by event {last_id[c]}")
        states[c] = from_snapshot(ev["after"])
        last_id[c] = ev["id"]
    return states, last_id, problems


def replay_mismatches(conn: psycopg.Connection, student_id: int) -> list[str]:
    """Empty list = replaying the events reproduces student_concepts exactly (same rows, same values, same
    last_event_id)."""
    states, last_id, problems = replay(conn, student_id)
    stored = {r["concept_id"]: r for r in conn.execute("SELECT * FROM student_concepts WHERE student_id = %s",
                                                       (student_id,))}
    for c in sorted(set(states) | set(stored)):
        if c not in stored:
            problems.append(f"concept {c}: events exist but no projection row")
        elif c not in states:
            problems.append(f"concept {c}: projection row has no events")
        elif _row_state(stored[c]) != states[c]:
            problems.append(f"concept {c}: projection {_row_state(stored[c])} != replay {states[c]}")
        elif stored[c]["last_event_id"] != last_id[c]:
            problems.append(f"concept {c}: last_event_id {stored[c]['last_event_id']} != {last_id[c]}")
    return problems


# --- Self-check ---------------------------------------------------------------------------------------------------

PARAMS_V1 = {"var0": 1.0, "var_min": 0.05, "q_per_day": 0.02, "delta_theta_max": 0.6, "lambda": 1.0, "h0": 2.0,
             "h_min": 1.0, "h_max": 60.0, "a_up": 0.6, "a_down": 0.3, "r_first": 0.5, "s_mcq_numeric": 1.0,
             "s_short": 0.8, "var_b0": 1.0, "var_b_min": 0.05}


def _self_check() -> None:
    params = PARAMS_V1
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    fresh = State(0.0, params["var0"], 0, params["h0"], None)

    for y, label in ((1.0, "correct"), (0.0, "wrong")):
        st, b, vb = fresh, -1.0, params["var_b0"]          # an easy item
        m0, prev_var = mastery(st, params, t0), st.var
        for i in range(20):
            now = t0 + timedelta(seconds=i)                 # same instant: no uncertainty growth between steps
            h_before = st.h
            up = update({1: st}, {1: 1.0}, b, vb, y, 1.0, params, now)
            st, b, vb = up.states[1], up.b, up.var_b
            assert st.var <= prev_var + 1e-12, "var must not grow with evidence"
            assert params["h_min"] <= st.h <= params["h_max"]
            assert RATIO_MIN - 1e-9 <= st.h / h_before <= RATIO_MAX + 1e-9, "half-life step ratio out of bounds"
            prev_var = st.var
        m1 = mastery(st, params, t0 + timedelta(seconds=20))
        if y == 1.0:
            assert m1 > m0, "20 correct answers must raise mastery"
        else:
            assert m1 < m0, "20 wrong answers must lower mastery"
        # the item: answered correctly by a student we believe weak -> easier (b down); wrong -> harder (b up)
        up = update({1: fresh}, {1: 1.0}, 0.0, params["var_b0"], y, 1.0, params, t0)
        assert (up.b < 0.0) if y == 1.0 else (up.b > 0.0), "b must move toward the evidence"
    print("learner self-check passed")


if __name__ == "__main__":
    _self_check()
