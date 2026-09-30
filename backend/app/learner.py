"""Deterministic learner model: logistic ability per (student, concept) with
uncertainty (EKF-style update, weighted multi-concept evidence), forgetting,
bounded half-life updates, prerequisite prior, misconception evidence,
schedule. Every change writes a learner_events row. No LLM calls. SPEC §9.

Slice 2 implements only what taxonomy activation and the course map need: the parameter set, the
display formulas (mastery, confidence) and the state-carryover math for concept migrations (merge,
split). The update, prior, passive, schedule and replay rules are slice 3.
"""

import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import psycopg


def sigmoid(x: float) -> float:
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
