import math
from datetime import UTC, datetime


def bkt_update(p, correct, guess=0.25, slip=0.1, learn=0.15, weight=1.0):
    values = (p, guess, slip, learn, weight)
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or guess + slip >= 1:
        raise ValueError("invalid BKT parameters")
    if weight == 0:
        return p
    likelihood_known = 1 - slip if correct else slip
    likelihood_unknown = guess if correct else 1 - guess
    denominator = p * likelihood_known + (1 - p) * likelihood_unknown
    if denominator == 0:
        raise ValueError("impossible observation")
    posterior = p * likelihood_known / denominator
    tempered = p + weight * (posterior - p)
    return tempered + (1 - tempered) * weight * learn


def effective(state, timestamp=None):
    timestamp = timestamp or datetime.now(UTC)
    last = state.get("last_evidence_at")
    days = max(0, (timestamp - datetime.fromisoformat(last)).total_seconds() / 86400) if last else 0
    return state["mastery"] * math.exp(-days / state.get("stability_days", 3))


def update(state, correct, weight=1, guess=0.25, misconception=""):
    state = dict(state or {"mastery": 0.3, "attempts": 0, "correct": 0, "stability_days": 3})
    state["mastery"] = bkt_update(state["mastery"], correct, guess=guess, weight=weight)
    state["attempts"] += 1
    state["correct"] += int(correct)
    state["last_evidence_at"] = datetime.now(UTC).isoformat()
    state["stability_days"] = min(90, max(0.5, state["stability_days"] * (1.5 if correct else 0.6)))
    misconceptions = dict(state.get("misconceptions", {}))
    if misconception and not correct:
        misconceptions[misconception] = min(1, misconceptions.get(misconception, 0) + weight)
    state["misconceptions"] = misconceptions
    return state


def selection_score(state, difficulty, diagnostic=False, times_served=0):
    mastery = effective(state)
    return (times_served if diagnostic else 0) + mastery + abs(difficulty - max(0.2, mastery))
