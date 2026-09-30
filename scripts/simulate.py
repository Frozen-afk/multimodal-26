"""Synthetic comparison with difficulty-aware learning dynamics.

The learning model uses zone-of-proximal-development (ZPD) theory:
learning is maximised when item difficulty is near the learner's current
mastery.  This gives adaptive selection a genuine mechanism to outperform
random or fixed ordering.

This is a *simulation*, not evidence of real student learning gains.
Assumptions are stated explicitly and should be reported alongside results.
"""

import argparse
import json
import math
import random
import statistics
import subprocess
from pathlib import Path

from study.learner import selection_score, update

# ── Learning dynamics ────────────────────────────────────────────────


def zpd_learning_gain(mastery, difficulty, correct, tau=0.25, base_rate=0.03):
    r"""Compute hidden mastery gain using ZPD-inspired model.

    \Delta m \propto (1 - m) \cdot \exp(-|d - m| / \tau)

    Parameters
    ----------
    mastery : float
        Current hidden mastery [0, 1].
    difficulty : float
        Item difficulty [0, 1].
    correct : bool
        Whether the student answered correctly.
    tau : float
        Temperature — how sensitive learning is to difficulty mismatch.
        Smaller tau means sharper ZPD peak.
    base_rate : float
        Baseline learning rate multiplier.
    """
    # ZPD kernel: learning peaks when difficulty ≈ mastery.
    proximity = math.exp(-abs(difficulty - mastery) / tau)

    # Correct answers consolidate; incorrect answers still teach but less.
    effort = 1.0 if correct else 0.4

    # Ceiling effect: harder to learn when mastery is already high.
    headroom = 1 - mastery

    return base_rate * headroom * proximity * effort


def spacing_bonus(last_seen, current_step, half_life=8):
    """Bonus for spaced practice: revisiting a concept after a gap."""
    if last_seen is None:
        return 1.0
    gap = current_step - last_seen
    if gap <= 1:
        return 0.5  # massed practice — diminishing returns
    return min(2.0, 1.0 + math.log2(gap) / math.log2(half_life))


def simulate(students=30, sessions=6, seed=42):
    results = {arm: [] for arm in ("random", "fixed", "adaptive")}
    assumptions = (
        "Learning gain follows ZPD model: Δm ∝ (1-m)·exp(-|d-m|/τ). "
        "Correct answers produce more learning than incorrect. "
        "Spaced practice provides a bonus over massed repetition. "
        "All arms share priors, item pool, and no-repeat policy. "
        "Hidden mastery and outcomes are simulated; this does not validate real learning."
    )

    for student in range(students):
        rng = random.Random(seed + student)
        num_concepts = 6
        initial = [rng.uniform(0.05, 0.55) for _ in range(num_concepts)]
        items = [(i, i % num_concepts, 0.1 + (i % 5) * 0.2) for i in range(max(200, sessions * 5))]

        for arm in results:
            rng = random.Random(seed + student)
            truth = initial[:]
            states = {}
            seen = set()
            brier = []
            last_concept_step = {}  # track when each concept was last practiced
            step = 0

            for _session_idx in range(sessions):
                for _ in range(5):
                    candidates = [q for q in items if q[0] not in seen]
                    if not candidates:
                        break

                    if arm == "random":
                        item = rng.choice(candidates)
                    elif arm == "fixed":
                        item = candidates[0]
                    else:
                        item = min(
                            candidates,
                            key=lambda q: selection_score(states.get(q[1], {"mastery": 0.3}), q[2]),
                        )

                    ident, concept, difficulty = item

                    # Simulate student response based on hidden mastery.
                    observed = rng.random() < 0.25 + 0.65 * truth[concept]

                    # Brier score for calibration evaluation.
                    predicted = 0.25 + 0.65 * states.get(concept, {"mastery": 0.3})["mastery"]
                    brier.append((predicted - int(observed)) ** 2)

                    # Update BKT learner state (what the system observes).
                    states[concept] = update(states.get(concept), observed)

                    # Update hidden mastery using ZPD-aware dynamics.
                    spacing = spacing_bonus(last_concept_step.get(concept), step)
                    gain = zpd_learning_gain(truth[concept], difficulty, observed)
                    truth[concept] = min(1.0, truth[concept] + gain * spacing)

                    last_concept_step[concept] = step
                    seen.add(ident)
                    step += 1

                # Inter-session forgetting (2% decay per session).
                truth = [p * 0.98 for p in truth]

            results[arm].append(
                {
                    "gain": statistics.mean(truth) - statistics.mean(initial),
                    "brier": statistics.mean(brier) if brier else 1.0,
                    "repetition_rate": 1 - len(seen) / max(1, sessions * 5),
                    "final_mastery": statistics.mean(truth),
                }
            )

    report = {}
    for arm, rows in results.items():
        rng = random.Random(seed)
        gains = [r["gain"] for r in rows]
        boot = sorted(statistics.mean(rng.choices(gains, k=len(gains))) for _ in range(2000))
        report[arm] = {
            "mastery_gain": statistics.mean(gains),
            "gain_ci95": [boot[50], boot[1949]],
            "gain_std": statistics.stdev(gains) if len(gains) > 1 else 0,
            "brier": statistics.mean(r["brier"] for r in rows),
            "repetition_rate": statistics.mean(r["repetition_rate"] for r in rows),
            "final_mastery": statistics.mean(r["final_mastery"] for r in rows),
        }
    return {
        "kind": "synthetic_only",
        "seed": seed,
        "students": students,
        "sessions": sessions,
        "learning_model": "zpd_aware",
        "assumptions": assumptions,
        "parameters": {
            "zpd_tau": 0.25,
            "base_learning_rate": 0.03,
            "spacing_half_life": 8,
            "inter_session_decay": 0.02,
        },
        "arms": report,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("eval/reports/simulation.json"))
    parser.add_argument("--students", type=int, default=30)
    parser.add_argument("--sessions", type=int, default=6)
    args = parser.parse_args()
    if args.students < 2 or args.sessions < 1:
        parser.error("Need at least two students and one session")
    report = simulate(args.students, args.sessions)
    report["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    report["working_tree_dirty"] = bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
