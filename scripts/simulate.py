"""Synthetic comparison, not evidence of real student learning gains."""

import argparse
import json
import random
import statistics
import subprocess
from pathlib import Path

from study.learner import selection_score, update


def simulate(students=30, sessions=6, seed=42):
    results = {arm: [] for arm in ("random", "fixed", "adaptive")}
    for student in range(students):
        rng = random.Random(seed + student)
        initial = [rng.uniform(0.05, 0.55) for _ in range(6)]
        rates = [rng.uniform(0.03, 0.15) for _ in range(6)]
        items = [(i, i % 6, 0.2 + (i % 4) * 0.2) for i in range(max(200, sessions * 5))]
        for arm in results:
            rng = random.Random(seed + student)
            truth, states, seen = initial[:], {}, set()
            brier = []
            for _ in range(sessions):
                for _ in range(5):
                    candidates = [q for q in items if q[0] not in seen]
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
                    observed = rng.random() < 0.25 + 0.65 * truth[concept]
                    predicted = 0.25 + 0.65 * states.get(concept, {"mastery": 0.3})["mastery"]
                    brier.append((predicted - int(observed)) ** 2)
                    states[concept] = update(states.get(concept), observed)
                    truth[concept] += rates[concept] * (1 - truth[concept])
                    seen.add(ident)
                truth = [p * 0.98 for p in truth]
            results[arm].append(
                {
                    "gain": statistics.mean(truth) - statistics.mean(initial),
                    "brier": statistics.mean(brier),
                    "repetition_rate": 1 - len(seen) / (sessions * 5),
                }
            )
    report = {}
    for arm, rows in results.items():
        rng = random.Random(seed)
        gains = [r["gain"] for r in rows]
        boot = sorted(statistics.mean(rng.choices(gains, k=len(gains))) for _ in range(1000))
        report[arm] = {
            "mastery_gain": statistics.mean(gains),
            "gain_ci95": [boot[25], boot[974]],
            "brier": statistics.mean(r["brier"] for r in rows),
            "repetition_rate": statistics.mean(r["repetition_rate"] for r in rows),
        }
    return {
        "kind": "synthetic_only",
        "seed": seed,
        "students": students,
        "sessions": sessions,
        "assumptions": "All arms share priors, item pool, learning dynamics and no-repeat policy. "
        "Hidden mastery and outcomes are simulated; this does not validate grading or real learning.",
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
