"""Summarize real model timings already recorded by this installation.

Run from the repository root: python scripts/inference_report.py --limit 1000
Ollama timings appear for runs made after the timing-recording change was deployed.
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict

import psycopg
from app.config import Settings
from psycopg.rows import dict_row


def percentile(values: list[float], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return round(ordered[math.ceil(fraction * len(ordered)) - 1])


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["role"], row["prompt"])].append(row)
    result = []
    for (role, prompt), group in grouped.items():
        times = [r["latency_ms"] for r in group if r["latency_ms"] is not None]
        loads = [((r["params"] or {}).get("timing") or {}).get("load_duration", 0) / 1_000_000 for r in group]
        result.append({
            "role": role, "prompt": prompt, "runs": len(group),
            "p50_ms": round(statistics.median(times)) if times else 0,
            "p95_ms": percentile(times, 0.95), "total_s": round(sum(times) / 1000),
            "load_s": round(sum(loads) / 1000, 1),
            "invalid": sum(r["status"] == "invalid_output" for r in group),
            "max_in": max((r["tokens_in"] or 0 for r in group), default=0),
        })
    return sorted(result, key=lambda r: r["total_s"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000, help="most recent model runs to inspect (default: 1000)")
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 100_000:
        parser.error("--limit must be between 1 and 100000")
    with psycopg.connect(Settings().database_url, row_factory=dict_row) as conn:
        rows = conn.execute(
            """SELECT r.role, coalesce(p.name, '-') AS prompt, r.status, r.latency_ms,
                      r.tokens_in, r.params
               FROM model_runs r LEFT JOIN prompts p ON p.id = r.prompt_id
               ORDER BY r.id DESC LIMIT %s""", (args.limit,)).fetchall()
    print(f"Latest {len(rows)} recorded model runs (wall time includes queue/load/network; load is Ollama's own timing)")
    print(f"{'role':8} {'prompt':25} {'n':>5} {'p50 ms':>9} {'p95 ms':>9} {'total s':>9} "
          f"{'load s':>8} {'invalid':>8} {'max in':>8}")
    for r in summarize(rows):
        print(f"{r['role'][:8]:8} {r['prompt'][:25]:25} {r['runs']:5} {r['p50_ms']:9} "
              f"{r['p95_ms']:9} {r['total_s']:9} {r['load_s']:8.1f} {r['invalid']:8} {r['max_in']:8}")


if __name__ == "__main__":
    main()
