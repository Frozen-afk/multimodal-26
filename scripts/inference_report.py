"""Summarize real model timings already recorded by this installation.

Run from the repository root: python scripts/inference_report.py --limit 1000
Ollama timings appear for runs made after the timing-recording change was deployed.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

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


def summarize_answers(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["mode"], row["generator"], row["generator_version"], row["prompt_version"])].append(row)
    result = []
    for (mode, model, version, prompt), group in groups.items():
        values = [r["latency_ms"] for r in group if r["latency_ms"] is not None]
        result.append({"mode": mode, "generator": model, "generator_version": version, "prompt_version": prompt,
                       "samples": len(values), "refused": sum(r["refused"] for r in group),
                       "p50_ms": round(statistics.median(values)) if values else None,
                       "p95_ms": percentile(values, 0.95) if values else None})
    return result


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use an ISO timestamp, for example 2026-10-11T09:00:00+05:30") from error
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000, help="most recent model runs to inspect (default: 1000)")
    parser.add_argument("--since", type=timestamp, help="inclusive ISO start time; a missing offset means UTC")
    parser.add_argument("--until", type=timestamp, help="exclusive ISO end time")
    parser.add_argument("--json", type=Path, help="save summaries without questions, answers or credentials")
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 100_000:
        parser.error("--limit must be between 1 and 100000")
    with psycopg.connect(Settings().database_url, row_factory=dict_row) as conn:
        rows = conn.execute(
            """SELECT r.role, coalesce(p.name, '-') AS prompt, r.status, r.latency_ms,
                      r.tokens_in, r.params
               FROM model_runs r LEFT JOIN prompts p ON p.id = r.prompt_id
               WHERE (%s::timestamptz IS NULL OR r.created_at >= %s)
                 AND (%s::timestamptz IS NULL OR r.created_at < %s)
               ORDER BY r.id DESC LIMIT %s""", (args.since, args.since, args.until, args.until, args.limit)).fetchall()
        answers = conn.execute(
            """SELECT a.latency_ms, a.refused, coalesce(q.response_mode, 'legacy/unknown') AS mode,
                      coalesce(m.name, '-') AS generator, m.version AS generator_version, p.version AS prompt_version
               FROM answers a LEFT JOIN model_runs r ON r.id = a.generator_run_id
               LEFT JOIN model_configs m ON m.id = r.model_id LEFT JOIN prompts p ON p.id = r.prompt_id
               LEFT JOIN LATERAL (SELECT question.response_mode FROM chat_messages reply
                                  JOIN chat_messages question ON question.id = reply.question_id
                                  WHERE reply.answer_id = a.id AND reply.role = 'assistant'
                                  ORDER BY reply.id LIMIT 1) q ON true
               WHERE a.latency_ms IS NOT NULL AND (%s::timestamptz IS NULL OR a.created_at >= %s)
                 AND (%s::timestamptz IS NULL OR a.created_at < %s)
               ORDER BY a.id DESC LIMIT %s""", (args.since, args.since, args.until, args.until, args.limit)).fetchall()
    print(f"Latest {len(rows)} recorded model runs (wall time includes queue/load/network; load is Ollama's own timing)")
    print(f"{'role':8} {'prompt':25} {'n':>5} {'p50 ms':>9} {'p95 ms':>9} {'total s':>9} "
          f"{'load s':>8} {'invalid':>8} {'max in':>8}")
    for r in summarize(rows):
        print(f"{r['role'][:8]:8} {r['prompt'][:25]:25} {r['runs']:5} {r['p50_ms']:9} "
              f"{r['p95_ms']:9} {r['total_s']:9} {r['load_s']:8.1f} {r['invalid']:8} {r['max_in']:8}")
    print("\nRecorded chat end-to-end latency (includes retrieval, verification, optional practice and translation)")
    for r in summarize_answers(answers):
        print(f"{r['mode']:15} {r['generator']}@{r['generator_version']} prompt={r['prompt_version']} "
              f"n={r['samples']} refused={r['refused']} p50={r['p50_ms']}ms p95={r['p95_ms']}ms")
    if not answers:
        print("No measured chat answers in this window; no latency improvement can be inferred.")
    print("Compare matched questions/models/modes and similar GPU load in separate time windows; aggregate changes are not a controlled benchmark.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"since": args.since, "until": args.until, "limit": args.limit,
                                        "model_runs": summarize(rows), "chat_answers": summarize_answers(answers)},
                                       indent=2, default=str) + "\n")
        print(args.json)


if __name__ == "__main__":
    main()
