"""The whole Slice 5 chain on one database: calibrate every threshold on the calibration split, build the gold course,
calibrate sufficiency on it, run the heldout RAG evaluation (all four retrieval modes), the taxonomy metrics and the
simulated students, and write versioned JSON + Markdown results plus the report-ready system evaluation
(`report.py`: system_evaluation.json/.md, three CSV files and SVG charts).

    python eval/run_all.py --provider fake --database-url postgresql://... [--students 30]
    python eval/run_all.py --provider real --output eval/results/<run-name>   # models and database from the environment / .env

Every run writes into its own directory (default `eval/results/run_<UTC timestamp>_<provider>`); a directory that
already holds files is refused, so no result is overwritten and fake and real results never share a directory.

`--provider fake` uses the deterministic stand-ins from backend/tests/fakes.py. Its results are written, marked
`final: false` / "PENDING real-model evaluation", and must never be quoted as model performance. The database must be
disposable: the run creates a course, students and model runs in it. Real-model results stay PENDING until the real
stack has been run (docs/evaluation.md).
"""

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import calibrate
import common
import rag_eval
import report
import simulate

CALIBRATIONS = (                       # order matters: the course is built with these, sufficiency needs the course
    ("cluster_distance", "calibration/synonyms.jsonl"),
    ("tag_min_cosine", "calibration/synonyms.jsonl"),
    ("edge_confidence", "calibration/prereqs.jsonl"),
    ("crosslink_cosine", "calibration/crosslinks.jsonl"),
    ("dedup_stem_cosine", "calibration/dedup.jsonl"))


def run_all(pool, stack, *, out_dir: Path, students: int = 30, sessions: int = 5, per_session: int = 15, n_boot: int = 1000,
            limit: int | None = None, judge: bool = True) -> dict:
    settings, models = stack.settings, stack.models
    common.check_gold()
    calibrated = [calibrate.run_calibration(name, common.GOLD / rel, pool, models, settings) for name, rel in CALIBRATIONS]
    course_id = common.build_course(stack)
    calibrated.append(calibrate.run_calibration("sufficiency", common.GOLD / "calibration" / "rag.jsonl", pool, models, settings, course_id))
    rag, rag_json, rag_md = rag_eval.run(pool, models, settings, course_id, provider=stack.provider, split="heldout", out_dir=out_dir,
                                         n_boot=n_boot, limit=limit, judge=judge)
    sim, sim_json, sim_md = simulate.run(pool, models, settings, course_id, provider=stack.provider, split="heldout", n_students=students,
                                         sessions=sessions, per_session=per_session, out_dir=out_dir, n_boot=n_boot)
    return {"course_id": course_id, "calibrated": calibrated, "rag": rag, "rag_files": [rag_json, rag_md], "simulate": sim,
            "simulate_files": [sim_json, sim_md], "report_files": report.write(rag, sim, out_dir)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["fake", "real"], required=True)
    ap.add_argument("--database-url", help="disposable database (default: DATABASE_URL from the environment)")
    ap.add_argument("--output", "--out", dest="out", type=Path,
                    help="new run directory (default: eval/results/run_<UTC timestamp>_<provider>)")
    ap.add_argument("--limit", type=int, help="first N heldout questions only (smoke runs; the result is FINAL: NO)")
    ap.add_argument("--students", type=int, default=30)
    ap.add_argument("--sessions", type=int, default=5)
    ap.add_argument("--per-session", type=int, default=15)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    out_dir = args.out or common.RESULTS / f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{args.provider}"
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"refused: {out_dir} already holds files; every run needs a new directory", file=sys.stderr)
        return 3
    from app import db
    with tempfile.TemporaryDirectory() as tmp:
        if args.provider == "fake":
            if not args.database_url:
                ap.error("--provider fake needs --database-url (a disposable database)")
            settings = common.fake_settings(args.database_url, tmp, allow_provisional_thresholds=False)
        else:
            from app.config import Settings
            settings = Settings(**({"database_url": args.database_url} if args.database_url else {}))
        db.migrate(settings.database_url)
        pool = db.open_pool(settings.database_url)
        try:
            stack = common.local_stack(pool, settings, provider=args.provider)
            out = run_all(pool, stack, out_dir=out_dir, students=args.students, sessions=args.sessions,
                          per_session=args.per_session, n_boot=args.n_boot, limit=args.limit)
        except (rag_eval.EvalRefused, simulate.SimulationRefused, calibrate.CalibrationError, report.ReportRefused) as e:
            print(f"refused: {e}", file=sys.stderr)
            return 3
        finally:
            db.close_pool()
    st = out["rag"]["status"]
    final = json.loads(out["report_files"]["json"].read_text())["integrity"]
    print(final["label"])
    for check in final["checks"]:
        if not check["ok"]:
            print(f"  - {check['name']}: {check['detail']}")
    print(f"component status: {st['status']}")
    for reason in st["reasons"]:
        print(f"  - {reason}")
    for warning in st["warnings"]:
        print(f"  WARNING: {warning}")
    for p in (*out["rag_files"], *out["simulate_files"], *out["report_files"].values()):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
