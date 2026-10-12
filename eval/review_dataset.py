"""Review JSONL cases interactively without scrolling through long JSON lines.

This records the operator's explicit confirmation, not an automated factual review. EDIT corrects the question, the
reference answer and the unit IDs; gold locations are then derived from the indexed course (--course-id), never typed.
"""

import argparse
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import common  # also puts backend/ on sys.path for --course-id

GUIDE = ("Check four things: the reference answer is correct, the question is answerable from the course, the units are "
         "the evidence for it, and the locations point at that evidence. A correct reference answer needs no rewriting; "
         "edit only what is wrong. For off-material cases, confirm the question is outside the course.")


def save(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        file.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    temp.chmod(path.stat().st_mode & 0o777)
    temp.replace(path)


def edit(row, units, ask):
    """Apply the reviewer's corrections to one case; True if it changed. `units` is the trusted catalog or None."""
    before = json.dumps(row, sort_keys=True)
    for field, label in (("question", "question"), ("reference_answer", "reference answer")):
        reply = ask(f"Corrected {label} (Enter keeps the displayed one): ").strip()
        if len(reply) >= 5:
            row[field] = reply
        elif reply:
            print(f"The {label} was not changed: a correction needs at least 5 characters.")
    if row.get("type") == "off_material":
        row.update(unit_ids=[], gold=[])
        print("Off-material case: it has no units and no gold locations.")
        return json.dumps(row, sort_keys=True) != before
    reply = ask("Corrected unit IDs, comma-separated (Enter keeps the displayed ones): ").strip()
    if reply and units is None:
        print("Unit IDs were not changed: run with --course-id so locations come from the indexed course.")
    elif reply:
        unit_of = {u["id"]: u for u in units}
        parts = [part.strip() for part in reply.split(",")]
        if not all(part.isdecimal() and int(part) in unit_of for part in parts):
            print("Unit IDs were not changed: every ID must be an indexed unit of this course.")
        else:
            row["unit_ids"] = list(dict.fromkeys(int(part) for part in parts))
            row["gold"] = common.gold_locations(row["unit_ids"], unit_of)
    return json.dumps(row, sort_keys=True) != before


def blocker(row, units):
    """Why a case cannot be marked reviewed as it stands, or None."""
    if row.get("type") == "off_material":
        return "an off-material case must have no units or gold locations" if row.get("unit_ids") or row.get("gold") else None
    if units is None or "unit_ids" not in row:
        return None
    unit_of = {u["id"]: u for u in units}
    if not row["unit_ids"] or not set(row["unit_ids"]) <= set(unit_of):
        return "its unit IDs are not indexed units of this course"
    expected = common.gold_locations(row["unit_ids"], unit_of)
    if any(g not in expected for g in row.get("gold", [])) or any(g not in row.get("gold", []) for g in expected):
        return "its gold locations differ from the locations of its units"
    return None


def review(path, reviewer, case_id=None, ask=input, units=None):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    selected = [r for r in rows if case_id is None or r["id"] == case_id]
    if not selected:
        raise ValueError(f"no case named {case_id}")
    if not reviewer.strip():
        raise ValueError("reviewer name is required")
    backup = None

    def write():
        nonlocal backup
        if backup is None:   # the original file is copied once, before the first change of this session
            backup = path.with_name(path.name + ".before-review-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f"))
            shutil.copy2(path, backup)
        save(path, rows)

    print(GUIDE)
    for row in selected:
        if row.get("human_reviewed") is True and row.get("reviewed_by", "").strip():
            print(f"{row['id']}: already reviewed by {row['reviewed_by']}")
            continue
        while True:
            print(f"\nCASE {row['id']} ({row.get('type')})\nQUESTION: {row['question']}")
            print("REFERENCE:", row["reference_answer"])
            print("SOURCE LOCATIONS:", json.dumps(row.get("gold", []), indent=2, ensure_ascii=False))
            print("UNIT IDS:", row.get("unit_ids", []))
            answer = ask("Type REVIEWED only after checking the question, reference and locations; "
                         "EDIT to correct them; SKIP or QUIT otherwise: ").strip()
            if answer.upper() != "EDIT":
                break
            if edit(row, units, ask):
                write()
                print("Edits saved. The case stays unreviewed until you type REVIEWED.")
        if answer.upper() == "QUIT":
            break
        if answer != "REVIEWED":
            print("Skipped; remains unreviewed.")
            continue
        if problem := blocker(row, units):
            print(f"Not marked reviewed: {problem}. Use EDIT to correct it.")
            continue
        correction = ask("Corrected reference answer (Enter keeps the displayed reference): ").strip()
        if correction:
            row["reference_answer"] = correction
        row.update(human_reviewed=True, reviewed_by=reviewer.strip())
        write()
        print(f"Saved {row['id']} as reviewed by {reviewer.strip()}.")
    pending = [r["id"] for r in rows if r.get("human_reviewed") is not True or not r.get("reviewed_by", "").strip()]
    print("Still pending:", ", ".join(pending) or "none")
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--case", help="review just this case; by default show all unreviewed cases")
    parser.add_argument("--course-id", type=int, help="the ingested course; needed to change unit IDs and derive locations")
    args = parser.parse_args()
    units = None
    if args.course_id:
        from course_benchmark import catalog

        from app import db
        from app.config import Settings

        pool = db.open_pool(Settings().database_url)
        try:
            with pool.connection() as conn:
                units = catalog(conn, args.course_id)[1]
        finally:
            db.close_pool()
    review(args.dataset, args.reviewer, args.case, units=units)


if __name__ == "__main__":
    main()
