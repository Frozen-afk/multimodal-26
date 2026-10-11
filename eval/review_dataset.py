"""Review JSONL cases interactively without scrolling through long JSON lines.

This records the operator's explicit confirmation, not an automated factual review.
"""

import argparse
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path


def review(path, reviewer, case_id=None, ask=input):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    selected = [r for r in rows if case_id is None or r["id"] == case_id]
    if not selected:
        raise ValueError(f"no case named {case_id}")
    if not reviewer.strip():
        raise ValueError("reviewer name is required")
    backup = None
    for row in selected:
        if row.get("human_reviewed") is True and row.get("reviewed_by", "").strip():
            print(f"{row['id']}: already reviewed by {row['reviewed_by']}")
            continue
        print(f"\nCASE {row['id']} ({row.get('type')})\nQUESTION: {row['question']}")
        print("REFERENCE:", row["reference_answer"])
        print("SOURCE LOCATIONS:", json.dumps(row.get("gold", []), indent=2, ensure_ascii=False))
        print("UNIT IDS:", row.get("unit_ids", []))
        print("Check the source video/document. For off-material cases, confirm the question is outside the course.")
        answer = ask("Type REVIEWED only after checking the question, reference and locations; SKIP or QUIT otherwise: ").strip()
        if answer.upper() == "QUIT":
            break
        if answer != "REVIEWED":
            print("Skipped; remains unreviewed.")
            continue
        correction = ask("Corrected reference answer (Enter keeps the displayed reference): ").strip()
        if backup is None:
            backup = path.with_name(path.name + ".before-review-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f"))
            shutil.copy2(path, backup)
        if correction:
            row["reference_answer"] = correction
        row.update(human_reviewed=True, reviewed_by=reviewer.strip())
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            file.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        temp.chmod(path.stat().st_mode & 0o777)
        temp.replace(path)
        print(f"Saved {row['id']} as reviewed by {reviewer.strip()}.")
    pending = [r["id"] for r in rows if r.get("human_reviewed") is not True or not r.get("reviewed_by", "").strip()]
    print("Still pending:", ", ".join(pending) or "none")
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--case", help="review just this case; by default show all unreviewed cases")
    args = parser.parse_args()
    review(args.dataset, args.reviewer, args.case)


if __name__ == "__main__":
    main()
