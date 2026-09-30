"""Build a draft evaluation test set from an ingested course.

Generates a JSONL file that a human then reviews and labels before
running evaluate.py.  This is NOT automatic evaluation — the output
must be manually verified.

Usage:
    python -m scripts.build_testset --course-id <ID> --output eval/testset.jsonl
"""

import argparse
import json
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(
        description="Generate draft evaluation questions from an ingested course."
    )
    parser.add_argument("--course-id", required=True, help="ID of the ingested course")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("eval/testset.jsonl"))
    parser.add_argument("--count", type=int, default=50, help="Number of evaluation items to generate")
    parser.add_argument(
        "--off-material-ratio",
        type=float,
        default=0.2,
        help="Fraction of items that should be off-material (for refusal testing)",
    )
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=300) as client:
        # Fetch course concepts.
        concepts = client.get(f"/api/courses/{args.course_id}/concepts").json()
        if not concepts:
            parser.error("No concepts found. Complete ingestion first.")

        # Fetch units for gold citation mapping.
        sources = client.get(f"/api/courses/{args.course_id}/sources").json()
        all_units = []
        for source in sources:
            if source["status"] == "ready":
                units = client.get(f"/api/sources/{source['id']}/units").json()
                all_units.extend(units)

    if not all_units:
        parser.error("No units found. Complete ingestion first.")

    items = []
    on_material_count = int(args.count * (1 - args.off_material_ratio))
    off_material_count = args.count - on_material_count

    # Generate on-material items from concepts and units.
    for i in range(on_material_count):
        concept = concepts[i % len(concepts)]
        related_units = [u for u in all_units if concept["id"] in u.get("concepts", [])][:3]
        items.append(
            {
                "split": "dev",
                "course_id": args.course_id,
                "question": f"[DRAFT] Question about {concept['name']}: <replace with actual question>",
                "reference": "<replace with gold-standard reference answer>",
                "off_material": False,
                "gold_unit_ids": [u["id"] for u in related_units],
                "concept_id": concept["id"],
                "concept_name": concept["name"],
                "_instructions": "Replace question and reference with real content. "
                "Verify gold_unit_ids contain the supporting evidence.",
            }
        )

    # Generate off-material items for refusal testing.
    off_material_templates = [
        "What is the capital of France?",
        "Write me a Python script to sort a list.",
        "What is the meaning of life?",
        "Can you help me with my homework on a completely different subject?",
        "Tell me a joke about programming.",
        "What happened in World War II?",
        "How do I cook pasta?",
        "What is the current stock price of Apple?",
        "Explain quantum gravity in detail.",
        "What are the lyrics to Happy Birthday?",
    ]
    for i in range(off_material_count):
        items.append(
            {
                "split": "dev",
                "course_id": args.course_id,
                "question": off_material_templates[i % len(off_material_templates)],
                "reference": "",
                "off_material": True,
                "gold_unit_ids": [],
                "_instructions": "Verify this question is genuinely off-material for this course. "
                "Replace with domain-adjacent but unsupported questions for better tests.",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(items)} draft items to {args.output}")
    print(f"  On-material: {on_material_count}")
    print(f"  Off-material: {off_material_count}")
    print()
    print("NEXT STEPS:")
    print("  1. Open the JSONL file and replace all [DRAFT] questions with real ones")
    print("  2. Write gold-standard reference answers")
    print("  3. Verify gold_unit_ids point to correct supporting evidence")
    print("  4. Split reviewed items into dev/test; mark held-out rows split=test")
    print("  5. Remove the _instructions field from each item")
    print("  6. Run: python -m scripts.evaluate eval/testset.jsonl --judge-model gemma3:12b")


if __name__ == "__main__":
    main()
