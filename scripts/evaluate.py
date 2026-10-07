"""Evaluate a human-checked JSONL test set against the running application and local RAGAS judge."""

import argparse
import json
import os
import statistics
import subprocess
import time
import uuid
from pathlib import Path

import httpx

from study.config import Settings
from study.models import model_family


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument(
        "--judge-family", default="", help="Explicit family when the judge model tag is an alias"
    )
    parser.add_argument("--output", type=Path, default=Path("eval/reports/rag.json"))
    args = parser.parse_args()
    settings = Settings()
    generator_family = settings.generator_family or model_family(settings.generator_model)
    judge_family = args.judge_family or model_family(args.judge_model)
    if judge_family.casefold() == generator_family.casefold():
        parser.error("Judge must be from a different model family than the generator")
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    if not rows or any(r.get("split") != "test" for r in rows):
        parser.error("Provide a nonempty held-out test split")
    required = {"course_id", "question", "reference", "off_material", "gold_unit_ids"}
    for index, row in enumerate(rows, start=1):
        if (
            not required <= row.keys()
            or "_instructions" in row
            or "[DRAFT]" in str(row.get("question", ""))
            or "<replace" in str(row.get("reference", ""))
        ):
            parser.error(f"Row {index} is still a draft or missing required fields")
        if (
            not isinstance(row["off_material"], bool)
            or not isinstance(row["gold_unit_ids"], list)
            or (not row["off_material"] and (not row["reference"] or not row["gold_unit_ids"]))
        ):
            parser.error(f"Row {index} needs reviewed gold evidence and a valid off_material flag")
    # All model traffic stays on the explicitly configured Ollama endpoint.
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from datasets import Dataset
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    from ragas.run_config import RunConfig

    evaluated, logs = [], []
    run_id = uuid.uuid4().hex
    with httpx.Client(base_url=args.base_url, timeout=1800) as client:
        for index, row in enumerate(rows):
            start = time.perf_counter()
            response = client.post(
                "/api/chat",
                json={
                    "course_id": row["course_id"],
                    "learner_id": f"evaluation-{run_id}-{index}",
                    "message": row["question"],
                },
            )
            response.raise_for_status()
            result = response.json()
            answer_parts = [*result["segments"], *([result["example"]] if result.get("example") else [])]
            citation_ids = [c["unit_id"] for s in answer_parts for c in s["citations"]]
            log = {
                "question": row["question"],
                "expected_refusal": row["off_material"],
                "declined": result["declined"],
                "latency_s": time.perf_counter() - start,
                "citation_hits": sum(i in row["gold_unit_ids"] for i in citation_ids),
                "citation_count": len(citation_ids),
            }
            logs.append(log)
            if not row["off_material"]:
                contexts = []
                for ident in result.get("retrieved_unit_ids", []):
                    unit = client.get(f"/api/units/{ident}")
                    unit.raise_for_status()
                    contexts.append(unit.json()["text"])
                evaluated.append(
                    {
                        "question": row["question"],
                        "ground_truth": row["reference"],
                        "answer": "\n".join(s["text"] for s in answer_parts),
                        "contexts": contexts,
                    }
                )
    judge = LangchainLLMWrapper(
        ChatOllama(
            model=args.judge_model,
            base_url=settings.verifier_url or settings.ollama_url,
            temperature=0,
            timeout=settings.model_timeout,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(
            model=settings.embedding_model, base_url=settings.embedding_url or settings.ollama_url
        )
    )
    scores = (
        evaluate(
            Dataset.from_list(evaluated),
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=judge,
            embeddings=embeddings,
            run_config=RunConfig(max_workers=1, timeout=600),
            raise_exceptions=True,
        )
        if evaluated
        else None
    )
    tp = sum(r["declined"] and r["expected_refusal"] for r in logs)
    predicted = sum(r["declined"] for r in logs)
    expected = sum(r["expected_refusal"] for r in logs)
    citations = sum(r["citation_count"] for r in logs)
    latencies = [r["latency_s"] for r in logs]

    # Compute summary RAGAS metrics.
    ragas_summary = {}
    if scores is not None:
        df = scores.to_pandas()
        for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            if metric in df.columns:
                values = df[metric].dropna().tolist()
                ragas_summary[metric] = {
                    "mean": statistics.mean(values) if values else None,
                    "std": statistics.stdev(values) if len(values) > 1 else 0,
                    "min": min(values) if values else None,
                    "max": max(values) if values else None,
                    "n": len(values),
                }

    result = {
        "judge_model": args.judge_model,
        "generator_model": settings.generator_model,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        # ── Summary metrics ──────────────────────────────────────────
        "summary": {
            "faithfulness": ragas_summary.get("faithfulness", {}).get("mean"),
            "answer_relevancy": ragas_summary.get("answer_relevancy", {}).get("mean"),
            "context_precision": ragas_summary.get("context_precision", {}).get("mean"),
            "context_recall": ragas_summary.get("context_recall", {}).get("mean"),
            "refusal_precision": tp / predicted if predicted else None,
            "refusal_recall": tp / expected if expected else None,
            "citation_accuracy": sum(r["citation_hits"] for r in logs) / citations if citations else None,
            "median_latency_s": statistics.median(latencies) if latencies else None,
            "p95_latency_s": sorted(latencies)[int(len(latencies) * 0.95)] if latencies else None,
            "total_items": len(logs),
            "on_material_items": len(evaluated),
            "off_material_items": expected,
        },
        # ── Detailed results ─────────────────────────────────────────
        "refusal_precision": tp / predicted if predicted else None,
        "refusal_recall": tp / expected if expected else None,
        "citation_accuracy": sum(r["citation_hits"] for r in logs) / citations if citations else None,
        "ragas_detail": ragas_summary,
        "rows": logs,
        "ragas": json.loads(scores.to_pandas().to_json(orient="records")) if scores else [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    # Print summary table to stdout.
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    s = result["summary"]
    for key in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "citation_accuracy",
        "refusal_precision",
        "refusal_recall",
        "median_latency_s",
    ):
        value = s.get(key)
        label = key.replace("_", " ").title()
        if value is not None:
            if "latency" in key:
                print(f"  {label:30s} {value:.2f} s")
            else:
                print(f"  {label:30s} {value:.4f}")
        else:
            print(f"  {label:30s} N/A")
    print(f"  {'Total Items':30s} {s['total_items']}")
    print("=" * 60)
    print(f"\nFull report: {args.output}")


if __name__ == "__main__":
    main()
