"""Evaluate a human-checked JSONL test set against the running application and local RAGAS judge."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import httpx

from study.config import Settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--output", type=Path, default=Path("eval/reports/rag.json"))
    args = parser.parse_args()
    settings = Settings()
    if args.judge_model.split(":")[0] == settings.generator_model.split(":")[0]:
        parser.error("Judge must be from a different model family than the generator")
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    if not rows or any(r.get("split") != "test" for r in rows):
        parser.error("Provide a nonempty held-out test split")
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
    with httpx.Client(base_url=args.base_url, timeout=1800) as client:
        for row in rows:
            start = time.perf_counter()
            response = client.post(
                "/api/chat",
                json={"course_id": row["course_id"], "learner_id": "evaluation", "message": row["question"]},
            )
            response.raise_for_status()
            result = response.json()
            citation_ids = [c["unit_id"] for s in result["segments"] for c in s["citations"]]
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
                        "answer": "\n".join(s["text"] for s in result["segments"]),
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
    result = {
        "judge_model": args.judge_model,
        "generator_model": settings.generator_model,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        "refusal_precision": tp / predicted if predicted else None,
        "refusal_recall": tp / expected if expected else None,
        "citation_accuracy": sum(r["citation_hits"] for r in logs) / citations if citations else None,
        "rows": logs,
        "ragas": json.loads(scores.to_pandas().to_json(orient="records")) if scores else [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
