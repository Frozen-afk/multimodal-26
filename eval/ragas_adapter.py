"""Actual RAGAS metrics through the existing local model clients. Evaluation-only dependency."""

import asyncio
import importlib.metadata
import math
import os
import time

import common

from app.llm import make_chat, make_embedder

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def adapters(settings, chat=None, embedder=None):
    from langchain_core.outputs import Generation, LLMResult
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.llms import BaseRagasLLM

    selected = settings.judge or settings.verify
    chat = chat or make_chat(settings)
    embedder = embedder or make_embedder(settings)

    class LocalLLM(BaseRagasLLM):
        def __init__(self):
            super().__init__()
            self.calls = []

        def generate_text(self, prompt, n=1, temperature=0, stop=None, callbacks=None):
            generations = []
            for i in range(n):
                started = time.monotonic()
                reply = chat.chat(model=selected.name, messages=[{"role": "user", "content": prompt.to_string()}],
                                  response_format={"type": "json_object"}, temperature=temperature or 0, seed=i)
                self.calls.append({"latency_ms": round((time.monotonic() - started) * 1000),
                                   "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
                                   "timing": reply.timing})
                generations.append(Generation(text=reply.text,
                                              generation_info={"finish_reason": (reply.timing or {}).get("done_reason", "stop")}))
            return LLMResult(generations=[generations])

        async def agenerate_text(self, prompt, n=1, temperature=0, stop=None, callbacks=None):
            return await asyncio.to_thread(self.generate_text, prompt, n, temperature, stop, callbacks)

        def is_finished(self, response):
            return all(g.text.strip() and (g.generation_info or {}).get("finish_reason") != "length"
                       for group in response.generations for g in group)

    class LocalEmbeddings(BaseRagasEmbeddings):
        def embed_query(self, text):
            return embedder.embed([text])[0]

        def embed_documents(self, texts):
            return embedder.embed(texts)

        async def aembed_query(self, text):
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts):
            return await asyncio.to_thread(self.embed_documents, texts)

    return LocalLLM(), LocalEmbeddings(), selected


def aggregate(scores: list[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean, deterministic 95% percentile bootstrap interval and valid/failed counts of each metric. A missing or
    non-finite score is a failed sample: it is counted and left out, never scored as zero."""
    result = {}
    for metric in METRICS:
        values = [float(row[metric]) for row in scores if row.get(metric) is not None and math.isfinite(float(row[metric]))]
        interval = common.bootstrap_ci(values, lambda sample: sum(sample) / len(sample), n_boot, seed)
        result[metric] = {"value": sum(values) / len(values) if values else None, "ci95": list(interval) if interval else None,
                          "valid_samples": len(values), "failed_samples": len(scores) - len(values)}
    return result


def evaluate_samples(samples: list[dict], settings, chat=None, embedder=None) -> dict:
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    llm, embeddings, selected = adapters(settings, chat, embedder)
    metrics = [Faithfulness(llm=llm), ResponseRelevancy(name="answer_relevancy", llm=llm, embeddings=embeddings),
               LLMContextPrecisionWithReference(name="context_precision", llm=llm),
               LLMContextRecall(name="context_recall", llm=llm)]
    scored = evaluate(EvaluationDataset.from_list(samples), metrics=metrics, llm=llm, embeddings=embeddings,
                      run_config=RunConfig(timeout=settings.llm_timeout_seconds, max_workers=1, max_retries=1),
                      raise_exceptions=False, show_progress=True)
    scores = [{key: float(value) if math.isfinite(float(value)) else None for key, value in row.items()}
              for row in scored.scores]
    return {"framework": "ragas", "framework_version": importlib.metadata.version("ragas"),
            "evaluator": selected.model_dump(),
            "shares_family_with": [role for role in ("gen", "verify") if getattr(settings, role).family == selected.family],
            "metrics": aggregate(scores), "scores": scores, "calls": llm.calls}
