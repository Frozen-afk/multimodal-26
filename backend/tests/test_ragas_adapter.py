import importlib.util
import sys
from pathlib import Path

import pytest

if importlib.util.find_spec("ragas") is None:
    pytest.skip("evaluation-only dependency", allow_module_level=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

from app.llm import ChatReply
from ragas_adapter import evaluate_samples


def test_actual_ragas_framework_uses_local_adapters_and_discloses_verifier_overlap(make_settings):
    import json

    question = "At what temperature does water boil at sea level?"
    statement = "Water boils at 100 C at sea level."

    class Chat:
        def chat(self, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            assert kwargs["model"] == "gemma" and kwargs["response_format"] == {"type": "json_object"}
            if '"classifications"' in prompt:
                reply = {"classifications": [{"statement": statement, "reason": "Supported", "attributed": 1}]}
            elif '"noncommittal"' in prompt:
                reply = {"question": question, "noncommittal": 0}
            elif "judge the faithfulness" in prompt:
                reply = {"statements": [{"statement": statement, "reason": "Supported", "verdict": 1}]}
            elif '"statements"' in prompt:
                reply = {"statements": [statement]}
            else:
                reply = {"reason": "Relevant", "verdict": 1}
            return ChatReply(json.dumps(reply), 10, 10, {"done_reason": "stop"})

    class Embeddings:
        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    result = evaluate_samples([{"user_input": question, "response": statement,
                                "retrieved_contexts": [statement], "reference": statement}],
                              make_settings(judge=None), Chat(), Embeddings())
    assert result["framework"] == "ragas" and result["framework_version"] == "0.2.15"
    assert result["shares_family_with"] == ["verify"]
    assert result["calls"]
    for metric in result["metrics"].values():
        assert metric["valid_samples"] == 1 and metric["failed_samples"] == 0
        assert metric["value"] == pytest.approx(1.0)
