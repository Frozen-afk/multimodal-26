"""Structured-output contracts: every prompt and its schema, through strict-schema mode and through the JSON +
Pydantic-validation fallback. Static audit of the schemas against the Ollama-supported subset (not a live server check)."""

import ast
import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import registry
from app.config import DEFAULT_PROMPT_VERSIONS, PROMPT_NAMES
from app.llm import ChatReply, InvalidOutput, LLMError
from app.models import EdgeVerdicts
from app.structured import (
    HINT_MARK,
    PROMPT_SCHEMAS,
    mode_for,
    response_format,
    strict_form,
    unsupported,
    with_schema_hint,
)

ROOT = Path(__file__).resolve().parents[2]

SAMPLES = {
    "extract_concepts": {"concepts": [{"name": "gradient descent", "definition": "d", "role": "definition"}]},
    "canonicalize": {"name": "n", "definition": "d"},
    "group_topics": {"topics": [{"name": "t", "definition": "d", "concepts": ["a"]}]},
    "propose_prereqs": {"items": [{"prerequisite": "a", "dependent": "b", "reason": "r"}]},
    "verify_prereqs": {"verdicts": [{"idx": 0, "relation": "none", "confidence": 0.5, "evidence_unit_ids": [1], "reason": "r"}]},
    "answer": {"claims": [{"text": "t", "citation_ids": [1], "kind": "source"}]},
    "verify_claims": {"verdicts": [{"idx": 0, "verdict": "supported", "supporting_unit_ids": [1]}]},
    "sufficiency": {"sufficient": True},
    "gen_question": {"type": "numeric", "stem": "s {a}", "options": None, "rubric": None, "explanation": "e",
                     "numeric": {"params": {"a": [1, 5, 1]}, "solver": "def solve(**p):\n    return p['a']", "tolerance": 0.01},
                     "difficulty": "easy", "source_unit_ids": [1]},
    "blind_answer": {"answer": "A", "answerable": True},
    "mark_keypoints": {"hits": [True, False]},
    "pick_misconception": {"misconception_id": None},
    "describe_figure": {"description": "A bar chart."},
    "translate": {"claims": [{"idx": 0, "text": "x"}]},
    "judge_relevance": {"verdicts": [{"idx": 0, "relevant": True}]},
    "classify_query": {"coverage": "brief", "related": True},
    "tutor_answer": {"direct_answer": [{"text": "t", "citation_ids": [1], "kind": "source"}],
                     "equations": [{"latex": "x^2", "explanation": "x squared", "symbols": [{"symbol": "x", "meaning": "a number"}],
                                    "mode": "inline", "kind": "outside", "citation_ids": []}],
                     "diagram_walkthroughs": [{"figure_unit_id": 1, "components": [{"label": "a", "role": "r"}], "flow": ["f"], "takeaway": "t"}]},
    "verify_enrichment": {"verdicts": [{"idx": 0, "verdict": "supported"}]},
    "repair_lesson": {"parts": [{"idx": 0, "text": "t"}]},
    "repair_equation": {"latex": "x^2"},
    "interactive_visual": {"decision": "interactive", "type": "flowchart", "title": "t", "objective": "o", "alt": "a",
                           "fallback_text": "f", "claim_ids": [0],
                           "items": [{"title": "a", "text": "x"}, {"title": "b", "text": "y"}]},
    "verify_visual": {"verdict": "supported", "reason": "r"},
}
# The audit's verdict per prompt: strict unless the schema has a free-form object or an oversized bound.
JSON_ONLY = {"gen_question", "describe_figure"}
PNG = b"\x89PNG\r\n\x1a\n"


class Stub:
    """Chat client that returns queued replies and records every request."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, **kw):
        self.calls.append(kw)
        return ChatReply(self.replies.pop(0), 5, 7)


def variables(prompt: str) -> dict[str, str]:
    template = registry.prompt_path(prompt, DEFAULT_PROMPT_VERSIONS[prompt]).read_text()
    return dict.fromkeys(re.findall(r"\{\{(\w+)\}\}", template), "x")


def run(stack, prompt: str, setting: str, *replies, fresh=True):
    stack.settings.structured_output = setting
    stack.models._chat = stub = Stub(*replies)
    images = [PNG] if prompt == "describe_figure" else None
    role = "vlm" if images else "gen"
    return stub, lambda: stack.models.complete(role, prompt, variables(prompt), PROMPT_SCHEMAS[prompt], fresh=fresh,
                                               images=images)


def statuses(conn):
    return [r["status"] for r in conn.execute("SELECT status FROM model_runs WHERE role IN ('gen','vlm') ORDER BY id").fetchall()]


def last_text(call) -> str:
    content = call["messages"][-1]["content"]
    return content if isinstance(content, str) else "".join(p["text"] for p in content if p["type"] == "text")


# --- registry of contracts -------------------------------------------------------------------------------------------

def test_every_prompt_has_a_schema_and_a_valid_sample():
    assert set(PROMPT_SCHEMAS) == set(PROMPT_NAMES) == set(SAMPLES)
    for name, schema in PROMPT_SCHEMAS.items():
        schema.model_validate(SAMPLES[name])


def test_callers_pass_the_registered_schema():
    """Scan every `.complete(role, "prompt", vars, Schema)` call in app/ and eval/: the schema is the registered one."""
    found: dict[str, set[str]] = {}
    for path in [*(ROOT / "backend" / "app").rglob("*.py"), *(ROOT / "eval").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "complete" and len(node.args) >= 2 \
                    and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                schema = node.args[3] if len(node.args) > 3 else next((k.value for k in node.keywords if k.arg == "schema"), None)
                found.setdefault(node.args[1].value, set()).add(getattr(schema, "id", None))
    assert set(found) == set(PROMPT_NAMES)
    assert {n: {s.__name__} for n, s in PROMPT_SCHEMAS.items()} == found


def test_audit_classifies_every_schema():
    assert {n for n, s in PROMPT_SCHEMAS.items() if unsupported(s.model_json_schema())} == JSON_ONLY
    assert any("params" in r and "free-form" in r for r in unsupported(PROMPT_SCHEMAS["gen_question"].model_json_schema()))
    assert any("maxLength" in r for r in unsupported(PROMPT_SCHEMAS["describe_figure"].model_json_schema()))
    for name, schema in PROMPT_SCHEMAS.items():
        assert mode_for(schema, "auto") == ("json" if name in JSON_ONLY else "strict")
        assert mode_for(schema, "json") == "json"


def test_audit_flags_unsupported_keywords():
    assert unsupported({"type": "object", "properties": {"a": {"type": "array", "prefixItems": [{"type": "number"}]}}})
    assert unsupported({"type": "object", "properties": {"a": {"oneOf": [{"type": "string"}]}}})
    assert unsupported({"type": "object", "properties": {"a": {"type": "string", "pattern": "^x"}}})
    assert unsupported({"type": "object", "properties": {"a": {"$ref": "http://x/y"}}})
    assert not unsupported({"type": "object", "properties": {"items": {"type": "array", "items": {"type": "string"}}}})


def test_strict_form_requires_every_property_and_closes_objects():
    for name, schema in PROMPT_SCHEMAS.items():
        if name in JSON_ONLY:
            continue
        strict = strict_form(schema.model_json_schema())
        for node in [strict, *strict.get("$defs", {}).values()]:
            assert node["additionalProperties"] is False and node["required"] == list(node["properties"])
            assert not any("default" in p for p in node["properties"].values())
    assert "concepts" in strict_form(PROMPT_SCHEMAS["extract_concepts"].model_json_schema())["required"]


def test_hint_goes_into_the_last_message_text_part():
    schema = PROMPT_SCHEMAS["sufficiency"]
    plain = with_schema_hint([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], schema)
    assert plain[0]["content"] == "s" and plain[1]["content"].startswith("u" + HINT_MARK) and "Schema (SufficiencyCheck)" in plain[1]["content"]
    multi = with_schema_hint([{"role": "user", "content": [{"type": "text", "text": "u"}, {"type": "image_url", "image_url": {}}]}], schema)
    assert HINT_MARK in multi[0]["content"][0]["text"] and multi[0]["content"][1]["type"] == "image_url"


# --- every prompt through both modes ----------------------------------------------------------------------------------

@pytest.mark.parametrize("setting", ["auto", "json"])
@pytest.mark.parametrize("prompt", PROMPT_NAMES)
def test_valid_reply_is_parsed_in_the_expected_mode(stack, conn, prompt, setting):
    stub, call = run(stack, prompt, setting, json.dumps(SAMPLES[prompt]))
    out = call()
    assert out.output == PROMPT_SCHEMAS[prompt].model_validate(SAMPLES[prompt])
    mode = "json" if setting == "json" or prompt in JSON_ONLY else "strict"
    [req] = stub.calls
    if mode == "strict":
        assert req["response_format"] == response_format(PROMPT_SCHEMAS[prompt], "strict")
        assert req["response_format"]["json_schema"]["strict"] is True and HINT_MARK not in last_text(req)
    else:
        assert req["response_format"] == {"type": "json_object"}
        text = last_text(req)
        assert HINT_MARK in text and f"Schema ({PROMPT_SCHEMAS[prompt].__name__}): " in text
        assert json.loads(text.split("): ", 1)[1]) == PROMPT_SCHEMAS[prompt].model_json_schema()
    run_row = conn.execute("SELECT params, status FROM model_runs ORDER BY id DESC LIMIT 1").fetchone()
    assert run_row["status"] == "ok" and run_row["params"]["mode"] == mode


@pytest.mark.parametrize("setting", ["auto", "json"])
@pytest.mark.parametrize("prompt", PROMPT_NAMES)
def test_invalid_reply_is_retried_once_with_the_error(stack, conn, prompt, setting):
    stub, call = run(stack, prompt, setting, "this is not json", json.dumps(SAMPLES[prompt]))
    assert call().output == PROMPT_SCHEMAS[prompt].model_validate(SAMPLES[prompt])
    assert len(stub.calls) == 2 and statuses(conn) == ["invalid_output", "ok"]
    retry = stub.calls[1]["messages"]
    assert retry[-2] == {"role": "assistant", "content": "this is not json"}
    assert "did not match the required JSON schema" in retry[-1]["content"]


@pytest.mark.parametrize("setting", ["auto", "json"])
@pytest.mark.parametrize("prompt", PROMPT_NAMES)
def test_still_invalid_after_retry_fails_closed(stack, conn, prompt, setting):
    stub, call = run(stack, prompt, setting, "nope", "[1, 2]")
    with pytest.raises(InvalidOutput, match="invalid after retry"):
        call()
    assert len(stub.calls) == 2 and statuses(conn) == ["invalid_output", "invalid_output"]
    assert conn.execute("SELECT count(*) AS n FROM model_runs WHERE status = 'ok'").fetchone()["n"] == 0


@pytest.mark.parametrize("setting", ["auto", "json"])
def test_constraints_the_grammar_ignores_are_enforced_by_pydantic(stack, setting):
    bad = {"verdicts": [{"idx": 0, "relation": "none", "confidence": 5, "evidence_unit_ids": [], "reason": "r"}]}
    with pytest.raises(ValidationError):
        EdgeVerdicts.model_validate(bad)   # sanity: the sample really violates the schema
    _, call = run(stack, "verify_prereqs", setting, json.dumps(bad), json.dumps(bad))
    with pytest.raises(InvalidOutput):
        call()


@pytest.mark.parametrize("setting", ["auto", "json"])
def test_fences_and_think_blocks_are_tolerated(stack, setting):
    reply = "<think>let me see</think>\n```json\n" + json.dumps(SAMPLES["sufficiency"]) + "\n```"
    _, call = run(stack, "sufficiency", setting, reply)
    assert call().output.sufficient is True


@pytest.mark.parametrize("setting", ["auto", "json"])
def test_transport_failure_is_not_retried_and_fails_closed(stack, conn, setting):
    class Down:
        def chat(self, **kw):
            raise ConnectionError("endpoint down")
    stack.settings.structured_output = setting
    stack.models._chat = Down()
    with pytest.raises(LLMError, match="endpoint down"):
        stack.models.complete("gen", "sufficiency", variables("sufficiency"), PROMPT_SCHEMAS["sufficiency"], fresh=True)
    assert statuses(conn) == ["error"]


def test_mode_is_part_of_the_run_key(stack):
    """Switching STRUCTURED_OUTPUT must not replay a run made in the other mode."""
    stub, call = run(stack, "sufficiency", "auto", json.dumps(SAMPLES["sufficiency"]), json.dumps(SAMPLES["sufficiency"]),
                     fresh=False)
    assert not call().reused and call().reused
    stack.settings.structured_output = "json"
    assert not call().reused and len(stub.calls) == 2
