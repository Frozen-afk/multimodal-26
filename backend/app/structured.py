"""Structured-output contracts: which Pydantic schema each prompt returns, and whether a schema can be sent to the
provider as a strict JSON schema.

Ollama turns `response_format: json_schema` into a llama.cpp grammar and ignores the `strict` flag. The grammar
supports a subset of JSON Schema. `unsupported()` is a conservative static audit of that subset: a schema outside it is
requested in plain JSON mode (the schema goes into the prompt), and in both modes the reply is validated with Pydantic.
The audit is not a live check of any server: `python -m app.smoke` is.

    python -m app.structured     # print the audit of every prompt schema
"""

import copy
import json
from functools import cache

from pydantic import BaseModel

from app import models as m

# Every prompt in config.PROMPT_NAMES and the schema its reply is parsed with (tests/test_structured.py checks both).
PROMPT_SCHEMAS: dict[str, type[BaseModel]] = {
    "extract_concepts": m.UnitConcepts, "canonicalize": m.CanonicalConcept, "group_topics": m.TopicGroups,
    "propose_prereqs": m.PrereqProposals, "verify_prereqs": m.EdgeVerdicts, "answer": m.DraftAnswer,
    "verify_claims": m.ClaimVerdicts, "sufficiency": m.SufficiencyCheck, "gen_question": m.GeneratedQuestion,
    "blind_answer": m.BlindAnswer, "mark_keypoints": m.KeyPointMarks, "pick_misconception": m.MisconceptionPick,
    "describe_figure": m.FigureDescription, "translate": m.TranslatedClaims, "judge_relevance": m.RelevanceVerdicts,
    "classify_query": m.QueryClass, "tutor_answer": m.DraftLesson, "verify_enrichment": m.FactVerdicts,
    "repair_lesson": m.RepairedLesson, "repair_equation": m.RepairedMath,
    "interactive_visual": m.DraftVisual, "verify_visual": m.VisualVerdict}

# Keywords the grammar converter handles. Anything else (prefixItems, oneOf, allOf, pattern, format, uniqueItems,
# patternProperties, if/then, ...) puts the schema in JSON mode. minimum/maximum are advisory for floats: Pydantic
# enforces them after decoding.
ALLOWED = frozenset({
    "type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "$ref", "$defs",
    "title", "description", "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum"})
# A bound this large expands into an enormous grammar (one rule per repetition).
MAX_BOUND = 1000

HINT_MARK = "\n\nReply with one JSON object only"


def _children(node: dict):
    """(label, sub-schema) pairs of a schema node. Structural, so a property named `items` or `default` is safe."""
    for name, sub in node.get("properties", {}).items():
        yield f".{name}", sub
    if "items" in node:
        yield "[]", node["items"]
    for i, sub in enumerate(node.get("anyOf", [])):
        yield f"|{i}", sub
    for name, sub in node.get("$defs", {}).items():
        yield f"/{name}", sub


def strict_form(schema: dict) -> dict:
    """The schema as sent in strict mode: every property required and no extra ones (nullable fields stay
    nullable, but the model must now state them), no defaults. Valid for strict means valid for the original."""
    out = copy.deepcopy(schema)

    def fix(node: dict) -> None:
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
        node.pop("default", None)
        for _, sub in _children(node):
            fix(sub)
    fix(out)
    return out


def unsupported(schema: dict) -> list[str]:
    """Reasons the strict form of `schema` is outside the supported subset; empty = strict mode is allowed."""
    reasons: list[str] = []

    def check(node, path: str) -> None:
        if not isinstance(node, dict):
            reasons.append(f"{path}: not an object schema")
            return
        reasons.extend(f"{path}: keyword {k!r}" for k in node if k not in ALLOWED)
        if node.get("additionalProperties", False) is not False:
            reasons.append(f"{path}: free-form object (additionalProperties)")
        elif node.get("type") == "object" and not node.get("properties"):
            reasons.append(f"{path}: object without properties")
        if "type" not in node and not {"anyOf", "$ref", "enum", "const"} & node.keys():
            reasons.append(f"{path}: no type")
        reasons.extend(f"{path}: {k}={node[k]} is too large for a grammar" for k in ("maxLength", "maxItems")
                       if isinstance(node.get(k), int) and node[k] > MAX_BOUND)
        if "$ref" in node and not str(node["$ref"]).startswith("#/$defs/"):
            reasons.append(f"{path}: non-local $ref")
        for label, sub in _children(node):
            check(sub, path + label)
    check(strict_form(schema), "$")
    return reasons


@cache
def mode_for(schema: type[BaseModel], setting: str = "auto") -> str:
    """`strict` or `json` for one schema under the STRUCTURED_OUTPUT setting."""
    return "json" if setting == "json" or unsupported(schema.model_json_schema()) else "strict"


def response_format(schema: type[BaseModel], mode: str) -> dict:
    if mode == "strict":
        return {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "schema": strict_form(schema.model_json_schema()), "strict": True}}
    return {"type": "json_object"}


def with_schema_hint(messages: list[dict], schema: type[BaseModel]) -> list[dict]:
    """JSON mode only guarantees syntax, so the schema is appended to the last message (text part, if multimodal)."""
    hint = f"{HINT_MARK} (no prose, no code fence) that matches this JSON Schema. Schema ({schema.__name__}): " \
           + json.dumps(schema.model_json_schema(), separators=(",", ":"))
    last = dict(messages[-1])
    if isinstance(last["content"], str):
        last["content"] += hint
    else:
        last["content"] = [{**p, "text": p["text"] + hint} if p["type"] == "text" else p for p in last["content"]]
    return [*messages[:-1], last]


def main() -> None:
    for name, schema in PROMPT_SCHEMAS.items():
        why = unsupported(schema.model_json_schema())
        print(f"{name:18} {schema.__name__:20} {'json' if why else 'strict':7} {'; '.join(why)}")


if __name__ == "__main__":
    main()
