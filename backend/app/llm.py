"""LLM access by role, never by model name.

    complete(role, messages, schema=None) -> str | BaseModel
    role in {"gen", "verify", "vlm", "judge"}; model per role from config.
    schema given -> response_format json_schema (constrained decoding), then
    model_validate; one retry with the validation error appended.

Also: embed(texts) -> list[vector] (bge-m3, in-process),
      rerank(query, texts) -> list[float] (bge-reranker-v2-m3, in-process).
"""
