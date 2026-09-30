import json

import pytest

from app import registry
from app.llm import ChatReply, InvalidOutput, LLMError, Models, render, sha256_json, vec_literal
from app.models import SufficiencyCheck


def test_sync_registers_models_and_prompts_once(stack, conn):
    n_models = conn.execute("SELECT count(*) AS n FROM model_configs").fetchone()["n"]
    assert n_models == 8
    Models(stack.settings, stack.pool)  # second startup: idempotent
    assert conn.execute("SELECT count(*) AS n FROM model_configs").fetchone()["n"] == 8
    names = {r["name"] for r in conn.execute("SELECT name FROM prompts").fetchall()}
    assert {"answer", "verify_claims", "sufficiency"} <= names


def test_family_change_for_same_model_fails_startup(stack, make_settings):
    s = make_settings(database_url=stack.settings.database_url,
                      gen={"kind": "llm", "name": "qwen", "family": "other", "version": "1"})
    with pytest.raises(registry.RegistryError, match="registered as"), stack.pool.connection() as c:
        registry.sync(c, s)


def test_edited_template_without_version_bump_fails(stack):
    with stack.pool.connection() as c:
        c.execute("DELETE FROM prompts WHERE name = 'answer'")
        c.execute("INSERT INTO prompts (name, version, sha256, template) VALUES ('answer', 1, 'stale', 'old')")
    with pytest.raises(registry.RegistryError, match="edited without a version bump"), stack.pool.connection() as c:
        registry.sync(c, stack.settings)


def test_missing_required_prompt_fails(stack, monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "PROMPTS_DIR", tmp_path)
    with pytest.raises(registry.RegistryError, match="template missing"), stack.pool.connection() as c:
        registry.sync(c, stack.settings)


def test_render_fills_once_and_splits_system_user():
    msgs = render("sys {{a}}\n===USER===\nuser {{b}}", {"a": "{{b}}", "b": "B"})
    assert msgs == [{"role": "system", "content": "sys {{b}}"}, {"role": "user", "content": "user B"}]
    with pytest.raises(KeyError):
        render("{{missing}}", {})


def test_vec_literal_and_hash_are_stable():
    assert vec_literal([1.0, 0.5]) == "[1,0.5]"
    assert sha256_json({"b": 1, "a": 2}) == sha256_json({"a": 2, "b": 1})


VARS = {"question": "q", "passages": "[U1] p"}


def runs(conn, role="verify"):
    return conn.execute("SELECT status, role, prompt_id, job_id FROM model_runs WHERE role = %s ORDER BY id", (role,)).fetchall()


def test_complete_records_run_and_reuses_unless_fresh(stack, conn):
    a = stack.models.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert a.output.sufficient is False and not a.reused
    b = stack.models.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert b.reused and b.run_id == a.run_id and len(stack.chat.calls) == 1
    c = stack.models.complete("verify", "sufficiency", VARS, SufficiencyCheck, fresh=True)
    assert not c.reused and c.run_id != a.run_id and len(stack.chat.calls) == 2
    assert [r["status"] for r in runs(conn)] == ["ok", "ok"] and all(r["prompt_id"] for r in runs(conn))


def test_invalid_output_retries_once_then_succeeds(stack, conn):
    seq = iter(["not json", json.dumps({"sufficient": True})])
    stack.chat.raw_hook = lambda name: next(seq)
    out = stack.models.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert out.output.sufficient is True
    assert [r["status"] for r in runs(conn)] == ["invalid_output", "ok"]
    assert "did not match the required JSON schema" in stack.chat.calls[-1]["user"]


def test_invalid_twice_raises_and_records_both(stack, conn):
    stack.chat.raw_hook = lambda name: '{"sufficient": "maybe"}'
    with pytest.raises(InvalidOutput):
        stack.models.complete("verify", "sufficiency", VARS, SufficiencyCheck)
    assert [r["status"] for r in runs(conn)] == ["invalid_output", "invalid_output"]


def test_transport_error_is_recorded_and_raised(stack, conn):
    def boom(**_kw):
        raise ConnectionError("endpoint down")
    stack.chat.chat = boom
    with pytest.raises(LLMError, match="endpoint down"):
        stack.models.complete("gen", "answer", {"question": "q", "passages": "p", "history": "h", "outside_rule": "r"},
                              SufficiencyCheck)
    assert [r["status"] for r in runs(conn, "gen")] == ["error"]


def test_code_fence_is_tolerated_and_text_mode_works(stack):
    stack.chat.chat = lambda **kw: ChatReply('```json\n{"sufficient": true}\n```')
    assert stack.models.complete("verify", "sufficiency", VARS, SufficiencyCheck).output.sufficient is True

    stack.chat.chat = lambda **kw: ChatReply("plain text")
    assert stack.models.complete("verify", "sufficiency", {"question": "z", "passages": "p"}).output == "plain text"


def test_embed_batches_of_32_one_run_each(stack, conn):
    vecs = stack.models.embed([f"word{i}" for i in range(70)])
    assert len(vecs) == 70 and len(vecs[0]) == 1024
    assert [r["role"] for r in conn.execute("SELECT role FROM model_runs WHERE role='embed'").fetchall()] == ["embed"] * 3
    bad = Models(stack.settings, stack.pool, embedder=type("E", (), {"embed": lambda s, t: [[0.0] * 3 for _ in t]})())
    with pytest.raises(LLMError, match="1024"):
        bad.embed(["x"])
