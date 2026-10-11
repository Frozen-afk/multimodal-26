import pytest
from configure_public import configure


def test_public_configuration_preserves_models_and_existing_secret_with_private_backup(tmp_path):
    env = tmp_path / ".env"
    secret = "a" * 64
    original = f"JWT_SECRET_KEY={secret}\nGEN__NAME=model\nCOOKIE_SECURE=false\n"
    env.write_text(original)
    configure(env, ["https://tutor.example.org"])
    assert f"JWT_SECRET_KEY={secret}" in env.read_text() and "GEN__NAME=model" in env.read_text()
    assert "COOKIE_SECURE=true" in env.read_text() and "WEB_ALLOWED_HOSTS=tutor.example.org" in env.read_text()
    assert next(tmp_path.glob(".env.before-public-*")).read_text() == original
    assert env.stat().st_mode & 0o777 == 0o600
    from app.config import Settings

    roles = {role: {"kind": kind, "name": role, "family": role, "version": "1"} for role, kind in
             (("gen", "llm"), ("verify", "llm"), ("vlm", "vlm"), ("embed", "embedder"),
              ("rerank", "reranker"), ("asr", "asr"), ("parser", "parser"))}
    roles["asr"]["name"] = "large-v3"
    settings = Settings(_env_file=env, database_url="postgresql://localhost/unused", llm_base_url="http://localhost:1/v1", **roles)
    assert settings.web_allowed_hosts == "tutor.example.org" and settings.cookie_secure
    assert settings.jwt_secret_key == secret


def test_public_configuration_generates_secret_but_rejects_wildcard_hosts(tmp_path):
    env = tmp_path / ".env"
    env.write_text("JWT_SECRET_KEY=\n")
    with pytest.raises(ValueError, match="exact"):
        configure(env, ["*.example.org"])
    assert env.read_text() == "JWT_SECRET_KEY=\n"
    configure(env, ["tutor.example.org"])
    secret = env.read_text().splitlines()[0].split("=", 1)[1]
    assert len(secret) >= 32
