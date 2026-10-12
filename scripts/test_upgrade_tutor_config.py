import json

from upgrade_tutor_config import upgrade


def test_upgrades_old_prompt_pin_without_changing_models_or_secrets(tmp_path):
    env = tmp_path / ".env"
    secret_line = "LLM_API_KEY=keep-this-exactly"
    env.write_text(secret_line + '\nGEN__NAME=installed-model\nPROMPT_VERSIONS={"tutor_answer":3,"answer":1}\n')
    env.chmod(0o600)
    assert upgrade(env)
    lines = env.read_text().splitlines()
    assert secret_line in lines and "GEN__NAME=installed-model" in lines
    pins = json.loads(next(line.split("=", 1)[1] for line in lines if line.startswith("PROMPT_VERSIONS=")))
    assert pins["tutor_answer"] == 5 and pins["interactive_visual"] == 2
    assert list(tmp_path.glob(".env.before-tutor-v4-*"))
    assert not upgrade(env)
