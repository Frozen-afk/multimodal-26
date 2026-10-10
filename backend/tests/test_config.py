import pytest
from app.config import DEFAULT_PROMPT_VERSIONS, PROMPT_NAMES
from pydantic import ValidationError


def test_defaults_valid(make_settings):
    assert make_settings().verify_min_level == 2


def test_old_tutor_pin_requires_explicit_config_upgrade(make_settings):
    versions = {**DEFAULT_PROMPT_VERSIONS, "tutor_answer": 3}
    with pytest.raises(ValidationError, match="upgrade_tutor_config"):
        make_settings(prompt_versions=versions)
    make_settings(prompt_versions=versions, tutor_enrichment=False)


def test_missing_prompt_version_fails(make_settings):
    versions = {n: 1 for n in PROMPT_NAMES if n != "answer"}
    with pytest.raises(ValidationError, match="PROMPT_VERSIONS missing"):
        make_settings(prompt_versions=versions)


def test_same_model_verify_fails_at_level_2(make_settings):
    same = {"kind": "llm", "name": "qwen", "family": "qwen", "version": "1"}
    with pytest.raises(ValidationError, match="same model"):
        make_settings(verify=same, verify_min_level=2)
    make_settings(verify=same, verify_min_level=1)  # self-verification is level 1: allowed


def test_same_family_verify_fails_at_level_3(make_settings):
    sibling = {"kind": "llm", "name": "qwen-7b", "family": "qwen", "version": "1"}
    with pytest.raises(ValidationError, match="different families"):
        make_settings(verify=sibling, verify_min_level=3)
    make_settings(verify=sibling, verify_min_level=2)


def test_heartbeat_must_be_at_most_half_the_lease(make_settings):
    with pytest.raises(ValidationError, match="at most half"):
        make_settings(job_heartbeat_seconds=61, job_lease_seconds=120)
    make_settings(job_heartbeat_seconds=60, job_lease_seconds=120)
