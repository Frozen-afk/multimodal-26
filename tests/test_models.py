import httpx
import pytest

from study.config import Settings
from study.models import ModelError, Models
from study.schemas import Verdict


def test_real_gateway_schema_and_role_endpoint():
    config = Settings(
        _env_file=None,
        generator_model="family-a",
        verifier_model="family-b",
        verifier_url="http://other-machine:11434",
    )
    model = Models(config)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"message": {"content": '{"supported":true,"reason":"grounded"}'}})

    model.clients["verifier"].close()
    model.clients["verifier"] = httpx.Client(
        base_url=config.verifier_url, transport=httpx.MockTransport(respond)
    )
    try:
        assert model.structured("verifier", Verdict, "Check support", {"claim": "x"}).supported
        assert requests[0].url.host == "other-machine"
        assert b'"stream":false' in requests[0].content
    finally:
        model.close()


def test_same_family_verification_and_missing_models_fail_closed():
    model = Models(Settings(_env_file=None, generator_model="family:8b", verifier_model="family:32b"))
    try:
        with pytest.raises(ModelError, match="different model family"):
            model.structured("verifier", Verdict, "Check", {})
        with pytest.raises(ModelError, match="VISION_MODEL"):
            model.structured("vision", Verdict, "Check", {})
    finally:
        model.close()
