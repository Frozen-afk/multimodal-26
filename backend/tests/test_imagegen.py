"""Generated visuals use supported claims and stay separate from citation evidence."""

import base64
import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from app import imagegen


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (256, 256), "#d8e8d9").save(out, format="PNG")
    return out.getvalue()


def test_visual_prompt_and_local_image_response(make_settings, monkeypatch):
    settings = make_settings(image_base_url="http://127.0.0.1:8091/v1", image_model="Qwen/Qwen-Image-2.1")
    ctx = imagegen.VisualContext(12, 3, "Explain clustering", ["Nearby points form a group."], [7, 9])
    assert "Nearby points form a group." in imagegen.prompt_for(ctx)
    assert "No words, letters, numbers" in imagegen.prompt_for(ctx)

    def handler(request):
        assert request.url == "http://127.0.0.1:8091/v1/images/generations"
        body = json.loads(request.content)
        assert body["model"] == "Qwen/Qwen-Image-2.1" and body["seed"] == 12
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_png()).decode()}]})

    original = httpx.Client
    monkeypatch.setattr(imagegen.httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    result = imagegen._request_png(settings, imagegen.prompt_for(ctx), ctx.answer_id)
    with Image.open(io.BytesIO(result)) as image:
        assert image.size == (256, 256) and image.format == "PNG"


def test_visual_is_cached_per_answer_and_links_to_source_units(make_settings, monkeypatch, tmp_path):
    settings = make_settings(data_dir=str(tmp_path), image_base_url="http://127.0.0.1:8091/v1",
                             image_model="Qwen/Qwen-Image-2.1")
    ctx = imagegen.VisualContext(12, 3, "Explain clustering", ["Nearby points form a group."], [7, 9])
    calls = []
    monkeypatch.setattr(imagegen, "_request_png", lambda *_: calls.append(1) or _png())
    first = imagegen.create(settings, ctx)
    second = imagegen.create(settings, ctx)
    assert len(calls) == 1
    assert first == second
    assert first.source_unit_ids == [7, 9]
    assert first.image_url == "/api/answers/12/visual/image"
    assert imagegen.image_path(settings, ctx).read_bytes() == _png()


def test_refused_or_unverified_answers_cannot_generate_visuals():
    class Conn:
        def __init__(self, row, claims=()):
            self.row, self.claims, self.calls = row, claims, 0

        def execute(self, *_):
            self.calls += 1
            return self

        def fetchone(self):
            return self.row

        def fetchall(self):
            return self.claims

    with pytest.raises(imagegen.VisualNotFound):
        imagegen.context(Conn(None), 88)
    with pytest.raises(imagegen.VisualNotSupported):
        imagegen.context(Conn({"course_id": 1, "query": "q", "refused": True}), 88)
    with pytest.raises(imagegen.VisualNotSupported):
        imagegen.context(Conn({"course_id": 1, "query": "q", "refused": False}), 88)


def test_image_service_must_be_local_and_explicit(make_settings):
    with pytest.raises(ValueError, match="must be set together"):
        make_settings(image_base_url="http://127.0.0.1:8091/v1")
    with pytest.raises(ValueError, match="local loopback"):
        make_settings(image_base_url="https://example.org/v1", image_model="some-model")


def test_local_image_server_returns_the_expected_png_contract(monkeypatch):
    from scripts import image_server

    class Generator:
        def __init__(self, device):
            assert device == "cuda"

        def manual_seed(self, seed):
            assert seed == 7
            return self

    fake_torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
                                 cuda=SimpleNamespace(empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    image_server.app.state.pipe = lambda **kw: SimpleNamespace(images=[Image.new("RGB", (kw["width"], kw["height"]))])
    result = image_server.generate(image_server.ImageRequest(prompt="a simple learning visual", seed=7,
                                                              size="1024x768"))
    with Image.open(io.BytesIO(base64.b64decode(result["data"][0]["b64_json"]))) as image:
        assert image.size == (1024, 768) and image.format == "PNG"
