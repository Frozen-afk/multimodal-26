"""Regression checks for changed ingestion, query and numeric-verification paths."""

import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from study import ingest
from study.assessment import verify_candidate
from study.math_eval import ExpressionError, safe_eval
from study.schemas import Question, RewrittenQuery, Solve
from study.tutor import rewrite_query


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("2*(3+4)", 14),
        ("sqrt(9)+1", 4),
        ("comb(8,3)", 56),
    ],
)
def test_numeric_expressions(expression, expected):
    assert safe_eval(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('touch /tmp/bad')",
        "sqrt.__class__",
        "2**1001",
        "factorial(1000000)",
        "sqrt(-1)",
        "True",
        "[1,2]",
        "1/0",
    ],
)
def test_expression_rejects_unsafe_or_unbounded_input(expression):
    with pytest.raises(ExpressionError):
        safe_eval(expression)


def test_invalid_generator_expression_rejects_numeric_question(app_context, monkeypatch):
    _, _, models, _, _ = app_context
    previous = models.structured

    def respond(role, schema, instruction, context, images=()):
        if schema is Solve:
            return Solve(answer="6", unambiguous=True, supported=True, reason="calculated")
        return previous(role, schema, instruction, context, images)

    monkeypatch.setattr(models, "structured", respond)
    question = Question(
        type="numeric",
        stem="What is 2 times 3?",
        answer="6",
        rationale="2*3=6",
        concept_id="c",
        source_unit_ids=["u"],
        difficulty=0.4,
        expression="sqrt(-1)",
    )
    assert verify_candidate(models, question, [{"id": "u", "text": "2 times 3 is 6", "locator": {}}]) is None


def test_visual_gate_keeps_scans_and_figures():
    page = SimpleNamespace(
        rect=pymupdf.Rect(0, 0, 100, 100), get_images=lambda full: [], get_drawings=lambda: []
    )
    assert ingest.needs_vision(page, [])
    assert not ingest.needs_vision(page, [(0, 0, 1, 1, "text " * 150, 0, 0)])
    illustrated = SimpleNamespace(
        rect=page.rect,
        get_images=page.get_images,
        get_drawings=lambda: [{"rect": pymupdf.Rect(0, 0, 30, 30)}],
    )
    assert ingest.needs_vision(illustrated, [(0, 0, 1, 1, "text " * 150, 0, 0)])


def test_scene_detection_reads_showinfo_timestamps(monkeypatch):
    captured = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return subprocess.CompletedProcess(argv, 0, stderr="[Parsed_showinfo] pts_time:2.5\npts_time:8.0")

    monkeypatch.setattr(ingest.subprocess, "run", fake_run)
    assert ingest.detect_scenes("lecture.mp4") == [2.5, 8.0]
    assert "info" in captured["argv"]
    assert "select=gt(scene\\,0.3),showinfo" in captured["argv"]


def test_scene_detection_with_real_ffmpeg(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    video = tmp_path / "scene.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=160x120:d=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-an",
            "-c:v",
            "mpeg4",
            "-y",
            str(video),
        ],
        check=True,
        timeout=20,
        capture_output=True,
    )
    assert ingest.detect_scenes(video) == [1.0]


def test_scene_split_keeps_every_transcript_segment(monkeypatch):
    segments = [SimpleNamespace(start=i * 30, end=(i + 1) * 30, text=str(i)) for i in range(4)]
    module = types.ModuleType("faster_whisper")

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            return iter(segments), None

    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    monkeypatch.setattr(ingest, "detect_scenes", lambda _: [60])
    monkeypatch.setattr(ingest, "make_video_unit", lambda group, *args: [s.text for s in group])
    monkeypatch.setattr(ingest.shutil, "which", lambda _: "/usr/bin/ffmpeg")
    settings = SimpleNamespace(whisper_model="x", whisper_device="cpu", whisper_compute_type="int8")
    output = list(ingest.video_units(Path("lecture.mp4"), "source", Path("/tmp"), None, settings))
    assert [item for group in output for item in group] == [s.text for s in segments]


def test_contextual_rewrite_uses_recent_history(app_context):
    _, _, models, _, _ = app_context
    seen = {}

    def rewritten(role, schema, instruction, context, images=()):
        seen["context"] = context
        assert schema is RewrittenQuery
        return RewrittenQuery(query="Why does force equal mass times acceleration?")

    models.structured = rewritten
    query = rewrite_query(
        models,
        "why?",
        [
            {
                "question": "What is force?",
                "result": {"segments": [{"text": "Force is mass times acceleration."}]},
            }
        ],
    )
    assert query.startswith("Why does force")
    assert seen["context"]["history"][0]["question"] == "What is force?"
