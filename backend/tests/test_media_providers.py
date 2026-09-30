"""The real media providers, without starting any real tool or loading any model: missing tools and libraries fail with a
clear MediaError, tool output is parsed strictly, and nothing is left behind by a failed conversion."""

import json
import subprocess
import sys

import pytest

from app.ingest import media
from app.ingest.media import (
    ContentSceneDetector,
    ConversionError,
    FfmpegFrames,
    FfprobeProber,
    Media,
    MediaError,
    SofficeConverter,
    WhisperTranscriber,
)


def fake_run(stdout=b"", returncode=0, stderr=b""):
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)
    return run, calls


def test_missing_tools_raise_media_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))                    # an empty directory: no soffice, ffprobe or ffmpeg
    src = tmp_path / "a.pptx"
    src.write_bytes(b"x")
    out = tmp_path / "out" / "converted.pdf"
    with pytest.raises(ConversionError, match="not installed"):
        SofficeConverter().to_pdf(src, out)
    assert not out.exists()
    with pytest.raises(MediaError, match="not installed"):
        FfprobeProber().probe(src)
    with pytest.raises(MediaError, match="not installed"):
        FfmpegFrames().frame(src, 1.0)


def test_missing_python_libraries_raise_media_errors(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)     # None makes the import fail
    monkeypatch.setitem(sys.modules, "scenedetect", None)
    with pytest.raises(MediaError, match="faster-whisper"):
        WhisperTranscriber("m").transcribe(tmp_path / "v.mp4")
    with pytest.raises(MediaError, match="scenedetect"):
        ContentSceneDetector().cuts(tmp_path / "v.mp4")


def test_ffprobe_output_is_parsed_strictly(monkeypatch, tmp_path):
    good = json.dumps({"format": {"duration": "61.5"}, "streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}).encode()
    run, calls = fake_run(good)
    monkeypatch.setattr(media.subprocess, "run", run)
    info = FfprobeProber().probe(tmp_path / "v.mp4")
    assert (info.duration, info.has_video, info.has_audio) == (61.5, True, True)
    assert calls[0][0][0] == "ffprobe" and calls[0][1]["timeout"] == 60 and "shell" not in calls[0][1]   # argument list, timeout
    audio_only = json.dumps({"format": {"duration": "5"}, "streams": [{"codec_type": "audio"}]}).encode()
    monkeypatch.setattr(media.subprocess, "run", fake_run(audio_only)[0])
    assert FfprobeProber().probe(tmp_path / "v.mp4").has_video is False
    for bad in (b"not json", b"{}", json.dumps({"format": {}}).encode(), json.dumps({"format": {"duration": "x"}}).encode()):
        monkeypatch.setattr(media.subprocess, "run", fake_run(bad)[0])
        with pytest.raises(MediaError, match="no duration"):
            FfprobeProber().probe(tmp_path / "v.mp4")
    monkeypatch.setattr(media.subprocess, "run", fake_run(b"", 1, b"Invalid data found")[0])
    with pytest.raises(MediaError, match="rejected the file"):
        FfprobeProber().probe(tmp_path / "v.mp4")


def test_frame_grabber_only_accepts_png(monkeypatch, tmp_path):
    monkeypatch.setattr(media.subprocess, "run", fake_run(b"\x89PNG\r\n\x1a\nrest")[0])
    assert FfmpegFrames().frame(tmp_path / "v.mp4", 12.3456).startswith(b"\x89PNG")
    run, calls = fake_run(b"\x89PNG\r\n\x1a\nrest")
    monkeypatch.setattr(media.subprocess, "run", run)
    FfmpegFrames().frame(tmp_path / "v.mp4", 12.3456)
    assert "12.346" in calls[0][0]
    for out, code in ((b"GIF89a", 0), (b"\x89PNG", 1), (b"", 0)):
        monkeypatch.setattr(media.subprocess, "run", fake_run(out, code)[0])
        with pytest.raises(MediaError, match="could not read the frame"):
            FfmpegFrames().frame(tmp_path / "v.mp4", 1)


def test_soffice_conversion_needs_a_produced_file_and_a_clean_exit(monkeypatch, tmp_path):
    src = tmp_path / "a.pptx"
    src.write_bytes(b"x")
    out = tmp_path / "o" / "c.pdf"
    monkeypatch.setattr(media.subprocess, "run", fake_run(b"", 0)[0])     # exit 0 but no file written
    with pytest.raises(ConversionError, match="soffice failed"):
        SofficeConverter().to_pdf(src, out)
    monkeypatch.setattr(media.subprocess, "run", fake_run(b"", 77, b"boom")[0])
    with pytest.raises(ConversionError, match="boom"):
        SofficeConverter().to_pdf(src, out)
    assert not out.exists()

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(media.subprocess, "run", timeout)
    with pytest.raises(ConversionError, match="timed out"):
        SofficeConverter(timeout=5).to_pdf(src, out)


def test_default_media_is_real_and_loads_nothing(stack):
    from app.llm import Models
    m = Models(stack.settings, stack.pool)              # no media injected
    assert isinstance(m.media, Media) and isinstance(m.media.converter, SofficeConverter)
    assert m.media.transcriber._model is None           # the Whisper model loads on first use only
