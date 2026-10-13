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


def test_incomplete_ffprobe_output_never_raises_anything_but_a_media_error():
    v, a = {"codec_type": "video", "avg_frame_rate": "30000/1001"}, {"codec_type": "audio"}
    info = media.parse_probe({"format": {"duration": "61.5"}, "streams": [v, a]})
    assert (info.has_video, info.has_audio, round(info.frame_rate, 2)) == (True, True, 29.97)
    silent = media.parse_probe({"format": {"duration": 5}, "streams": [v]})
    assert (silent.has_video, silent.has_audio) == (True, False)
    assert media.parse_probe({"format": {"duration": "N/A"}, "streams": [{**v, "duration": "12.5"}]}).duration == 12.5
    cover = {"codec_type": "video", "disposition": {"attached_pic": 1}, "avg_frame_rate": "0/0"}
    assert media.parse_probe({"format": {"duration": "5"}, "streams": [a, cover]}).has_video is False   # a song with cover art
    odd = {"format": {"duration": "5"}, "streams": [None, 3, "x", [], {"codec_type": None}, {"disposition": "x"}]}
    assert (media.parse_probe(odd).has_video, media.parse_probe(odd).has_audio) == (False, False)
    for bad in (None, [], "x", 3, {}, {"format": None}, {"format": []}, {"format": {"duration": None}},
                {"format": {"duration": "N/A"}, "streams": None}, {"format": {"duration": "nan"}, "streams": {}},
                {"format": {"duration": "inf"}}, {"format": {"duration": "-1"}}, {"format": {"duration": 0}, "streams": [v]}):
        with pytest.raises(MediaError, match="no duration") as e:
            media.parse_probe(bad)
        assert e.value.stage == "probe" and e.value.retryable is False


def test_malformed_frame_rates_are_unknown_not_errors():
    assert media._rate("25/1") == 25 and media._rate("30") == 30 and media._rate(24) == 24
    for bad in ("0/0", "30/0", "0/1", "", "/", "30/", "a/b", "1/2/3", "nan/1", "inf", "-25/1", None, (30, 1), [], {}):
        assert media._rate(bad) is None, bad
    info = media.parse_probe({"format": {"duration": "9"}, "streams": [
        {"codec_type": "video", "avg_frame_rate": "0/0", "r_frame_rate": "25/1"}]})
    assert info.frame_rate == 25                                                   # the next usable field
    assert media.parse_probe({"format": {"duration": "9"}, "streams": [
        {"codec_type": "video", "avg_frame_rate": "0/0", "r_frame_rate": ["x"]}]}).frame_rate is None


def test_media_error_text_is_safe_to_store_and_show():
    assert str(MediaError("plain reason")) == "plain reason"                       # no stage: unchanged
    e = MediaError("ffmpeg timed out after 60 s", stage="frame_extraction", retryable=True, source_id=7)
    assert str(e) == "ffmpeg timed out after 60 s [stage=frame_extraction; retryable=yes; source=7]"
    e = MediaError("unexpected failure during probe", stage="probe", source_id=7, cause="IndexError@audio.py:58")
    assert str(e) == "unexpected failure during probe [stage=probe; retryable=no; source=7; cause=IndexError@audio.py:58]"
    assert (e.stage, e.reason, e.source_id, e.retryable) == ("probe", "unexpected failure during probe", 7, False)


def test_stage_hides_paths_and_raw_messages(tmp_path):
    from app.ingest.video import _stage
    source = {"id": 9, "path": "1/9/original.mp4"}
    with pytest.raises(MediaError) as e, _stage("probe", source, tmp_path):
        raise MediaError(f"ffprobe rejected the file: {tmp_path}/1/9/original.mp4: Invalid data ({tmp_path}/x)")
    assert str(e.value) == ("ffprobe rejected the file: <file>: Invalid data (<data>/x)"
                            " [stage=probe; retryable=no; source=9]")
    with pytest.raises(MediaError) as e, _stage("scene_detection", source, tmp_path):
        raise OSError(f"cannot open {tmp_path}/1/9/original.mp4")
    assert str(tmp_path) not in str(e.value) and e.value.retryable is True
    assert str(e.value).startswith("unexpected failure during scene detection [stage=scene_detection; retryable=yes; "
                                   "source=9; cause=OSError@test_media_providers.py:")


class _Stamp:
    def __init__(self, t):
        self.t = t

    def get_seconds(self):
        return self.t


def test_scene_detector_and_whisper_results_are_checked_before_unpacking(monkeypatch, tmp_path):
    import types
    scenes = []
    monkeypatch.setitem(sys.modules, "scenedetect", types.SimpleNamespace(
        ContentDetector=lambda: None, detect=lambda path, detector: scenes))
    assert ContentSceneDetector().cuts(tmp_path / "v.mp4") == []                   # no scene at all
    scenes[:] = [(_Stamp(0.0), _Stamp(4.0))]
    assert ContentSceneDetector().cuts(tmp_path / "v.mp4") == []                   # one scene: no cut
    scenes[:] = [(_Stamp(0.0), _Stamp(4.0)), (_Stamp(4.0), _Stamp(9.0), "extra")]
    assert ContentSceneDetector().cuts(tmp_path / "v.mp4") == [4.0]
    for bad in ([(), ()], [(_Stamp(0.0),), (4.0, 9.0)], [None, None]):
        scenes[:] = bad
        with pytest.raises(MediaError, match="malformed scene list"):
            ContentSceneDetector().cuts(tmp_path / "v.mp4")

    seg = types.SimpleNamespace(end=2.0, words=[types.SimpleNamespace(start=0, end=1, word=" hi "),
                                               types.SimpleNamespace(start=1, end=2, word=None)])
    t = WhisperTranscriber("m")
    for result, expect in ((([seg, types.SimpleNamespace(end=3.0, words=None)], types.SimpleNamespace(duration=3.0)), ["hi"]),
                           (([], None), []), ((None, None), [])):
        t._model = types.SimpleNamespace(transcribe=lambda *a, result=result, **kw: result)
        assert [w.text for w in t.transcribe(tmp_path / "v.mp4").words] == expect
    for bad in (None, (), ([],), ([], None, None), [[], None]):
        t._model = types.SimpleNamespace(transcribe=lambda *a, bad=bad, **kw: bad)
        with pytest.raises(MediaError, match="unexpected result"):
            t.transcribe(tmp_path / "v.mp4")
