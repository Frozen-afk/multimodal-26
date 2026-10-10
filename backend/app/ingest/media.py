"""Media tool providers: PPTX -> PDF conversion, video probe, speech transcription, scene cuts, frame grab. SPEC §5.1, §5.3.

Each provider is a small Protocol. The real ones wrap `soffice`, `ffprobe`/`ffmpeg`, faster-whisper and PySceneDetect,
import lazily and run external tools with a timeout and an argument list (never a shell). Tests inject deterministic
fakes, so nothing here loads a model or starts a tool unless a real provider is used.
"""

import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app import devices


class MediaError(RuntimeError):
    """The file is not usable media, or a media tool failed."""


class ConversionError(MediaError):
    pass


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    has_video: bool
    has_audio: bool


@dataclass(frozen=True)
class Transcript:
    words: list[Word]
    language: str | None = None


class Converter(Protocol):
    def to_pdf(self, src: Path, out: Path) -> None:
        """Write a PDF of `src` (one page per slide) to `out`, or raise ConversionError."""


class Prober(Protocol):
    def probe(self, path: Path) -> MediaInfo: ...


class Transcriber(Protocol):
    def transcribe(self, path: Path, language: str | None = None,
                   progress: Callable[[float], None] | None = None) -> Transcript:
        """`language`: an ISO code to force, None = detect. `progress` gets 0..1 as segments are decoded."""


class SceneDetector(Protocol):
    def cuts(self, path: Path) -> list[float]:
        """Seconds at which a new scene starts (the start of the file is not a cut)."""


class FrameGrabber(Protocol):
    def frame(self, path: Path, t: float) -> bytes:
        """PNG bytes of the frame at `t` seconds."""


def _run(cmd: list[str], timeout: float, **kw) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False, **kw)
    except FileNotFoundError as e:
        raise MediaError(f"{cmd[0]} is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"{cmd[0]} timed out after {timeout:.0f} s") from e


class SofficeConverter:
    """`soffice --headless --convert-to pdf` in a throw-away directory with its own profile."""

    def __init__(self, timeout: float = 300):
        self.timeout = timeout

    def to_pdf(self, src: Path, out: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="soffice-") as tmp:
            work = Path(tmp)
            deck = work / "deck.pptx"
            shutil.copyfile(src, deck)
            try:
                r = _run(["soffice", f"-env:UserInstallation=file://{work / 'profile'}", "--headless", "--norestore",
                          "--convert-to", "pdf", "--outdir", str(work / "out"), str(deck)], self.timeout)
            except MediaError as e:
                raise ConversionError(str(e)) from e
            produced = work / "out" / "deck.pdf"
            if r.returncode != 0 or not produced.is_file() or produced.stat().st_size == 0:
                raise ConversionError(f"soffice failed (exit {r.returncode}): {r.stderr.decode(errors='replace')[:300]}")
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(produced, out)


class FfprobeProber:
    def __init__(self, timeout: float = 60):
        self.timeout = timeout

    def probe(self, path: Path) -> MediaInfo:
        r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                 self.timeout)
        if r.returncode != 0:
            raise MediaError(f"ffprobe rejected the file: {r.stderr.decode(errors='replace')[:200]}")
        try:
            info = json.loads(r.stdout)
            kinds = {s.get("codec_type") for s in info.get("streams", [])}
            return MediaInfo(float(info["format"]["duration"]), "video" in kinds, "audio" in kinds)
        except (ValueError, KeyError, TypeError) as e:
            raise MediaError("ffprobe output has no duration") from e


def probe_audio(path: Path, timeout: float = 60) -> MediaInfo:
    """ffprobe of a short recording. A MediaRecorder WebM or Ogg file has no duration in its header, so when the
    container gives none the audio packets are read and the end of the last one is the duration."""
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], timeout)
    if r.returncode != 0:
        raise MediaError(f"ffprobe rejected the file: {r.stderr.decode(errors='replace')[:200]}")
    try:
        info = json.loads(r.stdout)
        kinds = {s.get("codec_type") for s in info.get("streams", [])}
        duration = float(info.get("format", {}).get("duration") or 0)
    except (ValueError, TypeError, AttributeError):
        kinds, duration = set(), 0.0
    if "audio" in kinds and duration <= 0:
        r = _run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pts_time,duration_time",
                  "-of", "csv=p=0", str(path)], timeout)
        for line in reversed(r.stdout.decode(errors="replace").split()):
            try:
                duration = sum(float(x) for x in line.split(",") if x and x != "N/A")
                break
            except ValueError:
                continue
    return MediaInfo(duration, "video" in kinds, "audio" in kinds)


class WhisperTranscriber:
    """faster-whisper with word timestamps; the model loads on first use."""

    def __init__(self, name: str, device: str | None = None, compute_type: str | None = None):
        self.name, self.device, self.compute_type, self._model = name, device, compute_type, None

    def transcribe(self, path: Path, language: str | None = None,
                   progress: Callable[[float], None] | None = None) -> Transcript:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise MediaError("faster-whisper is not installed") from e
            kw: dict = {"compute_type": self.compute_type} if self.compute_type else {}
            if self.device:   # no device: faster-whisper's "auto" (a visible GPU, else the CPU)
                dev = devices.resolve("asr", self.device)
                kw |= {"device": "cpu"} if dev == "cpu" else {"device": "cuda", "device_index": int(dev[5:])}
            self._model = WhisperModel(self.name, **kw)
        segments, info = self._model.transcribe(str(path), word_timestamps=True,
                                                **({"language": language} if language else {}))
        total = float(getattr(info, "duration", 0) or 0)
        words: list[Word] = []
        for seg in segments:   # a generator: decoding happens here
            words += [Word(float(w.start), float(w.end), w.word.strip()) for w in (seg.words or []) if w.word.strip()]
            if progress and total > 0:
                progress(min(1.0, float(seg.end) / total))
        return Transcript(words, getattr(info, "language", None))


class ContentSceneDetector:
    """PySceneDetect ContentDetector: slide-change boundaries."""

    def cuts(self, path: Path) -> list[float]:
        try:
            from scenedetect import ContentDetector, detect
        except ImportError as e:
            raise MediaError("scenedetect is not installed") from e
        return [float(start.get_seconds()) for start, _end in detect(str(path), ContentDetector())[1:]]


class FfmpegFrames:
    def __init__(self, timeout: float = 60):
        self.timeout = timeout

    def frame(self, path: Path, t: float) -> bytes:
        r = _run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                  "-f", "image2pipe", "-vcodec", "png", "-"], self.timeout)
        if r.returncode != 0 or not r.stdout.startswith(b"\x89PNG"):
            raise MediaError(f"could not read the frame at {t:.1f} s")
        return r.stdout


@dataclass
class Media:
    converter: Converter
    prober: Prober
    transcriber: Transcriber
    scenes: SceneDetector
    frames: FrameGrabber

    @classmethod
    def real(cls, settings) -> "Media":
        return cls(SofficeConverter(settings.conversion_timeout_seconds), FfprobeProber(),
                   WhisperTranscriber(settings.asr.name, settings.asr.device, settings.asr.compute_type), ContentSceneDetector(), FfmpegFrames())
