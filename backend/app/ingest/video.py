"""Video -> transcript units chunked by slide segment + keyframe units. SPEC §5.3.

faster-whisper (word timestamps) and PySceneDetect run once per source; both results are stored in the one `asr`
run, so a retry reads them back instead of repeating the slow work. Scene cuts split the lecture into segments; a
segment longer than MAX_SEGMENT_SECONDS is split again at the sentence end nearest to an even split. Each segment
gives a `source` transcript unit (`s{n}`: the words whose midpoint lies inside it) and a `derived` figure unit
(`k{n}`: the VLM description of the middle frame, parent = the transcript unit). Progress = seconds processed /
duration; the checkpoint is {"next_segment": n}.

A video without an audio track is valid: it is not transcribed and gives keyframe units only. Every media step runs
inside `_stage`, so a failure is a MediaError that names its stage and source and never a raw exception message.
"""

import bisect
import logging
import math
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from app import jobs
from app.config import Settings
from app.ingest import figures, units
from app.ingest.media import MediaError, Word
from app.llm import Models, sha256_json
from app.worker import JobContext

log = logging.getLogger("ingest.video")

MAX_SEGMENT_SECONDS = 120.0
MIN_SEGMENT_SECONDS = 1.0
GROUP_SEGMENTS = 8            # segments per commit: at most 16 units, embedded as one batch
SENTENCE_END = (".", "!", "?", "…", "。")
ASR_VERSION = 1               # bump when segmentation changes: the stored asr run is keyed by it


@dataclass(frozen=True)
class Segment:
    index: int
    t_start: float
    t_end: float
    text: str

    @property
    def middle(self) -> float:
        return round((self.t_start + self.t_end) / 2, 3)


def _sentence_ends(words: list[Word]) -> list[float]:
    return sorted(w.end for w in words if w.text.rstrip("\"')]}").endswith(SENTENCE_END))


def _split(a: float, b: float, words: list[Word]) -> list[float]:
    """Interior split points that cut [a, b] into pieces of at most MAX_SEGMENT_SECONDS, each at the sentence end
    (else the word end, else the exact point) nearest to an even split."""
    n = math.ceil((b - a) / MAX_SEGMENT_SECONDS - 1e-9)
    ends = [t for t in _sentence_ends(words) if a < t < b]
    word_ends = sorted({w.end for w in words if a < w.end < b})
    cuts, cur = [], a
    for k in range(1, n):
        lo = max(cur + MIN_SEGMENT_SECONDS, b - MAX_SEGMENT_SECONDS * (n - k))
        hi = min(cur + MAX_SEGMENT_SECONDS, b - MIN_SEGMENT_SECONDS * (n - k))
        ideal = a + k * (b - a) / n
        for pool in (ends, word_ends):
            inside = [t for t in pool if lo <= t <= hi]
            if inside:
                cur = min(inside, key=lambda t: (abs(t - ideal), t))
                break
        else:
            cur = min(max(ideal, lo), hi)
        cuts.append(round(cur, 3))
    return cuts


def make_segments(cuts: list[float], words: list[Word], duration: float) -> list[Segment]:
    """Scene cuts -> segments (no piece shorter than MIN_SEGMENT_SECONDS) -> long ones split -> words assigned."""
    bounds = [0.0]
    for c in sorted(set(cuts)):
        if c - bounds[-1] >= MIN_SEGMENT_SECONDS and duration - c >= MIN_SEGMENT_SECONDS:
            bounds.append(round(c, 3))
    bounds.append(round(duration, 3))
    spans: list[tuple[float, float]] = []
    for a, b in pairwise(bounds):
        points = [a, *(_split(a, b, words) if b - a > MAX_SEGMENT_SECONDS else []), b]
        spans.extend(pairwise(points))
    ordered = sorted(words, key=lambda w: (w.start, w.end))
    mids = [(w.start + w.end) / 2 for w in ordered]
    out = []
    for i, (a, b) in enumerate(spans):
        lo = bisect.bisect_left(mids, a)
        hi = len(mids) if i == len(spans) - 1 else bisect.bisect_left(mids, b)   # the last segment takes stragglers
        out.append(Segment(i, a, b, " ".join(w.text for w in ordered[lo:hi]).strip()))
    return out


def _stamp(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _file(settings: Settings, source: dict) -> Path:
    root = Path(settings.data_dir).resolve()
    p = (root / source["path"]).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise MediaError("stored video is missing")
    return p


@contextmanager
def _stage(name: str, source: dict, root: Path) -> Iterator[None]:
    """Run one media step. A MediaError gets the stage and the source id; any other exception becomes a MediaError
    whose reason is fixed text and whose cause is the exception type and the code location (file name and line), so
    neither a raw message nor a filesystem path reaches the job or the source."""
    try:
        yield
    except jobs.LeaseLost:
        raise
    except MediaError as e:
        e.stage, e.source_id = e.stage or name, source["id"]
        e.reason = e.reason.replace(str(root / source["path"]), "<file>").replace(str(root), "<data>")
        raise
    except Exception as e:
        frames = traceback.extract_tb(e.__traceback__)
        at = f"@{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
        raise MediaError(f"unexpected failure during {name.replace('_', ' ')}", stage=name, source_id=source["id"],
                         retryable=isinstance(e, OSError | MemoryError), cause=f"{type(e).__name__}{at}") from e


def _words(raw) -> list[Word]:
    """Words from a transcript or a stored asr run, each checked to be (start, end, text) with finite times."""
    out = []
    for w in raw or []:
        if not isinstance(w, Word):
            if not isinstance(w, list | tuple) or len(w) != 3:
                raise MediaError("a transcript word is not (start, end, text)")
            w = Word(*w)
        try:
            a, b = float(w.start), float(w.end)
        except (TypeError, ValueError) as e:
            raise MediaError("a transcript word has no usable timestamps") from e
        if not (math.isfinite(a) and math.isfinite(b)):
            raise MediaError("a transcript word has no usable timestamps")
        out.append(Word(a, b, str(w.text)))
    return out


def _cuts(raw) -> list[float]:
    try:
        return [c for c in map(float, raw or []) if math.isfinite(c)]
    except (TypeError, ValueError) as e:
        raise MediaError("a scene cut is not a number of seconds") from e


def run_video(ctx: JobContext, settings: Settings, models: Models, source: dict) -> None:
    media, root = models.media, Path(settings.data_dir).resolve()
    with _stage("probe", source, root):
        path = _file(settings, source)
        info = media.prober.probe(path)
        if not info.has_video:
            raise MediaError("the file has no picture track (audio only): a video is required")
        if not (math.isfinite(info.duration) and 0 < info.duration <= settings.max_video_seconds):
            raise MediaError(f"the video duration is unknown or not between 0 s and {settings.max_video_seconds} s")

    asr_params = {"asr": settings.asr.name, "asr_version": settings.asr.version, "word_timestamps": True,
                  "scene_detector": "ContentDetector", "segment_version": ASR_VERSION}
    asr_sha = sha256_json({"source": source["sha256"], **asr_params})
    with ctx.transaction() as conn:
        run = models.find_run(conn, "asr", asr_sha)
    words = cuts = None
    if run:
        try:
            words, cuts = _words(run["output"]["words"]), _cuts(run["output"]["cuts"])
        except (MediaError, KeyError, TypeError):   # a stored run of another shape: redo the work
            log.warning("video %s: stored asr run %s is malformed, transcribing again", source["id"], run["id"])
            words = cuts = None
    if words is None or cuts is None:
        ctx.check_lease()
        if info.has_audio:
            with _stage("transcription", source, root):
                words = _words(getattr(media.transcriber.transcribe(path), "words", None))
        else:   # a silent video is valid: keyframes only. Decoding a missing audio stream is what must not happen
            log.info("video %s has no audio track: keyframes only", source["id"])
            words = []
        ctx.check_lease()
        with _stage("scene_detection", source, root):
            cuts = _cuts(media.scenes.cuts(path))
    asr_output = {"words": [[w.start, w.end, w.text] for w in words], "cuts": cuts, "duration": info.duration}
    with_frames = settings.extract_figures
    with _stage("segmentation", source, root):
        segments = make_segments(cuts, words, info.duration)
        keys = [k for s in segments
                for k in ((f"s{s.index}",) if s.text else ()) + ((f"k{s.index}",) if with_frames else ())]
        if not keys and not info.has_audio:
            raise MediaError("audio stream required: the video has no audio track and keyframe extraction is off")
        if not keys:
            raise MediaError("the video has no speech and no keyframes to describe")
    asr_run = ("asr", asr_params, asr_sha, asr_output)
    embed_model = models.model_id("embed")
    start = int((ctx.job["checkpoint"] or {}).get("next_segment", 0))
    if start >= len(segments):      # the checkpoint belongs to a different segmentation: start over (upserts)
        start = 0

    for first in range(start, len(segments), GROUP_SEGMENTS):
        ctx.check_lease()
        group: list[units.Item] = []
        for s in segments[first:first + GROUP_SEGMENTS]:
            if s.text:
                group.append(units.Item(f"s{s.index}", "source", "transcript", 0, s.text, t_start=s.t_start, t_end=s.t_end))
            if with_frames:
                with _stage("frame_extraction", source, root):
                    png = media.frames.frame(path, s.middle)
                    if not isinstance(png, bytes) or not png.startswith(b"\x89PNG"):
                        raise MediaError(f"no frame could be read at {_stamp(s.middle)}")
                ctx.fence()
                item = units.Item(f"k{s.index}", "derived", "figure", 0, t_start=s.t_start, t_end=s.t_end,
                                  parent_key=f"s{s.index}" if s.text else None)
                item.artifact = figures.write_artifact(root, source, "keyframe", item.key, png)
                done = figures.describe(models, ctx.id, png, f"a frame of a lecture video at {_stamp(s.middle)}")
                item.text, item.run_id = done.output.description.strip(), done.run_id
                group.append(item)
        order = {k: i for i, k in enumerate(keys)}
        for it in group:
            it.order = order[it.key]
        vectors, recs = models.embed_batches([it.text for it in group]) if group else ([], [])
        for it, v in zip(group, vectors, strict=True):
            it.vector = v
        last = min(first + GROUP_SEGMENTS, len(segments))
        units.publish(ctx, settings, models, source, group, recs=recs, progress=segments[last - 1].t_end / info.duration,
                      checkpoint={"next_segment": last}, keys=keys, embed_model=embed_model,
                      final=last >= len(segments), parse_run=asr_run, data_dir=root)
    log.info("video %s ingested: %s segments", source["id"], len(segments))
