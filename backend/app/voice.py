"""Voice input for tutor chat. SPEC §10.7.

A recorded question is uploaded, checked and stored, and a durable `transcribe_voice` job transcribes it with the
configured ASR model (the worker's faster-whisper, the one that transcribes lecture video). The API never loads the
model. The transcript goes back to the browser, into the normal chat input; the learner edits and sends it like typed
text, so nothing here reaches retrieval, grading or the learner model.

Upload checks, in order: declared container allow-list, size cap while streaming, magic bytes, then `ffprobe`: audio
only, and a duration measured by the server within the limit. The stored path is generated and the audio is never
served back. A transcription has no state of its own: it is the state of its job (`dead` is shown as `failed`).
One recording per student and course is in flight at a time (the job's dedupe key); the same bytes sent again return
the transcription that is already there.
"""

import os
import shutil
import time
from pathlib import Path
from typing import BinaryIO, Literal

import psycopg
from pydantic import BaseModel

from app import courses, jobs, sources, students
from app.config import Settings
from app.ingest import media
from app.sources import MB, UploadError

KIND = "transcribe_voice"
MAX_ATTEMPTS = 2            # bad audio fails the same way every time
PRIORITY = 10               # a learner is waiting: ahead of ingestion and bank fill
MIN_SECONDS = 0.3
STALE_TMP_SECONDS = 3600
Language = Literal["auto", "en", "hi"]
# Declared container -> (stored extension, magic check). What MediaRecorder writes: WebM (Chrome, Firefox), Ogg (Firefox),
# MP4 (Safari).
CONTAINERS = {
    "audio/webm": ("webm", sources._is_ebml),
    "audio/ogg": ("ogg", lambda head: head[:4] == b"OggS"),
    "audio/mp4": ("m4a", sources._is_mp4),
}
STATUS = {"queued": "queued", "running": "running", "succeeded": "succeeded", "dead": "failed", "cancelled": "cancelled"}


class VoiceNotFound(Exception):
    pass


class VoiceStateError(Exception):
    """The transcription is not in a state that allows the action (409)."""


class VoiceConfig(BaseModel):
    max_seconds: int
    max_bytes: int
    languages: list[Language]
    mime_types: list[str]


class VoiceOut(BaseModel):
    id: int
    course_id: int
    student_id: int
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    progress: float
    language: Language
    detected_language: str | None
    transcript: str | None
    duration_seconds: float
    error: str | None
    can_retry: bool


def config(settings: Settings) -> VoiceConfig:
    return VoiceConfig(max_seconds=settings.voice_max_seconds, max_bytes=settings.voice_max_mb * MB,
                       languages=["auto", "en", "hi"], mime_types=list(CONTAINERS))


def _tmp_dir(settings: Settings) -> Path:
    return Path(settings.data_dir) / ".tmp" / "voice"


def sweep_tmp(settings: Settings) -> None:
    """Remove upload temp files a killed process left behind. Called at API startup."""
    for f in _tmp_dir(settings).glob("upload-*"):
        try:
            if time.time() - f.stat().st_mtime > STALE_TMP_SECONDS:
                f.unlink()
        except OSError:
            pass


def _row(conn: psycopg.Connection, where: str, *args) -> dict | None:
    return conn.execute(
        f"""SELECT v.*, j.status AS job_status, j.progress, j.last_error
            FROM voice_transcriptions v JOIN jobs j ON j.id = v.job_id WHERE {where}""", args).fetchone()


def _out(r: dict) -> VoiceOut:
    status = STATUS[r["job_status"]]
    return VoiceOut(id=r["id"], course_id=r["course_id"], student_id=r["student_id"], status=status,
                    progress=r["progress"], language=r["requested_language"], detected_language=r["detected_language"],
                    transcript=r["transcript"], duration_seconds=r["duration_seconds"],
                    error=(r["last_error"] or "transcription failed")[:300] if status == "failed" else None,
                    can_retry=status == "failed" and r["audio_path"] is not None)


def get(conn: psycopg.Connection, voice_id: int) -> VoiceOut:
    row = _row(conn, "v.id = %s", voice_id)
    if row is None:
        raise VoiceNotFound(voice_id)
    return _out(row)


def pending(conn: psycopg.Connection, student_id: int, course_id: int) -> VoiceOut | None:
    """The transcription the client has not taken yet: in flight, finished while it was away, or failed."""
    row = _row(conn, "v.student_id = %s AND v.course_id = %s AND v.acknowledged_at IS NULL"
                     " AND j.status <> 'cancelled' ORDER BY v.id DESC LIMIT 1", student_id, course_id)
    return _out(row) if row else None


def _drop_audio(conn: psycopg.Connection, settings: Settings, row: dict) -> None:
    if row["audio_path"]:
        (Path(settings.data_dir) / row["audio_path"]).unlink(missing_ok=True)
        conn.execute("UPDATE voice_transcriptions SET audio_path = NULL, audio_deleted_at = now() WHERE id = %s",
                     (row["id"],))


def create(pool, settings: Settings, course_id: int, student_id: int, language: str, content_type: str | None,
           stream: BinaryIO) -> tuple[VoiceOut, bool]:
    """Check and store a recording and queue its transcription. Returns (transcription, created)."""
    mime = (content_type or "").split(";")[0].strip().lower()   # "audio/webm;codecs=opus"
    if mime not in CONTAINERS:
        raise UploadError(415, f"unsupported audio type {mime or '(none)'}; allowed: {', '.join(CONTAINERS)}")
    if shutil.which("ffprobe") is None:
        raise UploadError(503, "voice input is not configured on this server (ffprobe is missing)")
    ext, magic = CONTAINERS[mime]
    root = Path(settings.data_dir)
    tmp, digest, size = sources._stream_to_temp(stream, _tmp_dir(settings), settings.voice_max_mb * MB, magic)
    final: Path | None = None
    try:
        try:
            info = media.probe_audio(tmp)
        except media.MediaError as e:
            raise UploadError(422, "recording is not readable audio") from e
        if not info.has_audio or info.has_video:
            raise UploadError(422, "recording must be audio only")
        if not MIN_SECONDS <= info.duration <= settings.voice_max_seconds:
            raise UploadError(422, f"recording must be between {MIN_SECONDS} and {settings.voice_max_seconds} seconds long")
        with pool.connection() as conn:
            courses.get_course(conn, course_id)
            students.get_student(conn, student_id)
            job, created = jobs.enqueue(conn, KIND, course_id, f"{KIND}:student:{student_id}:course:{course_id}",
                                        priority=PRIORITY, max_attempts=MAX_ATTEMPTS)
            if not created:
                row = _row(conn, "v.job_id = %s", job["id"])
                if row and row["sha256"] == digest:
                    return _out(row), False
                raise UploadError(409, "another recording is still being transcribed")
            # Earlier results the client never took are superseded by this recording.
            for old in conn.execute("SELECT * FROM voice_transcriptions WHERE student_id = %s AND course_id = %s"
                                    " AND acknowledged_at IS NULL", (student_id, course_id)).fetchall():
                _drop_audio(conn, settings, old)
                conn.execute("UPDATE voice_transcriptions SET acknowledged_at = now() WHERE id = %s", (old["id"],))
            vid = conn.execute(
                "SELECT nextval(pg_get_serial_sequence('voice_transcriptions', 'id')) AS id").fetchone()["id"]
            rel = f"{course_id}/voice/{vid}.{ext}"
            final = root / rel
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, final)
            conn.execute(
                """INSERT INTO voice_transcriptions (id, student_id, course_id, job_id, audio_path, mime, sha256, bytes,
                                                     duration_seconds, requested_language)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (vid, student_id, course_id, job["id"], rel, mime, digest, size, info.duration, language))
            return get(conn, vid), True
    except BaseException:
        if final is not None:
            final.unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True)


def close(conn: psycopg.Connection, settings: Settings, voice_id: int) -> VoiceOut:
    """Cancel a transcription that is queued, running or failed, or mark a finished one as taken by the client.

    A running job loses its lease here, so the worker's next fenced write raises LeaseLost and it writes nothing.
    The raw audio of a cancelled recording is deleted; the row stays as provenance.
    """
    row = _row(conn, "v.id = %s FOR UPDATE OF v, j", voice_id)
    if row is None:
        raise VoiceNotFound(voice_id)
    if row["job_status"] in ("queued", "running", "dead"):
        conn.execute("UPDATE job_attempts SET ended_at = now(), outcome = 'cancelled' WHERE job_id = %s AND ended_at IS NULL",
                     (row["job_id"],))
        conn.execute(
            """UPDATE jobs SET status = 'cancelled', finished_at = now(),
                      lease_token = NULL, lease_owner = NULL, lease_expires_at = NULL WHERE id = %s""", (row["job_id"],))
        _drop_audio(conn, settings, row)
        conn.execute("UPDATE voice_transcriptions SET finished_at = coalesce(finished_at, now()) WHERE id = %s",
                     (voice_id,))
    conn.execute("UPDATE voice_transcriptions SET acknowledged_at = coalesce(acknowledged_at, now()) WHERE id = %s",
                 (voice_id,))
    return get(conn, voice_id)


def retry(conn: psycopg.Connection, voice_id: int) -> VoiceOut:
    """Requeue a failed transcription of audio that is still stored."""
    row = _row(conn, "v.id = %s FOR UPDATE OF v", voice_id)
    if row is None:
        raise VoiceNotFound(voice_id)
    if row["job_status"] != "dead" or row["audio_path"] is None:
        raise VoiceStateError("only a failed transcription whose recording is still stored can be retried")
    try:
        jobs.retry(conn, row["job_id"])
    except (jobs.JobStateError, jobs.JobConflict) as e:
        raise VoiceStateError(str(e)) from e
    conn.execute("UPDATE voice_transcriptions SET acknowledged_at = NULL WHERE id = %s", (voice_id,))
    return get(conn, voice_id)


def make_transcribe_voice(settings: Settings, models):
    """Handler for `transcribe_voice` jobs. The model call runs outside any transaction; a cancelled job is noticed
    at the next progress write."""
    def run(ctx) -> None:
        with ctx.transaction() as conn:
            row = conn.execute("SELECT * FROM voice_transcriptions WHERE job_id = %s", (ctx.id,)).fetchone()
        if row is None or not row["audio_path"]:
            raise media.MediaError("the recording is no longer stored")
        path = Path(settings.data_dir) / row["audio_path"]
        ctx.progress(0.05)
        result = models.media.transcriber.transcribe(
            path, language=None if row["requested_language"] == "auto" else row["requested_language"],
            progress=lambda p: ctx.progress(0.05 + 0.9 * p))
        text = " ".join(w.text for w in result.words)
        with ctx.transaction() as conn:
            conn.execute(
                """UPDATE voice_transcriptions SET transcript = %s, detected_language = %s, asr_model_id = %s,
                          finished_at = now() WHERE id = %s""", (text, result.language, models.model_id("asr"), row["id"]))
            if settings.voice_delete_audio:
                conn.execute("UPDATE voice_transcriptions SET audio_path = NULL, audio_deleted_at = now() WHERE id = %s",
                             (row["id"],))
            ctx.finish(conn)
        if settings.voice_delete_audio:
            # ponytail: a crash between the commit above and this unlink leaves one orphan file under
            # {course}/voice/ until the course is deleted; add a sweep if that ever matters.
            path.unlink(missing_ok=True)
    return run
