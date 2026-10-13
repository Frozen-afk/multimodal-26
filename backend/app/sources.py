"""Secure source upload. SPEC §11.1.

The upload is streamed to a temp file under DATA_DIR while the size cap is enforced and
the sha256 is computed. Before anything is stored it must pass: extension allow-list (a file without a listed
extension is accepted only when its first bytes are a video container), magic
bytes (not just the extension), and an open check per kind: PDF parses (not encrypted, 1..MAX_PAGES pages);
PPTX is a sane OOXML zip (no path tricks, no macros, bounded size and entry count, slides present); video is
accepted by the probe (a picture track, a bounded duration).
The stored path is generated (`{course}/{source}/original.pdf`); the client filename is only
a sanitised display label and never touches a path. A duplicate (same sha256 in the course)
returns the existing source. The source row, the course transition and the ingest job are
committed in one transaction; the file is moved into place before that commit and removed if
the commit fails.
"""

import hashlib
import os
import re
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from psycopg import errors

from app import courses, jobs
from app.config import Settings
from app.ingest.media import Media, MediaError

MB = 1024 * 1024
MAX_PAGES = 2000
MAX_ZIP_ENTRIES = 5000
MAX_UNCOMPRESSED = 1024 * MB       # a deck that expands past this is a zip bomb
MAX_RATIO = 200                        # uncompressed / compressed, over the whole archive


def _is_mp4(head: bytes) -> bool:
    return head[4:8] == b"ftyp"


def _is_ebml(head: bytes) -> bool:     # webm and mkv
    return head[:4] == b"\x1a\x45\xdf\xa3"


def _video_ext(head: bytes) -> str | None:
    """The extension to store a video under when the filename gives none: decided by the container signature."""
    if _is_mp4(head):
        return ".mp4"
    if _is_ebml(head):
        return ".webm" if b"webm" in head[:64] else ".mkv"     # the EBML DocType
    return None


# extension -> (kind, magic check, size cap)
ALLOWED = {
    ".pdf": ("pdf", lambda head: b"%PDF-" in head[:1024], 200 * MB),
    ".pptx": ("pptx", lambda head: head[:4] == b"PK\x03\x04", 200 * MB),
    ".mp4": ("video", _is_mp4, 2048 * MB),
    ".webm": ("video", _is_ebml, 2048 * MB),
    ".mkv": ("video", _is_ebml, 2048 * MB),
}


class UploadError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass
class Uploaded:
    source: dict
    job: dict | None
    created: bool


def retire(conn, settings: Settings, models, course_id: int, source_id: int) -> None:
    """Exclude a PDF from future retrieval and taxonomy while preserving prior citations and its file."""
    from app import taxonomy

    course = courses.get_course(conn, course_id, lock=True)
    try:
        active = courses.active_jobs(conn, course_id)
    except courses.CourseBusy as e:
        raise UploadError(409, str(e)) from e
    source = conn.execute("SELECT * FROM sources WHERE id = %s AND course_id = %s FOR UPDATE",
                          (source_id, course_id)).fetchone()
    if source is None:
        raise UploadError(404, "PDF not found in this course")
    if source["kind"] != "pdf":
        raise UploadError(409, "Only PDFs can be removed here")
    if source["state"] == "queued":
        queued = next((j for j in active if j["kind"] == "ingest_source" and j["status"] == "queued"
                       and j["source_id"] == source_id), None)
        if queued is None:
            raise UploadError(409, "This PDF has started processing; wait for it to finish")
        conn.execute("UPDATE jobs SET status = 'cancelled', finished_at = now() WHERE id = %s", (queued["id"],))
        conn.execute("UPDATE sources SET state = 'retired', retired_at = now(), retired_from_state = 'queued'"
                     " WHERE id = %s", (source_id,))
        if course["state"] == "ingesting" and not conn.execute(
                "SELECT 1 FROM sources WHERE course_id = %s AND state IN ('queued', 'processing') LIMIT 1",
                (course_id,)).fetchone():
            if conn.execute("SELECT 1 FROM sources WHERE course_id = %s AND state = 'ready' LIMIT 1",
                            (course_id,)).fetchone():
                taxonomy.advance_after_ingest(conn, settings, models, course_id, None)
            else:
                courses.transition(conn, course_id, "created", f"queued_source_removed:{source_id}",
                                   from_state="ingesting")
        return
    if course["state"] not in ("ready", "failed"):
        raise UploadError(409, "PDFs can be removed after the course finishes processing")
    if active:
        raise UploadError(409, "Wait for course jobs to finish before removing a PDF")
    if source["state"] not in ("ready", "failed"):
        raise UploadError(409, "Only a ready or failed PDF can be removed")
    conn.execute("UPDATE sources SET state = 'retired', retired_at = now(), retired_from_state = %s WHERE id = %s",
                 (source["state"], source_id))
    # Existing answer citations remain valid; bank questions backed only by removed material do not.
    conn.execute(
        """UPDATE questions q SET status = 'retired'
           WHERE q.course_id = %s AND q.status = 'verified'
             AND EXISTS (SELECT 1 FROM question_sources qs JOIN content_units u ON u.id = qs.unit_id
                         WHERE qs.question_id = q.id AND u.source_id = %s)
             AND NOT EXISTS (SELECT 1 FROM question_sources qs JOIN content_units u ON u.id = qs.unit_id
                             JOIN sources s ON s.id = u.source_id
                             WHERE qs.question_id = q.id AND s.state = 'ready' AND s.retired_at IS NULL
                                   AND u.retired_at IS NULL)""", (course_id, source_id))
    remaining = conn.execute("SELECT 1 FROM sources WHERE course_id = %s AND state = 'ready' LIMIT 1",
                             (course_id,)).fetchone()
    if course["state"] == "failed" and remaining:
        courses.transition(conn, course_id, "ingesting", f"failed_source_removed:{source_id}", from_state="failed")
        taxonomy.advance_after_ingest(conn, settings, models, course_id, None)
    elif remaining and source["state"] == "ready":
        taxonomy.start_build(conn, settings, models, course_id, "source_removed")
        courses.transition(conn, course_id, "updating", f"source_removed:{source_id}", from_state="ready")
    elif remaining:
        # A failed upload contributed no servable units to the active taxonomy.
        pass
    else:
        courses.transition(conn, course_id, "created", f"last_source_removed:{source_id}", from_state=course["state"])
        conn.execute("UPDATE courses SET active_taxonomy_version_id = NULL WHERE id = %s", (course_id,))


def restore(conn, settings: Settings, models, course_id: int, source_id: int) -> None:
    """Restore a removed PDF using its retained file and units, then rebuild the taxonomy."""
    from app import taxonomy

    course = courses.get_course(conn, course_id, lock=True)
    try:
        active = courses.active_jobs(conn, course_id)
    except courses.CourseBusy as e:
        raise UploadError(409, str(e)) from e
    if course["state"] not in ("created", "ready") or active:
        raise UploadError(409, "Wait for course processing to finish before restoring a PDF")
    source = conn.execute("SELECT * FROM sources WHERE id = %s AND course_id = %s FOR UPDATE",
                          (source_id, course_id)).fetchone()
    if source is None:
        raise UploadError(404, "PDF not found in this course")
    if source["kind"] != "pdf" or source["state"] != "retired":
        raise UploadError(409, "Only a removed PDF can be restored")
    if source["retired_from_state"] in ("failed", "queued"):
        conn.execute("UPDATE sources SET state = 'queued', retired_at = NULL, retired_from_state = NULL, error = NULL"
                     " WHERE id = %s", (source_id,))
        if course["state"] == "created":
            courses.transition(conn, course_id, "ingesting", f"failed_source_restored:{source_id}", from_state="created")
        jobs.enqueue(conn, "ingest_source", course_id, f"ingest_source:source:{source_id}", source_id=source_id,
                     max_attempts=settings.job_max_attempts)
        return
    conn.execute("UPDATE sources SET state = 'ready', retired_at = NULL, retired_from_state = NULL WHERE id = %s",
                 (source_id,))
    if course["state"] == "created":
        courses.transition(conn, course_id, "ingesting", f"source_restored:{source_id}", from_state="created")
        taxonomy.advance_after_ingest(conn, settings, models, course_id, None)
    else:
        taxonomy.start_build(conn, settings, models, course_id, "source_restored")
        courses.transition(conn, course_id, "updating", f"source_restored:{source_id}", from_state="ready")


def display_name(filename: str | None) -> str:
    name = re.sub(r"[\x00-\x1f\x7f]", "", (filename or "").replace("\\", "/").split("/")[-1]).strip()
    return name[:200] or "upload"


def _stream_to_temp(stream: BinaryIO, tmp_dir: Path, cap: int, magic) -> tuple[Path, str, int]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"upload-{uuid.uuid4().hex}"
    h, size, head = hashlib.sha256(), 0, b""
    try:
        with open(tmp, "wb") as f:
            while chunk := stream.read(1 * MB):
                size += len(chunk)
                if size > cap:
                    raise UploadError(413, f"file exceeds the {cap // MB} MB limit")
                if len(head) < 1024:
                    head += chunk[:1024 - len(head)]
                h.update(chunk)
                f.write(chunk)
        if size == 0:
            raise UploadError(400, "empty file")
        if not magic(head):
            raise UploadError(415, "file content does not match its extension")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp, h.hexdigest(), size


def _check_pdf(path: Path) -> None:
    import pymupdf
    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise UploadError(422, "encrypted PDFs are not supported")
            if not 1 <= doc.page_count <= MAX_PAGES:
                raise UploadError(422, f"PDF must have between 1 and {MAX_PAGES} pages")
    except UploadError:
        raise
    except Exception as e:
        raise UploadError(422, "file is not a readable PDF") from e


def _check_pptx(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            names = {i.filename for i in infos}
            if len(infos) > MAX_ZIP_ENTRIES:
                raise UploadError(422, "presentation has too many parts")
            total = sum(i.file_size for i in infos)
            if total > MAX_UNCOMPRESSED or total > MAX_RATIO * max(1, path.stat().st_size):
                raise UploadError(422, "presentation expands to an unreasonable size")
            for i in infos:
                n = i.filename
                if n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/") or i.flag_bits & 0x1:
                    raise UploadError(422, "presentation contains an unsafe or encrypted part")
            if "[Content_Types].xml" not in names or "ppt/presentation.xml" not in names:
                raise UploadError(422, "file is not a PowerPoint presentation")
            if any(n.lower().endswith("vbaproject.bin") for n in names):
                raise UploadError(422, "presentations with macros are not supported")
            slides = [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
            if not 1 <= len(slides) <= MAX_PAGES:
                raise UploadError(422, f"presentation must have between 1 and {MAX_PAGES} slides")
            if z.testzip() is not None:
                raise UploadError(422, "presentation is corrupt")
    except UploadError:
        raise
    except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, RuntimeError) as e:
        raise UploadError(422, "file is not a readable PowerPoint presentation") from e


def _check_video(path: Path, settings: Settings, media: Media | None) -> None:
    if media is None:
        raise UploadError(503, "video support is not configured")
    try:
        info = media.prober.probe(path)
    except MediaError as e:
        raise UploadError(422, "file is not a readable video") from e
    if not info.has_video:
        raise UploadError(422, "video has no picture track")
    if not 0 < info.duration <= settings.max_video_seconds:
        raise UploadError(422, f"video must be at most {settings.max_video_seconds // 60} minutes long")


def save_upload(pool, settings: Settings, course_id: int, filename: str | None, stream: BinaryIO,
                media: Media | None = None) -> Uploaded:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED:     # a video named without a useful extension: the content decides, the probe validates
        ext = _video_ext(stream.read(1024)) or ext
        stream.seek(0)
    if ext not in ALLOWED:
        raise UploadError(415, f"unsupported file type {ext or '(none)'}; allowed: {', '.join(ALLOWED)}")
    kind, magic, cap = ALLOWED[ext]
    root = Path(settings.data_dir)
    tmp, digest, size = _stream_to_temp(stream, root / ".tmp", cap, magic)
    final: Path | None = None
    try:
        {"pdf": lambda: _check_pdf(tmp), "pptx": lambda: _check_pptx(tmp),
         "video": lambda: _check_video(tmp, settings, media)}[kind]()
        with pool.connection() as conn:
            try:
                course = courses.get_course(conn, course_id, lock=True)
            except courses.CourseNotFound:
                raise UploadError(404, "course not found") from None
            if course["state"] == "archived":
                raise UploadError(409, "course is archived")
            dup = conn.execute("SELECT * FROM sources WHERE course_id = %s AND sha256 = %s",
                               (course_id, digest)).fetchone()
            if dup:
                if dup["state"] == "retired":
                    raise UploadError(409, "This file was removed from the course. Restore it from the library instead.")
                return Uploaded(dup, None, False)
            sid = conn.execute("SELECT nextval(pg_get_serial_sequence('sources', 'id')) AS id").fetchone()["id"]
            rel = f"{course_id}/{sid}/original{ext}"
            final = root / rel
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, final)
            try:
                source = conn.execute(
                    "INSERT INTO sources (id, course_id, kind, filename, path, sha256, bytes)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING *",
                    (sid, course_id, kind, display_name(filename), rel, digest, size)).fetchone()
            except errors.UniqueViolation:  # cannot happen under the course row lock; defence in depth
                raise UploadError(409, "duplicate upload in progress") from None
            if course["state"] in ("created", "failed"):
                courses.transition(conn, course_id, "ingesting", f"upload:{sid}", from_state=course["state"])
            job, _ = jobs.enqueue(conn, "ingest_source", course_id, f"ingest_source:source:{sid}", source_id=sid,
                                  max_attempts=settings.job_max_attempts)
            return Uploaded(source, job, True)
    except BaseException:
        if final is not None:
            final.unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True)
