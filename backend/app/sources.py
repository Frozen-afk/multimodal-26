"""Secure source upload. SPEC §11.1.

The upload is streamed to a temp file under DATA_DIR while the size cap is enforced and
the sha256 is computed. Before anything is stored it must pass: extension allow-list, magic
bytes (not just the extension), an actual parse-open (not encrypted, 1..MAX_PAGES pages).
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
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from psycopg import errors

from app import courses, jobs
from app.config import Settings

MB = 1024 * 1024
MAX_PAGES = 2000
# extension -> (kind, magic check, size cap). Slice 4 adds pptx and video.
ALLOWED = {".pdf": ("pdf", lambda head: b"%PDF-" in head[:1024], 200 * MB)}


class UploadError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass
class Uploaded:
    source: dict
    job: dict | None
    created: bool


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


def save_upload(pool, settings: Settings, course_id: int, filename: str | None, stream: BinaryIO) -> Uploaded:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise UploadError(415, f"unsupported file type {ext or '(none)'}; allowed now: {', '.join(ALLOWED)}")
    kind, magic, cap = ALLOWED[ext]
    root = Path(settings.data_dir)
    tmp, digest, size = _stream_to_temp(stream, root / ".tmp", cap, magic)
    final: Path | None = None
    try:
        _check_pdf(tmp)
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
