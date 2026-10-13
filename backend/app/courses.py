"""Course lifecycle. SPEC §3.2.

courses.state changes only by inserting a course_events row; a DB trigger locks
the course and rejects stale from_state and illegal pairs. This module wraps
that insert and maps the DB errors to Python exceptions.
"""

import shutil
from pathlib import Path

import psycopg
from psycopg import errors

from app.config import Settings
from app.models import CourseOut, CourseSummary, JobOut, SourceOut

# What each state allows (SPEC §3.2 table). Routes return 409 when not allowed.
CHAT_STATES = frozenset({"filling_bank", "ready", "updating"})
ASSESSMENT_STATES = frozenset({"ready", "updating"})
# Background work that is not course preparation (SQL list): one learner's input or quiz, and the Topics summaries.
LEARNER_JOBS = "('transcribe_voice', 'generate_questions', 'summarize_topics')"


class CourseError(Exception):
    pass


class CourseNotFound(CourseError):
    pass


class StaleTransition(CourseError):
    """from_state is not the current state: another writer got there first."""


class IllegalTransition(CourseError):
    """The pair is not in course_state_transitions, or the target state's CHECK failed."""


class CourseBusy(CourseError):
    """A running job could still write course data."""


def create_course(conn: psycopg.Connection, name: str, owner_user_id: int | None = None) -> dict:
    return conn.execute("INSERT INTO courses (name, owner_user_id) VALUES (%s, %s) RETURNING *",
                        (name, owner_user_id)).fetchone()


def list_courses(conn: psycopg.Connection, owner_user_id: int) -> list[CourseSummary]:
    """The user's courses, newest first."""
    return [CourseSummary(**r) for r in conn.execute(
        "SELECT id, name, state FROM courses WHERE owner_user_id = %s ORDER BY id DESC", (owner_user_id,)).fetchall()]


def get_course(conn: psycopg.Connection, course_id: int, *, lock: bool = False) -> dict:
    row = conn.execute(
        "SELECT * FROM courses WHERE id = %s" + (" FOR UPDATE" if lock else ""), (course_id,)).fetchone()
    if row is None:
        raise CourseNotFound(course_id)
    return row


def active_jobs(conn: psycopg.Connection, course_id: int) -> list[dict]:
    """Lock claimable/running pipeline jobs without waiting behind a worker's fenced transaction.
    A `transcribe_voice` job (SPEC §10.7) is a learner's chat input and a `generate_questions` job one learner's quiz
    (assessment/ondemand.py), not course work: neither is listed."""
    try:
        with conn.transaction():
            return conn.execute("SELECT id, kind, status, source_id FROM jobs WHERE course_id = %s"
                                f" AND kind NOT IN {LEARNER_JOBS}"
                                " AND status IN ('queued', 'running') ORDER BY id FOR UPDATE NOWAIT",
                                (course_id,)).fetchall()
    except errors.LockNotAvailable as e:
        raise CourseBusy("A course job is finishing; try again shortly") from e


def delete_course(conn: psycopg.Connection, course_id: int) -> None:
    get_course(conn, course_id, lock=True)
    if any(j["status"] == "running" for j in active_jobs(conn, course_id)):
        raise CourseBusy("Wait for the current job to finish before deleting this course")
    conn.execute("DELETE FROM courses WHERE id = %s", (course_id,))


def remove_course_files(data_dir: str, course_id: int) -> None:
    root = Path(data_dir).resolve()
    directory = root / str(course_id)
    if directory.is_symlink():
        directory.unlink()
    elif directory.is_dir():
        shutil.rmtree(directory)


def transition(conn: psycopg.Connection, course_id: int, to_state: str, reason: str, *,
               from_state: str | None = None, job_id: int | None = None) -> dict:
    """Move a course to `to_state` by inserting a course event; returns the updated course row.

    With `from_state`, the move fails with StaleTransition unless the course is
    still there (compare-and-set for callers that decided on stale data). Without
    it, the current state is read under a row lock, so the move applies to
    whatever state the course is in now.
    """
    if from_state is None:
        from_state = get_course(conn, course_id, lock=True)["state"]
    try:
        with conn.transaction():  # savepoint: a rejected event must not abort the caller's transaction
            conn.execute(
                "INSERT INTO course_events (course_id, from_state, to_state, reason, job_id)"
                " VALUES (%s, %s, %s, %s, %s)", (course_id, from_state, to_state, reason, job_id))
    except errors.SerializationFailure as e:
        get_course(conn, course_id)  # a missing course is not a stale transition
        raise StaleTransition(str(e.diag.message_primary)) from e
    except errors.CheckViolation as e:
        raise IllegalTransition(str(e.diag.message_primary)) from e
    return get_course(conn, course_id)


def pipeline_progress(state: str, sources: list[SourceOut], course_jobs: list[JobOut]) -> float:
    """Progress across ingestion (70%) and the topic map (30%): practice questions are written per quiz, so preparation
    ends when the taxonomy is active.

    A source reaching 100% ingestion cannot make the course 100% while the map is still being built. New uploads lower a
    previously ready course below 100% until they are processed and mapped. The `fill_bank` warm-up and a quiz's
    `generate_questions` job run on a ready course and never count here.
    """
    live = [s for s in sources if s.state != "retired"]
    ingest = sum(1.0 if s.state == "ready" else s.job.progress if s.job else 0.0 for s in live) / len(live) if live else 0.0
    active = [j for j in course_jobs if j.status in ("queued", "running")]
    visible = active or ([j for j in course_jobs if j.status == "dead"] if state == "failed" else [])
    taxonomy = next((j for j in reversed(visible) if j.kind in ("build_taxonomy", "activate_taxonomy")), None)
    if state == "created":
        return 0.0
    if state == "ingesting" or (state in ("ready", "updating") and ingest < 1.0):
        return min(0.69, 0.70 * ingest)
    if state == "building_taxonomy" or taxonomy:
        return 0.98 if taxonomy and taxonomy.kind == "activate_taxonomy" else 0.70 + 0.28 * (taxonomy.progress if taxonomy else 0)
    if state in ("ready", "filling_bank"):        # filling_bank: legacy, moved to ready by migration 0017
        return 1.0
    return min(0.99, 0.70 * ingest)


def readiness(conn: psycopg.Connection, course: dict) -> dict[str, bool]:
    """Serving capabilities are independent of bulk preparation progress."""
    if course["state"] == "archived":
        return {"chat_ready": False, "practice_ready": False, "map_ready": False}
    indexed = conn.execute(
        """SELECT EXISTS (SELECT 1 FROM sources s JOIN content_units u ON u.source_id = s.id
           WHERE s.course_id = %s AND s.state = 'ready' AND s.retired_at IS NULL
                 AND u.retired_at IS NULL AND u.origin IN ('source', 'derived') AND u.embedding IS NOT NULL) AS ready""",
        (course["id"],)).fetchone()["ready"]
    mapped = course["active_taxonomy_version_id"] is not None
    return {"chat_ready": indexed, "practice_ready": mapped and course["state"] in ASSESSMENT_STATES,
            "map_ready": mapped}


def course_out(conn: psycopg.Connection, course_id: int, settings: Settings | None = None) -> CourseOut:
    """CourseOut for GET /courses/{id}: state, sources with their latest ingest job, active-version warnings."""
    course = get_course(conn, course_id)
    version, warnings = None, []
    if course["active_taxonomy_version_id"]:
        tv = conn.execute("SELECT version, warnings FROM taxonomy_versions WHERE id = %s",
                          (course["active_taxonomy_version_id"],)).fetchone()
        version, warnings = tv["version"], [str(w) for w in tv["warnings"]]
    rows = conn.execute(
        """SELECT s.id, s.kind, s.filename, s.state, j.id AS job_id, j.kind AS job_kind, j.status, j.progress,
                  j.attempts, j.max_attempts, j.last_error
           FROM sources s
           LEFT JOIN LATERAL (SELECT * FROM jobs WHERE source_id = s.id AND kind = 'ingest_source'
                              ORDER BY id DESC LIMIT 1) j ON true
           WHERE s.course_id = %s ORDER BY s.id""", (course_id,)).fetchall()
    sources = [SourceOut(
        id=r["id"], kind=r["kind"], filename=r["filename"], state=r["state"],
        job=JobOut(id=r["job_id"], kind=r["job_kind"], status=r["status"], progress=r["progress"],
                   attempts=r["attempts"], max_attempts=r["max_attempts"], last_error=r["last_error"])
        if r["job_id"] else None) for r in rows]
    course_jobs = conn.execute(
        "SELECT id, kind, status, progress, attempts, max_attempts, last_error FROM jobs"
        f" WHERE course_id = %s AND source_id IS NULL AND kind NOT IN {LEARNER_JOBS}"
        " AND status IN ('queued', 'running', 'dead') ORDER BY id",
        (course_id,)).fetchall()
    from app.assessment import bank  # bank builds on this module
    return CourseOut(id=course["id"], name=course["name"], state=course["state"], **readiness(conn, course),
                     bank=bank.coverage(conn, settings, course) if settings else None,
                     progress=pipeline_progress(course["state"], sources, [JobOut(**j) for j in course_jobs]),
                     active_taxonomy_version=version,
                     taxonomy_warnings=warnings, sources=sources, jobs=[JobOut(**j) for j in course_jobs])
