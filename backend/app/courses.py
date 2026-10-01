"""Course lifecycle. SPEC §3.2.

courses.state changes only by inserting a course_events row; a DB trigger locks
the course and rejects stale from_state and illegal pairs. This module wraps
that insert and maps the DB errors to Python exceptions.
"""

import psycopg
from psycopg import errors

from app.models import CourseOut, CourseSummary, JobOut, SourceOut

# What each state allows (SPEC §3.2 table). Routes return 409 when not allowed.
CHAT_STATES = frozenset({"filling_bank", "ready", "updating"})
ASSESSMENT_STATES = frozenset({"ready", "updating"})


class CourseError(Exception):
    pass


class CourseNotFound(CourseError):
    pass


class StaleTransition(CourseError):
    """from_state is not the current state: another writer got there first."""


class IllegalTransition(CourseError):
    """The pair is not in course_state_transitions, or the target state's CHECK failed."""


def create_course(conn: psycopg.Connection, name: str) -> dict:
    return conn.execute("INSERT INTO courses (name) VALUES (%s) RETURNING *", (name,)).fetchone()


def list_courses(conn: psycopg.Connection) -> list[CourseSummary]:
    """Every course, newest first."""
    return [CourseSummary(**r) for r in conn.execute("SELECT id, name, state FROM courses ORDER BY id DESC").fetchall()]


def get_course(conn: psycopg.Connection, course_id: int, *, lock: bool = False) -> dict:
    row = conn.execute(
        "SELECT * FROM courses WHERE id = %s" + (" FOR UPDATE" if lock else ""), (course_id,)).fetchone()
    if row is None:
        raise CourseNotFound(course_id)
    return row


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


def course_out(conn: psycopg.Connection, course_id: int) -> CourseOut:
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
        " WHERE course_id = %s AND source_id IS NULL AND status IN ('queued', 'running', 'dead') ORDER BY id",
        (course_id,)).fetchall()
    return CourseOut(id=course["id"], name=course["name"], state=course["state"], active_taxonomy_version=version,
                     taxonomy_warnings=warnings, sources=sources, jobs=[JobOut(**j) for j in course_jobs])
