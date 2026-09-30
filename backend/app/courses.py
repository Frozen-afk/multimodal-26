"""Course lifecycle. SPEC §3.2.

courses.state changes only by inserting a course_events row; a DB trigger locks
the course and rejects stale from_state and illegal pairs. This module wraps
that insert and maps the DB errors to Python exceptions.
"""

import psycopg
from psycopg import errors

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
