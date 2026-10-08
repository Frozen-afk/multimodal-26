"""Students, intake and self-ratings. SPEC §9 cold start, §11.1 (`POST /students`, `POST /students/{id}/intake`).

No auth: a student is picked from a list (SPEC §15). Intake turns a 1..5 rating per topic into a rating for each
concept of the topic; `learner.set_self_ratings` decides what that does to the state (a new concept gets its cold-start
prior from the rating unless a practiced prerequisite decides, an existing row only records it).
"""

from datetime import UTC, datetime

import psycopg

from app import courses, learner
from app.config import Settings
from app.models import StudentIn, StudentOut, StudentUpdate


class StudentNotFound(Exception):
    pass


class IntakeError(ValueError):
    """Bad intake request (422): an unknown topic or a rating outside 1..5."""


def _out(r: dict) -> StudentOut:
    return StudentOut(id=r["id"], name=r["name"], goals=r["goals"], exam_date=r["exam_date"], language=r["language"])


def create_student(conn: psycopg.Connection, body: StudentIn) -> StudentOut:
    return _out(conn.execute(
        "INSERT INTO students (name, goals, exam_date, language) VALUES (%s, %s, %s, %s) RETURNING *",
        (body.name.strip() or "Student", body.goals, body.exam_date, body.language)).fetchone())


def list_students(conn: psycopg.Connection) -> list[StudentOut]:
    return [_out(r) for r in conn.execute("SELECT * FROM students ORDER BY id")]


def get_student(conn: psycopg.Connection, student_id: int) -> StudentOut:
    row = conn.execute("SELECT * FROM students WHERE id = %s", (student_id,)).fetchone()
    if row is None:
        raise StudentNotFound(student_id)
    return _out(row)


def update_student(conn: psycopg.Connection, student_id: int, body: StudentUpdate) -> StudentOut:
    """Change goals, exam date or language. Only fields the client sent are touched; none of them is learner state."""
    get_student(conn, student_id)
    sent = body.model_fields_set
    for field in ("goals", "language"):
        if field in sent and getattr(body, field) is None:
            raise IntakeError(f"{field} cannot be null")
    for field in ("goals", "exam_date", "language"):      # fixed column names, never client input
        if field in sent:
            conn.execute(f"UPDATE students SET {field} = %s WHERE id = %s", (getattr(body, field), student_id))
    return get_student(conn, student_id)


def intake(conn: psycopg.Connection, settings: Settings, student_id: int, course_id: int, ratings: dict[int, int],
           now: datetime | None = None) -> int:
    """Record self-ratings per topic of the course's active taxonomy. Returns the number of concepts rated."""
    get_student(conn, student_id)
    course = courses.get_course(conn, course_id)
    version_id = course["active_taxonomy_version_id"]
    if course["state"] not in courses.CHAT_STATES or version_id is None:
        raise IntakeError(f"course is {course['state']}; intake needs an active taxonomy")
    bad = [r for r in ratings.values() if not 1 <= r <= 5]
    if bad:
        raise IntakeError(f"self-ratings must be 1..5, got {bad[0]}")
    topics = {r["id"] for r in conn.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND kind = 'topic'",
                                            (version_id,))}
    unknown = [t for t in ratings if t not in topics]
    if unknown:
        raise IntakeError(f"topic {unknown[0]} is not in the active taxonomy")
    per_concept = {r["id"]: ratings[r["parent_id"]] for r in conn.execute(
        "SELECT id, parent_id FROM concepts WHERE taxonomy_version_id = %s AND kind = 'concept'"
        " AND parent_id = ANY(%s)", (version_id, list(ratings)))}
    params = learner.load_params(conn, settings.learner_params_version)
    learner.set_self_ratings(conn, student_id, per_concept, settings.learner_params_version, params,
                             now or datetime.now(UTC))
    return len(per_concept)
