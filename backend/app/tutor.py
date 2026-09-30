"""Chat turn. SPEC §10.5, slice 1: retrieve -> grounded answer -> save the exchange.
No micro-check, passive learner update or translation yet (slice 3). Follow-up history is
limited to earlier shown *source* claims, so outside knowledge never feeds back into answers."""

import psycopg

from app import courses, grounding, retrieval
from app.config import Settings
from app.llm import Models
from app.models import Answer

HISTORY_MESSAGES = 4
DEFAULT_STUDENT = "Demo student"


class ChatNotAllowed(Exception):
    """The course state does not allow chat (409)."""


def can_chat(conn: psycopg.Connection, course: dict) -> bool:
    """SPEC §3.2 table. Slice 1 has no taxonomy stage, so a course whose first source is ready stays in
    `ingesting`; it may chat once a source is ready. (Later slices move it on to building_taxonomy.)"""
    if course["state"] in courses.CHAT_STATES:
        return True
    if course["state"] == "ingesting":
        return conn.execute("SELECT EXISTS (SELECT 1 FROM sources WHERE course_id = %s AND state = 'ready') AS ok",
                            (course["id"],)).fetchone()["ok"]
    return False


def default_student(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT id FROM students WHERE name = %s ORDER BY id LIMIT 1", (DEFAULT_STUDENT,)).fetchone()
    if row:
        return row["id"]
    return conn.execute("INSERT INTO students (name) VALUES (%s) RETURNING id", (DEFAULT_STUDENT,)).fetchone()["id"]


def _history(conn: psycopg.Connection, student_id: int, course_id: int) -> list[tuple[str, str]]:
    rows = conn.execute(
        """SELECT m.role, m.text,
                  (SELECT string_agg(c.text, ' ' ORDER BY c.idx) FROM answer_claims c
                   WHERE c.answer_id = m.answer_id AND c.disposition = 'source') AS answer_text
           FROM chat_messages m WHERE m.student_id = %s AND m.course_id = %s
           ORDER BY m.id DESC LIMIT %s""", (student_id, course_id, HISTORY_MESSAGES)).fetchall()
    return [(r["role"], r["text"] or r["answer_text"] or "(no answer)") for r in reversed(rows)]


def chat_turn(conn: psycopg.Connection, models: Models, settings: Settings, course_id: int, message: str,
              scope: dict | None = None, student_id: int | None = None) -> Answer:
    course = courses.get_course(conn, course_id)
    if not can_chat(conn, course):
        raise ChatNotAllowed(f"course is {course['state']}; chat needs a processed source")
    student_id = student_id or default_student(conn)
    hist = _history(conn, student_id, course_id)
    conn.execute("INSERT INTO chat_messages (student_id, course_id, role, text) VALUES (%s, %s, 'user', %s)",
                 (student_id, course_id, message))
    found = retrieval.search(conn, models, settings, message, course_id, scope)
    ans = grounding.answer(conn, models, settings, message, found, hist)
    conn.execute("INSERT INTO chat_messages (student_id, course_id, role, answer_id) VALUES (%s, %s, 'assistant', %s)",
                 (student_id, course_id, ans.answer_id))
    return ans
