"""Chat turn. SPEC §10.5: retrieve -> grounded answer -> save the exchange -> passive exposure -> micro-check.

With `TUTOR_ENRICHMENT` (default on) the retrieval classifies the question and the answer is a typed lesson
(`Answer.lesson`, SPEC §8.2) that may carry general knowledge in separate, uncited `outside` claims (SPEC §8.1).
Nothing below reads those claims or the lesson structure: exposure, the micro-check and the
follow-up history use cited units and `source` claims only.

Passive exposure (`learner_events.kind = 'passive'`) counts only units cited by shown *source* claims, so outside
knowledge never reaches the learner model. The micro-check is a one-question `microcheck` assessment on the main
answered concept; answering it (`POST /attempts/{id}`) is a normal observation. A refused answer has neither. For a
student whose language is Hindi the shown claims are translated last (`translate.py`), after grounding and the learner
update, so translation cannot change retrieval, citations, grading or learner state. Follow-up history is limited to earlier shown *source* claims, so outside
knowledge never feeds back into answers."""

import logging
import time
from datetime import UTC, datetime

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from app import courses, grounding, learner, retrieval, students, translate, tutor_context
from app.assessment import bank, selection
from app.config import Settings
from app.llm import LLMError, Models
from app.models import Answer, ChatTurn

log = logging.getLogger("tutor")

HISTORY_MESSAGES = 4
CONVERSATION_TURNS = 50   # turns shown when a conversation is opened again
DEFAULT_STUDENT = "Demo student"


class ChatNotAllowed(Exception):
    """The course state does not allow chat (409)."""


def can_chat(conn: psycopg.Connection, course: dict) -> bool:
    """Chat needs indexed evidence, not a completed concept map or question bank."""
    return courses.readiness(conn, course)["chat_ready"]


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
           FROM chat_messages m WHERE m.student_id = %s AND m.course_id = %s AND m.cleared_at IS NULL
           ORDER BY m.id DESC LIMIT %s""", (student_id, course_id, HISTORY_MESSAGES)).fetchall()
    return [(r["role"], r["text"] or r["answer_text"] or "(no answer)") for r in reversed(rows)]


def chat_turn(conn: psycopg.Connection, models: Models, settings: Settings, course_id: int, message: str,
              scope: dict | None = None, student_id: int | None = None,
              voice_transcription_id: int | None = None, *, response_mode: str = "brief") -> Answer:
    started = time.monotonic()
    course = courses.get_course(conn, course_id)
    if not can_chat(conn, course):
        raise ChatNotAllowed(f"course is {course['state']}; chat needs at least one fully indexed source")
    if response_mode not in ("brief", "deep"):
        raise ValueError("response_mode must be brief or deep")
    student_id = student_id or default_student(conn)
    hist = _history(conn, student_id, course_id)
    # Provenance only (SPEC §10.7): the transcript this message started from, if it is this student's in this course.
    question_id = conn.execute(
        """INSERT INTO chat_messages (student_id, course_id, role, text, voice_transcription_id, response_mode, source_ids)
           VALUES (%s, %s, 'user', %s, (SELECT id FROM voice_transcriptions
                                         WHERE id = %s AND student_id = %s AND course_id = %s), %s, %s)
           RETURNING id""",
        (student_id, course_id, message, voice_transcription_id, student_id, course_id, response_mode,
         list((scope or {}).get("source_ids") or []))).fetchone()["id"]
    found = retrieval.search(conn, models, settings, message, course_id, scope, enrich=settings.tutor_enrichment)
    retrieved = time.monotonic()
    context = tutor_context.build(conn, settings, student_id, course, list(found.unit_ids))
    ans = grounding.answer(conn, models, settings, message, found, hist, learner_context=context,
                           response_mode=response_mode)
    grounded = time.monotonic()
    reply_id = conn.execute(
        """INSERT INTO chat_messages (student_id, course_id, role, answer_id, question_id)
           VALUES (%s, %s, 'assistant', %s, %s) RETURNING id""",
        (student_id, course_id, ans.answer_id, question_id)).fetchone()["id"]
    if not ans.refused:
        _learn(conn, models, settings, course, student_id, ans)
        learned = time.monotonic()
        if students.get_student(conn, student_id).language == "hi":
            translate.translate_answer(conn, models, ans)
    else:
        learned = grounded
    # The answer as the client gets it, so the conversation can be shown again as it was (conversation()).
    conn.execute("UPDATE chat_messages SET answer = %s WHERE id = %s", (Jsonb(ans.model_dump(mode="json")), reply_id))
    ended = time.monotonic()
    log.info("chat_timing course=%s retrieval_ms=%d grounding_ms=%d learning_ms=%d translation_ms=%d total_ms=%d",
             course_id, round((retrieved - started) * 1000), round((grounded - retrieved) * 1000),
             round((learned - grounded) * 1000), round((ended - learned) * 1000), round((ended - started) * 1000))
    return ans


def conversation(conn: psycopg.Connection, student_id: int, course_id: int,
                 limit: int = CONVERSATION_TURNS) -> list[ChatTurn]:
    """The student's conversation in this course since it was last cleared, oldest first: each question with how it was
    asked and the answer it got. Messages from before answers were kept (0014) have no answer and are left out."""
    rows = conn.execute(
        """SELECT q.id, q.text, coalesce(q.response_mode, 'brief') AS response_mode, a.answer,
                  (SELECT coalesce(json_agg(json_build_object('id', s.id, 'filename', s.filename)
                                            ORDER BY array_position(q.source_ids, s.id)), '[]')
                   FROM sources s WHERE s.id = ANY(q.source_ids)) AS sources
           FROM chat_messages q JOIN chat_messages a ON a.question_id = q.id AND a.answer IS NOT NULL
           WHERE q.role = 'user' AND q.student_id = %s AND q.course_id = %s AND q.cleared_at IS NULL
           ORDER BY q.id DESC LIMIT %s""", (student_id, course_id, limit)).fetchall()
    turns = []
    for r in reversed(rows):
        try:
            answer = Answer.model_validate(r["answer"])
        except ValidationError:                        # saved by an older answer format: show the question alone
            log.warning("chat message %s has an answer that no longer validates", r["id"])
            answer = None
        turns.append(ChatTurn(id=r["id"], question=r["text"], response_mode=r["response_mode"],
                              sources=r["sources"], answer=answer))
    return turns


def clear_conversation(conn: psycopg.Connection, student_id: int, course_id: int) -> None:
    """Start over: the conversation is no longer shown, nor given to the tutor as history."""
    conn.execute("UPDATE chat_messages SET cleared_at = now() WHERE student_id = %s AND course_id = %s AND cleared_at IS NULL",
                 (student_id, course_id))


def _learn(conn: psycopg.Connection, models: Models, settings: Settings, course: dict, student_id: int,
           ans: Answer) -> None:
    """Passive exposure on the concepts of the cited units, then one micro-check on the main one."""
    if course["active_taxonomy_version_id"] is None:
        return
    mass: dict[int, float] = {}
    order: dict[int, int] = {}
    role: dict[int, int] = {}                        # best role of the concept's tags (definition first)
    for r in conn.execute(
            """SELECT uc.concept_id, uc.weight, uc.role, c.syllabus_order FROM unit_concepts uc
               JOIN concepts c ON c.id = uc.concept_id
               WHERE uc.unit_id = ANY(%s) AND uc.taxonomy_version_id = %s AND uc.status = 'accepted'""",
            ([c.unit_id for c in ans.citations], course["active_taxonomy_version_id"])):
        mass[r["concept_id"]] = mass.get(r["concept_id"], 0.0) + r["weight"]
        order[r["concept_id"]] = r["syllabus_order"]
        role[r["concept_id"]] = min(role.get(r["concept_id"], 9), bank.ROLE_ORDER[r["role"]])
    if not mass:
        return
    now = datetime.now(UTC)
    params = learner.load_params(conn, settings.learner_params_version)
    learner.apply_passive(conn, student_id, ans.answer_id, sorted(mass), settings.learner_params_version, params, now)
    if course["state"] not in courses.ASSESSMENT_STATES:
        return
    main = min(mass, key=lambda c: (-round(mass[c], 6), role[c], order[c], c))   # most tag weight, then a definition beats a mention
    try:
        with conn.transaction():                     # a micro-check that cannot be made must not lose the answer
            _, attempts = selection.create_assessment(conn, models, settings, student_id, course["id"], "microcheck",
                                                      {"concept_ids": [main]}, 1, now=now)
            ans.micro_check = selection.question_out(conn, attempts[0])
    except (selection.SelectionError, LLMError) as e:
        log.info("no micro-check for concept %s: %s", main, e)
