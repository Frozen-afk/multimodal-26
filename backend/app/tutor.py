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
from app.models import Answer, ChatTurn, Claim, Lesson, TranslatedClaims, VerificationLevel

log = logging.getLogger("tutor")

HISTORY_MESSAGES = 4
CONVERSATION_TURNS = 50   # turns shown when a conversation is opened again
PENDING_MINUTES = 30      # a question still unanswered after this long was interrupted (the server stopped meanwhile)
ANSWER_FAILED = "The tutor could not answer this question. Ask it again."
ANSWER_INTERRUPTED = "This question was interrupted before its answer was ready. Ask it again."
ANSWER_UNAVAILABLE = "This answer can no longer be shown. Ask the question again."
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
    conn.commit()   # the question is shown (as pending) while the answer is prepared, also after a reload
    try:
        ans, retrieved, grounded, learned = _answer(conn, models, settings, course, student_id, message, scope, hist,
                                                    response_mode, question_id, started)
    except Exception as e:
        conn.rollback()
        reason = str(e) if isinstance(e, retrieval.RetrievalError) else ANSWER_FAILED
        conn.execute("UPDATE chat_messages SET error = %s WHERE id = %s", (reason[:500], question_id))
        conn.commit()
        raise
    ended = time.monotonic()
    conn.execute("UPDATE answers SET latency_ms = %s WHERE id = %s",
                 (round((ended - started) * 1000), ans.answer_id))
    log.info("chat_timing course=%s retrieval_ms=%d grounding_ms=%d learning_ms=%d translation_ms=%d total_ms=%d",
             course_id, round((retrieved - started) * 1000), round((grounded - retrieved) * 1000),
             round((learned - grounded) * 1000), round((ended - learned) * 1000), round((ended - started) * 1000))
    return ans


def _answer(conn: psycopg.Connection, models: Models, settings: Settings, course: dict, student_id: int, message: str,
            scope: dict | None, hist: list[tuple[str, str]], response_mode: str, question_id: int,
            started: float) -> tuple[Answer, float, float, float]:
    """Retrieve, ground, learn and translate one question; the answer is saved as the reply to `question_id`."""
    course_id = course["id"]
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
    return ans, retrieved, grounded, learned


def conversation(conn: psycopg.Connection, student_id: int, course_id: int,
                 limit: int = CONVERSATION_TURNS) -> list[ChatTurn]:
    """The student's conversation in this course since it was last cleared, oldest first: each question with how it was
    asked and the answer it got, or whether the answer is still being prepared or failed. An answer saved before
    answers were kept whole (0014) is rebuilt from the stored answer once and saved."""
    # During the UI merge regression, replies were again saved without question_id. Repair only these legacy
    # atomic question/reply pairs in this caller's course; new in-flight turns already have an explicit link.
    conn.execute(
        """WITH nearest AS (
             SELECT DISTINCT ON (a.id) a.id AS reply, q.id AS question
             FROM chat_messages a JOIN chat_messages q
               ON q.role = 'user' AND q.student_id = a.student_id AND q.course_id = a.course_id AND q.id < a.id
             WHERE a.role = 'assistant' AND a.question_id IS NULL AND a.student_id = %s AND a.course_id = %s
               AND a.cleared_at IS NULL AND q.cleared_at IS NULL
               AND NOT EXISTS (SELECT 1 FROM chat_messages x WHERE x.question_id = q.id)
             ORDER BY a.id, q.id DESC
           ), pairs AS (SELECT DISTINCT ON (question) reply, question FROM nearest ORDER BY question, reply)
           UPDATE chat_messages m SET question_id = p.question FROM pairs p WHERE m.id = p.reply""",
        (student_id, course_id))
    rows = conn.execute(
        """SELECT q.id, q.text, coalesce(q.response_mode, 'brief') AS response_mode, q.error,
                  q.created_at > now() - make_interval(mins => %s) AS recent, a.id AS reply_id, a.answer_id, a.answer,
                  (SELECT coalesce(json_agg(json_build_object('id', s.id, 'filename', s.filename)
                                            ORDER BY array_position(q.source_ids, s.id)), '[]')
                   FROM sources s WHERE s.id = ANY(q.source_ids)) AS sources
           FROM chat_messages q LEFT JOIN chat_messages a ON a.question_id = q.id
           WHERE q.role = 'user' AND q.student_id = %s AND q.course_id = %s AND q.cleared_at IS NULL
           ORDER BY q.id DESC LIMIT %s""", (PENDING_MINUTES, student_id, course_id, limit)).fetchall()
    turns = []
    for r in reversed(rows):
        turn = ChatTurn(id=r["id"], question=r["text"], response_mode=r["response_mode"], sources=r["sources"])
        if r["reply_id"] is not None:
            turn.answer = _saved_answer(conn, r["reply_id"], r["answer_id"], r["answer"])
            turn.status = "answered" if turn.answer else "failed"
            turn.error = None if turn.answer else ANSWER_UNAVAILABLE
        elif r["error"] or not r["recent"]:          # no answer, and none is coming: failed, or the server stopped
            turn.status, turn.error = "failed", r["error"] or ANSWER_INTERRUPTED
        turns.append(turn)
    return turns


def _saved_answer(conn: psycopg.Connection, reply_id: int, answer_id: int, saved: dict | None) -> Answer | None:
    if saved is not None:
        try:
            return Answer.model_validate(saved)
        except ValidationError:                        # saved by an older answer format: rebuild it
            log.warning("chat message %s has an answer that no longer validates", reply_id)
    try:
        with conn.transaction():
            ans = stored_answer(conn, answer_id)
            conn.execute("UPDATE chat_messages SET answer = %s WHERE id = %s", (Jsonb(ans.model_dump(mode="json")), reply_id))
        return ans
    except (psycopg.Error, ValidationError, LookupError) as e:
        log.warning("answer %s of chat message %s could not be rebuilt: %s", answer_id, reply_id, e)
        return None


def stored_answer(conn: psycopg.Connection, answer_id: int) -> Answer:
    """An answer rebuilt from what was stored when it was made, for a conversation saved before whole answers were
    kept (0014): its shown claims and their supporting citations, lesson, refusal and nearest material, and the Hindi
    translation. The micro-check was not linked to its answer and is left out."""
    a = conn.execute(
        """SELECT a.*, coalesce(v.level, 0) AS level, r.output AS translation FROM answers a
           LEFT JOIN verifications v ON v.id = a.verification_id LEFT JOIN model_runs r ON r.id = a.translation_run_id
           WHERE a.id = %s""", (answer_id,)).fetchone()
    if a is None:
        raise LookupError(f"answer {answer_id} not found")
    level = VerificationLevel(a["level"])
    claims = [Claim(text=c["text"], kind=c["disposition"], section=c["section"],
                    citation_ids=list(c["supporting"]) if c["disposition"] == "source" else [],
                    verification_level=level if c["disposition"] == "source" else VerificationLevel(c["fact_level"] or 0))
              for c in conn.execute(
                  """SELECT coalesce(c.shown_text, c.text) AS text, c.disposition, c.section, e.level AS fact_level,
                            coalesce((SELECT array_agg(x.unit_id ORDER BY x.unit_id) FROM claim_citations x
                                      WHERE x.answer_id = c.answer_id AND x.claim_idx = c.idx AND x.supported), '{}')
                                AS supporting
                     FROM answer_claims c LEFT JOIN verifications e ON e.id = c.enrichment_verification_id
                     WHERE c.answer_id = %s AND c.disposition IN ('source', 'outside') ORDER BY c.idx""", (answer_id,))]
    cited = list(dict.fromkeys(u for c in claims for u in c.citation_ids))
    nearest = [] if not a["refused"] or a["category"] == "off_topic" else [r["unit_id"] for r in conn.execute(
        """SELECT unit_id FROM retrieval_results WHERE retrieval_id = %s AND final_rank <= 2 ORDER BY final_rank""",
        (a["retrieval_id"],))]
    cites = grounding.build_citations(conn, [*cited, *nearest])
    ans = Answer(answer_id=answer_id, refused=a["refused"], refusal_reason=a["refusal_reason"],
                 outside_knowledge_enabled=a["outside_knowledge_enabled"], category=a["category"],
                 verification_level=level if not a["refused"] else VerificationLevel.UNVERIFIED, claims=claims,
                 citations=[cites[u] for u in cited if u in cites], nearest=[cites[u] for u in nearest if u in cites],
                 lesson=Lesson.model_validate(a["lesson"]) if a["lesson"] else None)
    if a["translation"] and claims:
        try:
            texts = translate.check([c.text for c in claims], TranslatedClaims.model_validate(a["translation"]))
        except (ValidationError, ValueError):
            ans.translation_failed = True
        else:
            for claim, text in zip(ans.claims, texts, strict=True):
                claim.original_text, claim.text = claim.text, text
            ans.translated_to = "hi"
    return ans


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
