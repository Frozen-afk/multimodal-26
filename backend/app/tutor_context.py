"""Read-only teaching context from existing learner evidence; never changes mastery."""

import json
from datetime import UTC, datetime

import psycopg

from app import learner, students
from app.config import Settings

MAX_CONCEPTS = 5
MAX_PREREQUISITES = 3
MAX_MISCONCEPTIONS = 3


def teaching_level(state: learner.State, mastery: float) -> str:
    if state.n == 0:
        return "new_or_self_rated"
    if mastery < 0.5:
        return "needs_support"
    if mastery >= 0.75:
        return "confident"
    return "developing"


def build(conn: psycopg.Connection, settings: Settings, student_id: int, course: dict,
          unit_ids: list[int], now: datetime | None = None) -> str:
    student = students.get_student(conn, student_id)
    context = {"goals": student.goals[:300], "exam_date": str(student.exam_date) if student.exam_date else None,
               "answer_language": student.language, "concepts": [], "weak_prerequisites": [], "misconceptions": []}
    version = course["active_taxonomy_version_id"]
    if version is None or not unit_ids:
        return json.dumps(context, ensure_ascii=False)
    concepts = conn.execute(
        """SELECT c.id, c.name, sum(uc.weight) AS relevance FROM unit_concepts uc
           JOIN concepts c ON c.id = uc.concept_id
           WHERE uc.unit_id = ANY(%s) AND uc.taxonomy_version_id = %s AND uc.status = 'accepted'
                 AND c.kind = 'concept' GROUP BY c.id, c.name ORDER BY relevance DESC, c.id LIMIT %s""",
        (unit_ids, version, MAX_CONCEPTS)).fetchall()
    ids = [c["id"] for c in concepts]
    if not ids:
        return json.dumps(context, ensure_ascii=False)
    prereqs = conn.execute(
        """SELECT DISTINCT c.id, c.name FROM prerequisites p JOIN concepts c ON c.id = p.src
           WHERE p.taxonomy_version_id = %s AND p.dst = ANY(%s) ORDER BY c.id""", (version, ids)).fetchall()
    params = learner.load_params(conn, settings.learner_params_version)
    now = now or datetime.now(UTC)
    states = learner.current_states(conn, student_id, sorted(set(ids + [c["id"] for c in prereqs])), params, now)

    def item(c: dict) -> dict:
        state = states[c["id"]][0]
        m = learner.mastery(state, params, now)
        return {"concept": c["name"][:120], "mastery": round(m, 3),
                "confidence": round(learner.confidence(state, params), 3), "observations": state.n,
                "teaching_level": teaching_level(state, m)}

    context["concepts"] = [item(c) for c in concepts]
    weak = [item(c) for c in prereqs if learner.mastery(states[c["id"]][0], params, now) < 0.5]
    context["weak_prerequisites"] = sorted(weak, key=lambda c: (c["mastery"], c["concept"]))[:MAX_PREREQUISITES]
    misconceptions = conn.execute(
        """SELECT m.description, max(a.id) AS recent FROM attempts a JOIN misconceptions m ON m.id = a.misconception_id
           JOIN assessments s ON s.id = a.assessment_id
           WHERE a.student_id = %s AND s.course_id = %s AND m.concept_id = ANY(%s)
           GROUP BY m.id, m.description ORDER BY recent DESC LIMIT %s""",
        (student_id, course["id"], ids, MAX_MISCONCEPTIONS)).fetchall()
    context["misconceptions"] = [m["description"][:300] for m in misconceptions]
    return json.dumps(context, ensure_ascii=False)
