"""Post-assessment report: weak topics, misconceptions, next concepts. SPEC §10.6.

Everything is read from stored rows of the assessment's own taxonomy version, so a report of an older assessment still
names that version's concepts after the course moved to a newer one.
"""

from datetime import UTC, datetime

import psycopg

from app import learner
from app.assessment import selection
from app.config import Settings
from app.models import AssessmentSummary, Report

WEAK_BELOW = 0.5
NEXT_CONCEPTS = 3


class AssessmentNotFound(Exception):
    pass


def _root(conn: psycopg.Connection, misconception_id: int) -> int:
    """The original misconception a carried copy came from (copies keep `migrated_from_id`)."""
    seen = {misconception_id}
    cur = misconception_id
    while True:
        row = conn.execute("SELECT migrated_from_id FROM misconceptions WHERE id = %s", (cur,)).fetchone()
        if not row or row["migrated_from_id"] is None or row["migrated_from_id"] in seen:
            return cur
        cur = row["migrated_from_id"]
        seen.add(cur)


def _misconceptions(conn: psycopg.Connection, a: dict, attempts: list[dict]) -> list[dict]:
    """Misconceptions hit in this assessment, grouped, with the attempts that show them. `repeated` = the student
    showed the same misconception in an earlier attempt too (those attempts are listed as evidence as well)."""
    hit: dict[int, list[int]] = {}
    for at in attempts:
        if at["misconception_id"]:
            hit.setdefault(_root(conn, at["misconception_id"]), []).append(at["id"])
    if not hit:
        return []
    first = min(at["id"] for at in attempts)
    earlier: dict[int, list[int]] = {}
    for r in conn.execute("SELECT id, misconception_id FROM attempts WHERE student_id = %s AND id < %s"
                          " AND assessment_id <> %s AND misconception_id IS NOT NULL ORDER BY id",
                          (a["student_id"], first, a["id"])):
        root = _root(conn, r["misconception_id"])
        if root in hit:
            earlier.setdefault(root, []).append(r["id"])
    out = []
    for root, ids in hit.items():
        shown = next(at["misconception_id"] for at in attempts if at["id"] == ids[0])
        m = conn.execute("""SELECT m.description, c.name AS concept FROM misconceptions m
                            JOIN concepts c ON c.id = m.concept_id WHERE m.id = %s""", (shown,)).fetchone()
        out.append({"misconception_id": shown, "concept": m["concept"], "description": m["description"],
                    "evidence_attempt_ids": [*earlier.get(root, []), *ids], "repeated": root in earlier})
    return sorted(out, key=lambda m: (-len(m["evidence_attempt_ids"]), m["misconception_id"]))


def reason(ch: selection.Choice, graph: selection.Graph) -> str:
    """One line, built by code: why this concept is recommended."""
    if ch.prerequisite_check:
        return f"prerequisite of {graph.concepts[ch.for_concept_id]['name']}, mastery {ch.mastery:.2f}"
    text = f"mastery {ch.mastery:.2f}"
    if ch.retention < learner.DUE_RETENTION:
        text += f", due for review (retention {ch.retention:.2f})"
    return text


def build_report(conn: psycopg.Connection, settings: Settings, assessment_id: int, now: datetime | None = None) -> Report:
    now = now or datetime.now(UTC)
    a = conn.execute("SELECT * FROM assessments WHERE id = %s", (assessment_id,)).fetchone()
    if a is None:
        raise AssessmentNotFound(assessment_id)
    version = conn.execute("SELECT version FROM taxonomy_versions WHERE id = %s", (a["taxonomy_version_id"],)).fetchone()["version"]
    attempts = conn.execute(
        """SELECT a.id, a.score, a.misconception_id, a.selection, q.id AS qid, v.level FROM attempts a
           JOIN questions q ON q.id = a.question_id JOIN verifications v ON v.id = q.verification_id
           WHERE a.assessment_id = %s ORDER BY a.id""", (assessment_id,)).fetchall()
    params = learner.load_params(conn, settings.learner_params_version)
    graph = selection.load_graph(conn, a["taxonomy_version_id"])
    scoped = set(selection.scope_concepts(conn, graph, a["scope"]))
    asked = {at["selection"]["concept_id"] for at in attempts if at["selection"].get("concept_id")}
    in_scope = sorted(scoped | asked, key=lambda c: (graph.concepts[c]["syllabus_order"], c))
    whole = sorted({c for c, r in graph.concepts.items() if r["kind"] == "concept"} | set(in_scope))
    table = selection.concept_table(conn, a["student_id"], graph, whole, params, now)

    weak = sorted(((c, table[c]) for c in in_scope if table[c][1] < WEAK_BELOW), key=lambda x: (x[1][1], x[0]))
    weak_topics = [{"concept_id": c, "name": graph.concepts[c]["name"], "mastery": m,
                    "confidence": learner.confidence(s, params)} for c, (s, m, _) in weak]
    # What to study next is not limited to what this assessment covered: rank the whole course (SPEC §10.4 priority).
    ranked = selection.rank_concepts(graph, table, whole, substitute=True)[:NEXT_CONCEPTS]
    next_concepts = [{"concept_id": ch.concept_id, "name": graph.concepts[ch.concept_id]["name"],
                      "reason": reason(ch, graph)} for ch in ranked]

    names: dict[int, list[str]] = {}
    for r in conn.execute(
            """SELECT qc.question_id, c.name FROM question_concepts qc JOIN concepts c ON c.id = qc.concept_id
               WHERE qc.question_id = ANY(%s) AND c.taxonomy_version_id = %s ORDER BY qc.weight DESC, c.id""",
            ([at["qid"] for at in attempts], a["taxonomy_version_id"])):
        names.setdefault(r["question_id"], []).append(r["name"])
    answered = [at for at in attempts if at["score"] is not None]
    return Report(
        assessment_id=assessment_id, kind=a["kind"], taxonomy_version=version,
        score=sum(at["score"] for at in answered) / len(answered) if answered else 0.0,
        answered=len(answered), total=len(attempts), weak_topics=weak_topics,
        misconceptions=_misconceptions(conn, a, answered), next_concepts=next_concepts,
        items=[{"attempt_id": at["id"], "concepts": names.get(at["qid"], []), "score": at["score"],
                "verification_level": at["level"], "prerequisite_check": bool(at["selection"].get("prerequisite_check"))}
               for at in attempts])


def history(conn: psycopg.Connection, student_id: int, course_id: int, limit: int = 100) -> list[AssessmentSummary]:
    """The student's quizzes, exams and diagnostics of one course, newest first (chat micro-checks are not listed).
    An unfinished one can be resumed; one whose questions are still being written says so."""
    rows = conn.execute(
        """SELECT a.id, a.kind, a.created_at, a.finished_at, a.selection_params -> 'counts' AS requested,
                  count(t.id) AS total, count(t.score) AS answered, avg(t.score) AS score,
                  bool_or(j.status IN ('queued', 'running')) AS writing
           FROM assessments a LEFT JOIN attempts t ON t.assessment_id = a.id LEFT JOIN jobs j ON j.id = a.generation_job_id
           WHERE a.student_id = %s AND a.course_id = %s AND a.kind <> 'microcheck'
           GROUP BY a.id ORDER BY a.created_at DESC, a.id DESC LIMIT %s""", (student_id, course_id, limit)).fetchall()
    types: dict[int, dict[str, int]] = {}
    for r in conn.execute(
            """SELECT t.assessment_id, q.type, count(*) AS n FROM attempts t JOIN questions q ON q.id = t.question_id
               WHERE t.assessment_id = ANY(%s) GROUP BY t.assessment_id, q.type""", ([r["id"] for r in rows],)):
        types.setdefault(r["assessment_id"], {})[r["type"]] = r["n"]
    return [AssessmentSummary(id=r["id"], kind=r["kind"], created_at=r["created_at"], finished_at=r["finished_at"],
                              requested=r["requested"], types=types.get(r["id"], {}), total=r["total"],
                              answered=r["answered"], score=r["score"], writing=bool(r["writing"])) for r in rows]
