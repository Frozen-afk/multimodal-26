"""Student dashboard, revision schedule and exam-date plan. SPEC §9 (schedule), §11.1 (`GET /students/{id}/dashboard`).

Read only: mastery and confidence come from the stored learner state or the cold-start prior a missing row would get
(`learner.current_states`, nothing is written), the schedule is `learner.schedule`, and the recent reports are
summarised from finished assessments. Viewing the dashboard never creates a learner event.
"""

from datetime import UTC, datetime

import psycopg

from app import courses, learner, students
from app.assessment import selection
from app.config import Settings
from app.models import Dashboard, DashConcept, DashTopic, ExamPlan, RecentReport, ScheduleItem

RECENT_REPORTS = 5
MIN_MINUTES, MAX_MINUTES = 4, 480       # one concept takes about 4 minutes (SPEC §9)
MINUTES_PER_CONCEPT = 4


class DashboardError(Exception):
    """The course has no active taxonomy yet (409)."""


def exam_plan(exam_date, today, daily_minutes: int, scheduled: int) -> ExamPlan:
    days_left = max(0, (exam_date - today).days)
    cap = max(1, daily_minutes // MINUTES_PER_CONCEPT)
    return ExamPlan(exam_date=exam_date, days_left=days_left, daily_minutes=daily_minutes, per_day_cap=cap,
                    scheduled=scheduled, over_capacity=days_left == 0 or scheduled > days_left * cap)


def dashboard(conn: psycopg.Connection, settings: Settings, student_id: int, course_id: int, daily_minutes: int = 60,
              now: datetime | None = None) -> Dashboard:
    now = now or datetime.now(UTC)
    student = students.get_student(conn, student_id)
    course = courses.get_course(conn, course_id)
    version_id = course["active_taxonomy_version_id"]
    if version_id is None or course["state"] not in courses.CHAT_STATES:
        raise DashboardError(f"course is {course['state']}; the dashboard needs an active taxonomy")
    params = learner.load_params(conn, settings.learner_params_version)
    graph = selection.load_graph(conn, version_id)
    concept_ids = [c for c, r in graph.concepts.items() if r["kind"] == "concept"]
    table = selection.concept_table(conn, student_id, graph, concept_ids, params, now)
    states = {c: table[c][0] for c in concept_ids}

    by_topic: dict[int, list[DashConcept]] = {}
    for c in concept_ids:
        st, m, _ = table[c]
        r = graph.concepts[c]
        by_topic.setdefault(r["parent_id"], []).append(DashConcept(
            concept_id=c, name=r["name"], topic_id=r["parent_id"], mastery=m, confidence=learner.confidence(st, params),
            practiced=st.n > 0, due=learner.due_at(st)))
    topics = []
    for t, items in sorted(by_topic.items(), key=lambda kv: (graph.concepts[kv[0]]["syllabus_order"] if kv[0] else 10**9)):
        topics.append(DashTopic(
            topic_id=t, name=graph.concepts[t]["name"] if t else "Other",
            mastery=sum(i.mastery for i in items) / len(items), confidence=sum(i.confidence for i in items) / len(items),
            concepts=items))

    today = now.date()
    days = learner.schedule(states, params, now, student.exam_date, daily_minutes)
    items = []
    for c, day in days:
        st, m, _ = table[c]
        due = learner.due_at(st)
        items.append(ScheduleItem(
            concept_id=c, name=graph.concepts[c]["name"], day=day, mastery=m,
            status="new" if st.n == 0 else ("overdue" if due and due.date() < today else "review")))

    reports = [RecentReport(assessment_id=r["id"], kind=r["kind"], taxonomy_version=r["version"], finished_at=r["finished_at"],
                            answered=r["answered"], total=r["total"], score=r["score"] or 0.0)
               for r in conn.execute(
                   """SELECT a.id, a.kind, v.version, a.finished_at, count(t.id) AS total,
                             count(t.score) AS answered, avg(t.score) AS score
                      FROM assessments a JOIN taxonomy_versions v ON v.id = a.taxonomy_version_id
                      JOIN attempts t ON t.assessment_id = a.id
                      WHERE a.student_id = %s AND a.course_id = %s AND a.kind <> 'microcheck'
                            AND a.finished_at IS NOT NULL
                      GROUP BY a.id, v.version ORDER BY a.finished_at DESC, a.id DESC LIMIT %s""",
                   (student_id, course_id, RECENT_REPORTS))]
    return Dashboard(
        student=student, course_id=course_id, course_name=course["name"], taxonomy_version=conn.execute(
            "SELECT version FROM taxonomy_versions WHERE id = %s", (version_id,)).fetchone()["version"],
        topics=topics, schedule=items,
        exam_plan=exam_plan(student.exam_date, today, daily_minutes, len(items)) if student.exam_date else None,
        recent_reports=reports)
