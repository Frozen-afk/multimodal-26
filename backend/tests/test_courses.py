import threading

import psycopg
import pytest
from conftest import make_serving

from app import courses


def walk(conn, cid, *states):
    for s in states:
        courses.transition(conn, cid, s, "test")
    conn.commit()


def test_new_course_starts_created(course):
    assert course["state"] == "created" and course["active_taxonomy_version_id"] is None


def test_happy_path_and_event_log(conn, course):
    cid = course["id"]
    walk(conn, cid, "ingesting", "building_taxonomy")
    make_serving(conn, cid)
    walk(conn, cid, "filling_bank", "ready", "updating", "ready", "archived")
    assert courses.get_course(conn, cid)["state"] == "archived"
    events = conn.execute("SELECT from_state, to_state FROM course_events WHERE course_id = %s ORDER BY id", (cid,)).fetchall()
    assert [(e["from_state"], e["to_state"]) for e in events][:3] == [
        ("created", "ingesting"), ("ingesting", "building_taxonomy"), ("building_taxonomy", "filling_bank")]
    assert len(events) == 7


def test_illegal_transition(conn, course):
    with pytest.raises(courses.IllegalTransition, match="illegal course transition"):
        courses.transition(conn, course["id"], "ready", "skip ahead")
    conn.rollback()


def test_archived_is_terminal(conn, course):
    walk(conn, course["id"], "archived")
    with pytest.raises(courses.IllegalTransition):
        courses.transition(conn, course["id"], "ingesting", "x")


def test_serving_state_needs_taxonomy(conn, course):
    walk(conn, course["id"], "ingesting", "building_taxonomy")
    with pytest.raises(courses.IllegalTransition, match="courses_check"):
        courses.transition(conn, course["id"], "filling_bank", "no taxonomy yet")
    assert courses.get_course(conn, course["id"])["state"] == "building_taxonomy"


def test_rejected_event_does_not_abort_callers_transaction(conn, course):
    with pytest.raises(courses.IllegalTransition):
        courses.transition(conn, course["id"], "ready", "x")
    courses.transition(conn, course["id"], "ingesting", "still usable")  # same transaction, no rollback needed
    conn.commit()


def test_failed_resumes_at_stage(conn, course):
    walk(conn, course["id"], "ingesting", "failed", "ingesting", "building_taxonomy", "failed", "building_taxonomy")
    assert courses.get_course(conn, course["id"])["state"] == "building_taxonomy"


def test_direct_state_update_rejected(conn, course):
    with pytest.raises(psycopg.errors.RaiseException, match="only by inserting into course_events"):
        conn.execute("UPDATE courses SET state = 'ready' WHERE id = %s", (course["id"],))
    conn.rollback()


def test_new_course_cannot_start_elsewhere(conn):
    with pytest.raises(psycopg.errors.RaiseException, match="start in state created"):
        conn.execute("INSERT INTO courses (name, state) VALUES ('x', 'ready')")
    conn.rollback()


def test_unknown_course(conn):
    with pytest.raises(courses.CourseNotFound):
        courses.transition(conn, 999999, "ingesting", "x")
    conn.rollback()
    with pytest.raises(courses.CourseNotFound):
        courses.transition(conn, 999999, "ingesting", "x", from_state="created")
    conn.rollback()


def test_stale_writer_rejected(dsn, conn, course):
    """Both writers decided on state 'created'; the second must lose, not overwrite."""
    cid = course["id"]
    courses.transition(conn, cid, "ingesting", "first", from_state="created")
    conn.commit()
    with psycopg.connect(dsn, row_factory=psycopg.rows.dict_row) as other, pytest.raises(courses.StaleTransition):
        courses.transition(other, cid, "archived", "second", from_state="created")
    assert courses.get_course(conn, cid)["state"] == "ingesting"


def test_concurrent_transitions_exactly_one_wins(pool, conn, course):
    cid = course["id"]
    barrier = threading.Barrier(2)
    outcomes: list = []

    def go(target):
        with pool.connection() as c:
            barrier.wait()
            try:
                courses.transition(c, cid, target, "race", from_state="created")
                outcomes.append("won")
            except courses.StaleTransition:
                outcomes.append("stale")

    ts = [threading.Thread(target=go, args=(t,)) for t in ("ingesting", "archived")]
    [t.start() for t in ts]
    [t.join(15) for t in ts]
    assert sorted(outcomes) == ["stale", "won"]
    assert conn.execute("SELECT count(*) AS n FROM course_events WHERE course_id = %s", (cid,)).fetchone()["n"] == 1


def test_state_permissions():
    assert "ready" in courses.ASSESSMENT_STATES and "filling_bank" not in courses.ASSESSMENT_STATES
    assert "filling_bank" in courses.CHAT_STATES and "ingesting" not in courses.CHAT_STATES
