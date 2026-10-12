"""Topics page: verified summaries per topic and concept, written by the `summarize_topics` job (topics.py)."""

import pytest
from conftest import concept_id, run_pipeline
from fastapi.testclient import TestClient

from app.main import create_app
from app.topics import make_summarize_topics
from app.worker import Worker


@pytest.fixture
def api(bankc):
    bankc.settings.topic_summaries = True
    with TestClient(create_app(bankc.settings, bankc.factory)) as client:
        client.act_as()
        yield client


def summarize_all(stack) -> list[str]:
    """Run the summary job to the end; returns the outcome of every claim of it."""
    w = Worker(stack.pool, stack.settings, name="topics", handlers={"summarize_topics": make_summarize_topics(stack.settings, stack.models)})
    while w.run_once():
        pass
    with stack.pool.connection() as c:
        return [r["outcome"] for r in c.execute(
            "SELECT a.outcome FROM job_attempts a JOIN jobs j ON j.id = a.job_id WHERE j.kind = 'summarize_topics'"
            " ORDER BY a.started_at")]


def test_every_topic_and_concept_gets_a_verified_cited_summary(api, bankc, conn):
    first = api.post(f"/courses/{bankc.cid}/topics/summaries")
    assert first.status_code == 202 and first.json()["status"] == "writing"
    outcomes = summarize_all(bankc)
    page = api.get(f"/courses/{bankc.cid}/topics").json()
    nodes = [*page["topics"], *(c for t in page["topics"] for c in t["concepts"])]
    assert page["status"] == "done" and page["progress"] == 1.0
    assert outcomes == ["yielded"] * (len(nodes) - 1) + ["succeeded"]                     # one node per claim
    assert [t["name"] for t in page["topics"]] == ["Topic 1", "Topic 2"]
    assert sorted(c["name"] for t in page["topics"] for c in t["concepts"]) == sorted(
        ["loss function", "mean squared error", "gradient descent", "learning rate", "overfitting"])
    for n in nodes:
        assert n["summary_status"] == "ready", n["name"]
        s = n["summary"]
        assert s["claims"] and not s["refused"]
        assert all(c["kind"] == "outside" or c["citation_ids"] for c in s["claims"])       # course sentences are cited
        assert {c["unit_id"] for c in s["citations"]} >= {u for c in s["claims"] for u in c["citation_ids"]}
    gd = next(c for t in page["topics"] for c in t["concepts"] if c["name"] == "gradient descent")
    assert gd["places"] and gd["places"][0]["filename"] == "f.pdf" and gd["places"][0]["pages"]
    assert "loss function" in gd["learn_first"] and gd["mastery"] is None                    # never practised
    # reading summaries is not practice
    assert conn.execute("SELECT count(*) AS n FROM learner_events").fetchone()["n"] == 0


def test_the_summary_query_is_scoped_to_the_node(api, bankc, conn):
    api.post(f"/courses/{bankc.cid}/topics/summaries")
    summarize_all(bankc)
    rows = conn.execute("SELECT query, scope FROM retrievals ORDER BY id").fetchall()
    gd = concept_id(conn, bankc.cid, "gradient descent")
    mine = [r for r in rows if r["scope"].get("concept_ids") == [gd]]
    assert len(mine) == 1 and mine[0]["query"].startswith("Give a short overview of gradient descent")
    assert any(r["scope"].get("topic_ids") for r in rows)


def test_a_node_without_a_verified_sentence_is_failed_and_keeps_its_definition(api, bankc, conn):
    bankc.chat.answer_hook = lambda q, p, d: [] if "overview of learning rate" in q else d
    api.post(f"/courses/{bankc.cid}/topics/summaries")
    summarize_all(bankc)
    page = api.get(f"/courses/{bankc.cid}/topics").json()
    lr = next(c for t in page["topics"] for c in t["concepts"] if c["name"] == "learning rate")
    assert lr["summary_status"] == "failed" and lr["summary"] is None and lr["definition"]
    assert page["status"] == "done"                                                        # the run still finished
    assert conn.execute("SELECT error FROM concept_summaries WHERE concept_id = %s", (lr["id"],)).fetchone()["error"]


def test_mastery_shows_once_a_concept_is_practised(api, bankc, conn):
    from conftest import first_question, make_attempt
    sid = conn.execute("SELECT id FROM students ORDER BY id DESC LIMIT 1").fetchone()["id"]
    qid = first_question(conn, bankc.cid, "gradient descent")
    at = make_attempt(conn, sid, bankc.cid, qid)
    conn.commit()
    right = next(i for i, o in enumerate(conn.execute("SELECT options FROM questions WHERE id = %s", (qid,)).fetchone()["options"])
                 if o["correct"])
    assert api.post(f"/attempts/{at}", json={"choice": right}).status_code == 200
    page = api.get(f"/courses/{bankc.cid}/topics").json()
    by_name = {c["name"]: c["mastery"] for t in page["topics"] for c in t["concepts"]}
    assert by_name["gradient descent"] is not None and by_name["gradient descent"] > 0.5
    assert by_name["overfitting"] is None


def test_summary_jobs_are_not_course_work_and_can_be_turned_off(api, bankc):
    api.post(f"/courses/{bankc.cid}/topics/summaries")
    course = api.get(f"/courses/{bankc.cid}").json()
    assert course["progress"] == 1.0 and all(j["kind"] != "summarize_topics" for j in course["jobs"])
    bankc.settings.topic_summaries = False
    r = api.post(f"/courses/{bankc.cid}/topics/summaries")
    assert r.status_code == 409 and "TOPIC_SUMMARIES" in r.text


def test_activation_queues_the_summaries(stack, seed, conn):
    from test_taxonomy import TERMS, TEXTS, TRUTH
    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    stack.settings.topic_summaries = True
    cid, _, _ = seed(TEXTS)
    run_pipeline(stack)
    job = conn.execute("SELECT * FROM jobs WHERE course_id = %s AND kind = 'summarize_topics'", (cid,)).fetchone()
    assert job and job["status"] == "queued" and job["priority"] < 0
    with TestClient(create_app(stack.settings, stack.factory)) as c:
        c.act_as()
        page = c.get(f"/courses/{cid}/topics").json()
    assert page["status"] == "writing" and page["progress"] == 0
    assert all(t["summary_status"] == "pending" for t in page["topics"])
