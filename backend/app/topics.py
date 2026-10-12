"""Topics page: every topic and concept of the active taxonomy with a short summary. SPEC §6.4.

A summary is a brief tutor answer about one node: retrieval scoped to that topic or concept, the `tutor_answer` prompt
in brief mode, claim verification against the cited passages and (with enrichment) the general-knowledge check. So a
summary's course sentences carry page citations and its general-knowledge sentences are fact-checked and labelled;
nothing unverified is shown. The `summarize_topics` job writes them in reading order (a topic, then its concepts), one
node per claim at low priority, and yields between nodes so chat, voice and quizzes go first. A node whose answer is
refused (no supported evidence) gets status `failed`; the page then shows its taxonomy definition.

Summaries never write learner events: reading them is not practice.
"""

import logging
from datetime import UTC, datetime

import psycopg
from psycopg.types.json import Jsonb

from app import courses, grounding, jobs, learner, retrieval
from app.config import Settings
from app.llm import LLMError, Models
from app.models import TopicConcept, TopicNode, TopicPlace, TopicsOut
from app.worker import Handler, JobContext

log = logging.getLogger("topics")

JOB_PRIORITY = -20          # below ingestion, quizzes and the question warm-up: summaries are never urgent
MAX_PLACES = 6              # files listed per concept under "where in your material"


def nodes_in_order(conn: psycopg.Connection, version_id: int) -> list[dict]:
    """Topics in syllabus order, each followed by its concepts; concepts without a topic last."""
    rows = conn.execute("SELECT id, kind, name, definition, parent_id, syllabus_order FROM concepts"
                        " WHERE taxonomy_version_id = %s ORDER BY syllabus_order, id", (version_id,)).fetchall()
    topics = [r for r in rows if r["kind"] == "topic"]
    out: list[dict] = []
    for t in topics:
        out.append(t)
        out += [r for r in rows if r["kind"] == "concept" and r["parent_id"] == t["id"]]
    out += [r for r in rows if r["kind"] == "concept" and r["parent_id"] not in {t["id"] for t in topics}]
    return out


def question_for(node: dict, children: list[str]) -> str:
    if node["kind"] == "topic":
        inside = f" It covers {', '.join(children[:8])}." if children else ""
        return f"Give a short overview of the topic {node['name']}: what it is about and why it matters.{inside}"
    return f"Give a short overview of {node['name']}: what it is, why it matters and how it connects to related ideas."


def enqueue(conn: psycopg.Connection, settings: Settings, course_id: int, version_id: int) -> dict | None:
    if not settings.topic_summaries:
        return None
    job, _ = jobs.enqueue(conn, "summarize_topics", course_id, f"summarize_topics:version:{version_id}",
                          taxonomy_version_id=version_id, priority=JOB_PRIORITY, max_attempts=settings.job_max_attempts)
    return job


def make_summarize_topics(settings: Settings, models: Models) -> Handler:
    def summarize_topics(ctx: JobContext) -> None:
        _run(ctx, settings, models)
    return summarize_topics


def summarize(conn: psycopg.Connection, models: Models, settings: Settings, course_id: int, node: dict,
              children: list[str]):
    """One summary: (Answer, None) or (None, why there is none). Writes the retrieval and answer rows on `conn`."""
    scope = {"topic_ids": [node["id"]]} if node["kind"] == "topic" else {"concept_ids": [node["id"]]}
    found = retrieval.search(conn, models, settings, question_for(node, children), course_id, scope,
                             enrich=settings.tutor_enrichment)
    ans = grounding.answer(conn, models, settings, question_for(node, children), found, response_mode="brief")
    if ans.refused or not ans.claims:
        return None, ans.refusal_reason or "no verified sentence"
    return ans, None


def _run(jc: JobContext, settings: Settings, models: Models) -> None:
    job = jc.job
    version_id = job["taxonomy_version_id"]
    with models.pool.connection() as conn:
        active = courses.get_course(conn, job["course_id"])["active_taxonomy_version_id"]
        order = nodes_in_order(conn, version_id) if active == version_id else []
        done = {r["concept_id"] for r in conn.execute(
            "SELECT s.concept_id FROM concept_summaries s JOIN concepts c ON c.id = s.concept_id"
            " WHERE c.taxonomy_version_id = %s", (version_id,))}
    todo = [n for n in order if n["id"] not in done]
    if not todo:
        with jc.transaction() as conn:
            jc.finish(conn)
        return
    node = todo[0]
    children = [n["name"] for n in order if n.get("parent_id") == node["id"]]
    jc.check_lease()
    # Retrieval and grounding write their own provenance rows; the model calls run outside the fenced transaction.
    with models.pool.connection() as conn:
        try:
            ans, why = summarize(conn, models, settings, job["course_id"], node, children)
        except LLMError:                         # the endpoint is down: retry the job, keep what was written
            conn.rollback()
            raise
        except retrieval.RetrievalError as e:
            ans, why = None, str(e)
        conn.commit()
    with jc.transaction() as conn:
        conn.execute(
            """INSERT INTO concept_summaries (concept_id, status, summary, answer_id, error)
               VALUES (%s, %s, %s, %s, %s) ON CONFLICT (concept_id) DO NOTHING""",
            (node["id"], "ready" if ans else "failed", Jsonb(ans.model_dump(mode="json")) if ans else None,
             ans.answer_id if ans else None, None if ans else (why or "")[:300]))
        left = len(todo) - 1
        if left:
            jc.yield_to_queue(conn, progress=(len(order) - left) / len(order), checkpoint={"done": len(order) - left})
        else:
            jc.finish(conn)


# --- read ------------------------------------------------------------------------------------------------------------------

def topics_out(conn: psycopg.Connection, settings: Settings, course_id: int, student_id: int | None) -> TopicsOut:
    course = courses.get_course(conn, course_id)
    version_id = course["active_taxonomy_version_id"]
    if version_id is None:
        return TopicsOut(version=None, status="missing", progress=0.0, topics=[])
    version = conn.execute("SELECT version FROM taxonomy_versions WHERE id = %s", (version_id,)).fetchone()["version"]
    order = nodes_in_order(conn, version_id)
    summaries = {r["concept_id"]: r for r in conn.execute(
        "SELECT s.* FROM concept_summaries s JOIN concepts c ON c.id = s.concept_id WHERE c.taxonomy_version_id = %s",
        (version_id,))}
    job = conn.execute("SELECT status, progress FROM jobs WHERE dedupe_key = %s ORDER BY id DESC LIMIT 1",
                       (f"summarize_topics:version:{version_id}",)).fetchone()
    names = {n["id"]: n["name"] for n in order}
    needs: dict[int, list[str]] = {}
    leads: dict[int, list[str]] = {}
    for r in conn.execute("SELECT src, dst FROM prerequisites WHERE taxonomy_version_id = %s ORDER BY src, dst", (version_id,)):
        needs.setdefault(r["dst"], []).append(names.get(r["src"], "?"))
        leads.setdefault(r["src"], []).append(names.get(r["dst"], "?"))
    places: dict[int, list[TopicPlace]] = {}
    for r in conn.execute(
            """SELECT uc.concept_id, s.id AS source_id, s.filename, s.kind, array_agg(DISTINCT u.page ORDER BY u.page)
                      FILTER (WHERE u.page IS NOT NULL) AS pages, min(u.t_start) AS t_start, count(*) AS n
               FROM unit_concepts uc JOIN content_units u ON u.id = uc.unit_id JOIN sources s ON s.id = u.source_id
               JOIN concepts c ON c.id = uc.concept_id
               WHERE c.taxonomy_version_id = %s AND uc.status = 'accepted' AND u.retired_at IS NULL
                     AND s.state = 'ready' AND s.retired_at IS NULL
               GROUP BY uc.concept_id, s.id ORDER BY uc.concept_id, count(*) DESC, s.id""", (version_id,)):
        lst = places.setdefault(r["concept_id"], [])
        if len(lst) < MAX_PLACES:
            lst.append(TopicPlace(source_id=r["source_id"], filename=r["filename"], kind=r["kind"],
                                  pages=(r["pages"] or [])[:12], t_start=r["t_start"], passages=r["n"]))
    mastery: dict[int, float] = {}
    if student_id is not None:
        params = learner.load_params(conn, settings.learner_params_version)
        ids = [n["id"] for n in order if n["kind"] == "concept"]
        now = datetime.now(UTC)
        for c, (st, seen) in learner.current_states(conn, student_id, ids, params, now).items():
            if seen:                                 # a concept never practiced has no mastery yet
                mastery[c] = learner.mastery(st, params, now)

    def summary(node_id: int):
        s = summaries.get(node_id)
        if s is None:
            return None, "pending"
        return s["summary"], s["status"]

    topics: list[TopicNode] = []
    loose: list[TopicConcept] = []
    for n in order:
        text, status = summary(n["id"])
        if n["kind"] == "topic":
            topics.append(TopicNode(id=n["id"], name=n["name"], definition=n["definition"] or "", summary=text,
                                    summary_status=status, concepts=[]))
            continue
        concept = TopicConcept(id=n["id"], name=n["name"], definition=n["definition"] or "", summary=text,
                               summary_status=status, learn_first=needs.get(n["id"], []), leads_to=leads.get(n["id"], []),
                               places=places.get(n["id"], []), mastery=mastery.get(n["id"]))
        parent = next((t for t in topics if t.id == n["parent_id"]), None)
        (parent.concepts if parent else loose).append(concept)
    if loose:
        topics.append(TopicNode(id=0, name="Other ideas", definition="", summary=None, summary_status="failed", concepts=loose))
    total = len(order)
    written = sum(1 for n in order if n["id"] in summaries)
    writing = job is not None and job["status"] in ("queued", "running")
    status = "done" if written == total else ("writing" if writing else ("stopped" if job is not None else "missing"))
    return TopicsOut(version=version, status=status, progress=written / total if total else 1.0, topics=topics)

