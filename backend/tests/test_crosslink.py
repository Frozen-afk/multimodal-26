"""Slice 4: cross-modal links between video keyframes and slide/page units: threshold handling (calibrated or
provisional, never silent), one link per keyframe, idempotent reruns, course isolation, only eligible targets."""

import psycopg
import pytest
from fakes import DIAGRAM, make_pptx, make_video
from psycopg import errors

from app import jobs
from app.grounding import build_citations
from app.ingest.crosslink import link_course, make_crosslink
from app.retrieval import ThresholdMissing
from app.worker import Worker

SLIDE1 = "Gradient descent updates the weights using the learning rate."
SLIDE3 = "Backpropagation applies the chain rule to compute gradients layer by layer."
DIAGRAM_DESC = "Neural network diagram with input hidden and output layers joined by arrows"
CAT = "An unrelated photo of a cat sleeping on a red sofa"

DECK = make_pptx([[SLIDE1], ["Network architecture", DIAGRAM], [SLIDE3]])
LECTURE = {"duration": 300, "cuts": [100, 210], "words": [[2, 3, "Welcome"], [215, 216, "Backpropagation"]]}
FRAME_TEXT = {"0:50": SLIDE1, "2:35": DIAGRAM_DESC, "4:15": CAT}     # what the VLM says about each keyframe


def lecture_vlm(chat):
    def hook(img, ctx, default):
        if "lecture video at" in ctx:
            return FRAME_TEXT[ctx.rsplit(" ", 1)[1]]
        if "figure on slide" in ctx:
            return DIAGRAM_DESC
        return f"Overview picture for {ctx}"
    chat.vlm_hook = hook


def drain(worker, limit=60):
    for _ in range(limit):
        if not worker.run_once():
            return


def add_sources(api, cid=None):
    a = api.up(DECK, "deck.pptx", cid)
    b = api.up(make_video(LECTURE), "lecture.mp4", cid)
    assert a.status_code == b.status_code == 201
    return a.json()["source"]["id"], b.json()["source"]["id"]


TERMS = [{"name": "Gradient descent", "definition": "Gradient descent updates weights.", "forms": ["Gradient descent"]},
         {"name": "Backpropagation", "definition": "Backpropagation computes gradients.", "forms": ["Backpropagation"]}]


@pytest.fixture
def lapi(api):
    lecture_vlm(api.stack.chat)
    api.stack.chat.terms = TERMS
    return api


def uid(conn, sid, key):
    return conn.execute("SELECT id FROM content_units WHERE source_id = %s AND ingest_key = %s", (sid, key)).fetchone()["id"]


def links(conn):
    return conn.execute("SELECT * FROM unit_links ORDER BY unit_a, unit_b").fetchall()


def ingest_all(api, cid=None):
    deck, vid = add_sources(api, cid)
    drain(api.stack.worker)
    return deck, vid


def crosslink_worker(stack, settings=None):
    return Worker(stack.pool, stack.settings, name="xl", handlers={"crosslink": make_crosslink(settings or stack.settings, stack.models)})


# --- the pipeline step -----------------------------------------------------------------------------------------------

def test_crosslink_stage_sits_between_ingest_and_taxonomy(lapi, conn):
    st = lapi.stack
    add_sources(lapi)
    assert st.pipeline.run_once() and st.pipeline.run_once()                      # both ingests
    state = lambda: conn.execute("SELECT state FROM courses WHERE id = %s", (lapi.cid,)).fetchone()["state"]   # noqa: E731
    cl = conn.execute("SELECT status FROM jobs WHERE kind = 'crosslink'").fetchall()
    conn.commit()
    assert [j["status"] for j in cl] == ["queued"] and state() == "ingesting"    # waits for the link pass
    assert conn.execute("SELECT count(*) AS n FROM jobs WHERE kind = 'build_taxonomy'").fetchone()["n"] == 0
    conn.commit()
    assert st.pipeline.run_once()                                                # crosslink
    conn.commit()
    assert state() == "building_taxonomy"
    assert conn.execute("SELECT status FROM jobs WHERE kind = 'build_taxonomy'").fetchone()["status"] == "queued"
    drain(st.pipeline)
    conn.commit()
    assert state() == "ready"


def test_a_course_without_video_or_without_pages_skips_the_crosslink_job(api, conn):
    api.stack.chat.vlm_hook = lambda *a: "x"
    api.up(make_video(LECTURE), "lecture.mp4")
    drain(api.stack.worker)
    assert conn.execute("SELECT count(*) AS n FROM jobs WHERE kind = 'crosslink'").fetchone()["n"] == 0
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (api.cid,)).fetchone()["state"] == "building_taxonomy"


def test_keyframes_link_to_their_slide_units_with_provenance(lapi, conn):
    deck, vid = ingest_all(lapi)
    drain(crosslink_worker(lapi.stack))
    k0, k1, k2 = (uid(conn, vid, f"k{i}") for i in range(3))
    p1, f2 = uid(conn, deck, "p1:b0"), uid(conn, deck, "p2:f0")
    got = {(r["unit_a"], r["unit_b"]) for r in links(conn)}
    assert got == {(k0, p1), (k1, f2)}                                           # top 1 per keyframe; the cat matches nothing
    th = conn.execute("SELECT * FROM thresholds WHERE name = 'crosslink_cosine' AND active").fetchone()
    assert (th["method"], th["value"]) == ("provisional", pytest.approx(0.80))
    embed = lapi.stack.models.model_id("embed")
    for r in links(conn):
        assert r["threshold_id"] == th["id"] and r["embedding_model_id"] == embed and 0.99 <= r["score"] <= 1.0001
    # the course-level chips: both directions, resolvable, and the modalities differ
    with lapi.stack.pool.connection() as c:
        cites = build_citations(c, [k0, p1, k2])
    assert cites[k0].linked == [p1] and cites[p1].linked == [k0] and cites[k2].linked == []
    assert (cites[k0].source_kind, cites[p1].source_kind) == ("video", "pptx")
    api_unit = lapi.get(f"/units/{p1}", params={"course_id": lapi.cid}).json()
    assert api_unit["linked"] == [k0]


def test_rerunning_the_link_job_changes_nothing(lapi, conn):
    ingest_all(lapi)
    w = crosslink_worker(lapi.stack)
    drain(w)
    before = [dict(r) for r in links(conn)]
    conn.commit()
    for _ in range(2):
        with lapi.stack.pool.connection() as c:
            jobs.enqueue(c, "crosslink", lapi.cid, f"crosslink:again:{_}")
        drain(w)
    assert [dict(r) for r in links(conn)] == before and len(before) == 2


def test_calibrated_threshold_wins_and_is_the_one_recorded(lapi, conn):
    ingest_all(lapi)
    embed = lapi.stack.models.model_id("embed")
    sql = ("INSERT INTO thresholds (name, model_id, value, method, objective, calibration_sha, n_samples, distribution)"
           " VALUES ('crosslink_cosine', %s, %s, 'calibrated', 'max_f1', 'abc', 12, '{}') RETURNING id")
    with lapi.stack.pool.connection() as c:
        cal = c.execute(sql, (embed, 0.5)).fetchone()["id"]
    drain(crosslink_worker(lapi.stack))
    assert len(links(conn)) == 2 and {r["threshold_id"] for r in links(conn)} == {cal}
    assert conn.execute("SELECT count(*) AS n FROM thresholds WHERE method = 'provisional'").fetchone()["n"] == 0
    conn.commit()
    # a stricter calibrated value (above any cosine) removes every link on the next pass
    with lapi.stack.pool.connection() as c:
        c.execute("UPDATE thresholds SET active = false WHERE id = %s", (cal,))
        c.execute(sql, (embed, 1.5))
        jobs.enqueue(c, "crosslink", lapi.cid, "crosslink:strict")
    drain(crosslink_worker(lapi.stack))
    assert links(conn) == []


def test_missing_threshold_fails_loudly_and_retry_recovers(lapi, conn, make_settings):
    st = lapi.stack
    strict = make_settings(database_url=st.settings.database_url, data_dir=st.settings.data_dir,
                           allow_provisional_thresholds=False)
    ingest_all(lapi)
    jid = conn.execute("SELECT id FROM jobs WHERE kind = 'crosslink'").fetchone()["id"]
    conn.commit()
    with st.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 1 WHERE id = %s", (jid,))
    with st.pool.connection() as c, pytest.raises(ThresholdMissing):
        link_course(c, strict, st.models, lapi.cid)
    drain(crosslink_worker(st, strict))
    j = jobs.get_job(conn, jid)
    assert j["status"] == "dead" and "no calibrated 'crosslink_cosine' threshold" in j["last_error"]
    assert links(conn) == []
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (lapi.cid,)).fetchone()["state"] == "failed"
    conn.commit()
    embed = st.models.model_id("embed")
    with st.pool.connection() as c:
        c.execute("INSERT INTO thresholds (name, model_id, value, method, objective, calibration_sha, n_samples, distribution)"
                  " VALUES ('crosslink_cosine', %s, 0.9, 'calibrated', 'max_f1', 'abc', 12, '{}')", (embed,))
    assert lapi.post(f"/jobs/{jid}/retry").status_code == 200
    drain(crosslink_worker(st, strict))
    assert len(links(conn)) == 2
    assert {r["threshold_id"] for r in links(conn)} == {conn.execute(
        "SELECT id FROM thresholds WHERE name = 'crosslink_cosine' AND method = 'calibrated'").fetchone()["id"]}
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (lapi.cid,)).fetchone()["state"] == "building_taxonomy"


def test_links_ignore_retired_and_unready_targets(lapi, conn):
    deck, vid = ingest_all(lapi)
    drain(crosslink_worker(lapi.stack))
    k0, p1 = uid(conn, vid, "k0"), uid(conn, deck, "p1:b0")
    conn.commit()

    def linked():
        with lapi.stack.pool.connection() as c:
            return build_citations(c, [k0])[k0].linked

    assert linked() == [p1]
    with lapi.stack.pool.connection() as c:
        c.execute("UPDATE content_units SET retired_at = now() WHERE id = %s", (p1,))
    assert linked() == []                                                        # the stored link stays, the chip goes
    with lapi.stack.pool.connection() as c:
        c.execute("UPDATE content_units SET retired_at = NULL WHERE id = %s", (p1,))
        c.execute("UPDATE sources SET state = 'processing' WHERE id = %s", (deck,))
    assert linked() == []
    with lapi.stack.pool.connection() as c:
        c.execute("UPDATE sources SET state = 'ready' WHERE id = %s", (deck,))
        c.execute("UPDATE content_units SET retired_at = now() WHERE id = %s", (p1,))
        jobs.enqueue(c, "crosslink", lapi.cid, "crosslink:retired")
    drain(crosslink_worker(lapi.stack))
    assert (k0, p1) not in {(r["unit_a"], r["unit_b"]) for r in links(conn)}    # a rerun never links a retired unit


def test_courses_are_isolated(lapi, conn):
    other = lapi.post("/courses", json={"name": "other"}).json()["id"]
    # the slides live in course A, the video in course B: the keyframes have a perfect match, but in another course
    lapi.up(DECK, "deck.pptx")
    lapi.up(make_video(LECTURE), "lecture.mp4", other)
    drain(lapi.stack.worker)
    assert conn.execute("SELECT count(*) AS n FROM jobs WHERE kind = 'crosslink'").fetchone()["n"] == 0
    with lapi.stack.pool.connection() as c:
        assert link_course(c, lapi.stack.settings, lapi.stack.models, other) == 0
        assert link_course(c, lapi.stack.settings, lapi.stack.models, lapi.cid) == 0
    assert links(conn) == []
    # each course gets the missing half (late sources: the courses are already past ingesting): links stay inside it
    lapi.up(make_video(LECTURE), "lecture.mp4")
    lapi.up(DECK, "deck.pptx", other)
    drain(lapi.stack.worker)
    assert conn.execute("SELECT count(*) AS n FROM jobs WHERE kind = 'crosslink' AND status = 'queued'").fetchone()["n"] == 2
    conn.commit()
    drain(crosslink_worker(lapi.stack))
    rows = conn.execute("""SELECT ka.course_id AS ca, pb.course_id AS cb FROM unit_links l
                           JOIN content_units ka ON ka.id = l.unit_a JOIN content_units pb ON pb.id = l.unit_b""").fetchall()
    assert len(rows) == 4 and all(r["ca"] == r["cb"] for r in rows)
    assert sorted(r["ca"] for r in rows) == sorted([lapi.cid] * 2 + [other] * 2)
    states = {r["id"]: r["state"] for r in conn.execute("SELECT id, state FROM courses")}
    assert states[lapi.cid] == states[other] == "building_taxonomy"            # a late link pass never moves a course


def test_database_refuses_bad_links(lapi, conn):
    deck, vid = ingest_all(lapi)
    other = lapi.post("/courses", json={"name": "other"}).json()["id"]
    lapi.up(DECK, "deck.pptx", other)
    drain(lapi.stack.worker)
    other_deck = conn.execute("SELECT id FROM sources WHERE course_id = %s", (other,)).fetchone()["id"]
    k0, p1, foreign = uid(conn, vid, "k0"), uid(conn, deck, "p1:b0"), uid(conn, other_deck, "p1:b0")
    t = lapi.stack.models.model_id("embed")
    th = conn.execute("INSERT INTO thresholds (name, model_id, value, method) VALUES ('crosslink_cosine', %s, 0.8, 'provisional')"
                      " RETURNING id", (t,)).fetchone()["id"]
    ins = "INSERT INTO unit_links (unit_a, unit_b, score, embedding_model_id, threshold_id) VALUES (%s, %s, 1, %s, %s)"
    for a, b in ((k0, foreign), (p1, k0), (k0, k0), (p1, p1)):
        with pytest.raises((errors.CheckViolation, psycopg.errors.IntegrityError)), conn.transaction():
            conn.execute(ins, (a, b, t, th))
    conn.execute("INSERT INTO content_units (course_id, origin, modality, text, content_sha256, model_run_id)"
                 " SELECT course_id, 'generated', 'note', 'n', 'h', model_run_id FROM content_units WHERE id = %s", (k0,))
    note = conn.execute("SELECT max(id) AS i FROM content_units").fetchone()["i"]
    with pytest.raises(errors.CheckViolation), conn.transaction():
        conn.execute(ins, (k0, note, t, th))                                     # generated text is never a link target
    conn.execute(ins, (k0, p1, t, th))                                           # the legal shape works
