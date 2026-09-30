import io
import multiprocessing
import os
import signal
import time

import pymupdf
import pytest
from conftest import CORPUS
from fastapi.testclient import TestClient
from kill_worker import run as doomed_worker

from app import jobs
from app.ingest.pdf import chunk_blocks, parse_pdf
from app.main import create_app


def long_pdf(pages: int) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 300),
                                      f"Page {i + 1} explains topic number {i + 1} in some detail. Unique token zz{i}.")
    return doc.tobytes()


@pytest.fixture
def client(stack):
    with TestClient(create_app(stack.settings, stack.factory)) as c:
        c.stack = stack
        c.cid = c.post("/courses", json={"name": "c"}).json()["id"]
        yield c


def upload(client, data: bytes, name="book.pdf"):
    r = client.post(f"/courses/{client.cid}/sources", files={"file": (name, io.BytesIO(data), "application/pdf")})
    assert r.status_code == 201, r.text
    return r.json()["source"]["id"], r.json()["job"]["id"]


def drain(worker, limit=20):
    for _ in range(limit):
        if not worker.run_once():
            return


def one(conn, sql, *a):
    return conn.execute(sql, a).fetchone()


def unit_rows(conn, sid):
    return conn.execute("SELECT * FROM content_units WHERE source_id = %s ORDER BY order_idx", (sid,)).fetchall()


def test_ingest_writes_located_embedded_units_with_provenance(client, conn):
    sid, jid = upload(client, CORPUS.read_bytes(), "intro_ml.pdf")
    drain(client.stack.worker)
    blocks, _ = parse_pdf(CORPUS, "pymupdf")
    expected = chunk_blocks(blocks)
    rows = unit_rows(conn, sid)
    text_rows = [r for r in rows if r["origin"] == "source"]
    assert [(r["page"], r["ingest_key"]) for r in text_rows] == [(c.page, c.key) for c in expected]
    assert all(r["bbox"] and len(r["bbox"]) == 4 and r["embedding"] is not None
               and r["extraction_run_id"] and r["embedding_model_id"] and r["retired_at"] is None for r in text_rows)
    figs = [r for r in rows if r["origin"] == "derived"]      # the gold corpus plots one figure on each page but the first
    assert [r["ingest_key"] for r in figs] == [f"p{p}:f0" for p in range(2, 22)] and all(r["model_run_id"] for r in figs)
    assert [r["order_idx"] for r in rows] == list(range(len(rows)))
    assert one(conn, "SELECT count(*) AS n FROM model_runs WHERE role = 'parse'")["n"] == 1
    assert one(conn, "SELECT count(*) AS n FROM model_runs WHERE role = 'embed' AND job_id = %s", jid)["n"] >= 1
    assert one(conn, "SELECT state FROM sources WHERE id = %s", sid)["state"] == "ready"
    j = jobs.get_job(conn, jid)
    assert j["status"] == "succeeded" and j["progress"] == 1
    # the last source being ready moves the course on and queues the taxonomy build, atomically with the ingest finish
    assert one(conn, "SELECT state FROM courses WHERE id = %s", client.cid)["state"] == "building_taxonomy"
    build = one(conn, "SELECT status, taxonomy_version_id FROM jobs WHERE kind = 'build_taxonomy' AND course_id = %s", client.cid)
    assert build["status"] == "queued" and one(
        conn, "SELECT status FROM taxonomy_versions WHERE id = %s", build["taxonomy_version_id"])["status"] == "building"


def test_rerun_upserts_same_units_and_retires_stale_ones(client, conn):
    sid, jid = upload(client, long_pdf(40))
    drain(client.stack.worker)
    before = unit_rows(conn, sid)
    conn.execute("""INSERT INTO content_units (course_id, origin, modality, source_id, text, content_sha256, page, bbox,
                        order_idx, ingest_key, extraction_run_id)
                    SELECT course_id, origin, modality, source_id, 'stale', 'x', page, bbox, 999, 'p1:b77', extraction_run_id
                    FROM content_units WHERE id = %s""", (before[0]["id"],))
    conn.execute("UPDATE jobs SET status = 'queued', attempts = 0, checkpoint = NULL, finished_at = NULL,"
                 " progress = 0 WHERE id = %s", (jid,))
    conn.commit()
    drain(client.stack.worker)
    after = conn.execute("SELECT * FROM content_units WHERE source_id = %s AND retired_at IS NULL ORDER BY order_idx",
                         (sid,)).fetchall()
    assert [r["id"] for r in after] == [r["id"] for r in before]          # same rows, no duplicates
    assert one(conn, "SELECT retired_at IS NOT NULL AS r FROM content_units WHERE ingest_key = 'p1:b77'")["r"]
    assert one(conn, "SELECT count(*) AS n FROM model_runs WHERE role = 'parse'")["n"] == 1   # parse run reused


def test_failure_mid_ingest_resumes_from_checkpoint_without_duplicates(client, conn):
    sid, jid = upload(client, long_pdf(100))
    emb = client.stack.embedder
    state = {"n": 0, "fail": True}

    def flaky():
        state["n"] += 1
        if state["fail"] and state["n"] == 3:
            raise RuntimeError("embedder crashed")
    emb.delay = flaky
    drain(client.stack.worker, 1)
    j = jobs.get_job(conn, jid)
    conn.commit()
    assert j["status"] == "queued" and "embedder crashed" in j["last_error"] and j["checkpoint"]["next_page"] == 65
    assert len(unit_rows(conn, sid)) == 64 and one(conn, "SELECT state FROM sources WHERE id=%s", sid)["state"] == "processing"
    state["fail"] = False
    seen_before = emb.texts_seen
    drain(client.stack.worker, 1)
    assert emb.texts_seen - seen_before == 36                          # only the remaining pages were embedded
    rows = unit_rows(conn, sid)
    assert len(rows) == 100 and len({r["ingest_key"] for r in rows}) == 100
    assert one(conn, "SELECT state FROM sources WHERE id=%s", sid)["state"] == "ready"


def test_sigkill_then_restart_resumes_without_duplicate_units(client, conn):
    """The slice-1 demo: kill the worker process mid-ingest, restart, the job resumes."""
    s = client.stack.settings
    sid, jid = upload(client, long_pdf(200))
    ctx = multiprocessing.get_context("spawn")
    child = ctx.Process(target=doomed_worker, args=(s.model_dump(), 0.6))
    child.start()
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            n = one(conn, "SELECT count(*) AS n FROM content_units WHERE source_id = %s", sid)["n"]
            conn.commit()
            if n > 0:
                break
            time.sleep(0.05)
        os.kill(child.pid, signal.SIGKILL)
    finally:
        child.join(10)
        if child.is_alive():
            child.kill()
    partial = one(conn, "SELECT count(*) AS n FROM content_units WHERE source_id = %s", sid)["n"]
    j = jobs.get_job(conn, jid)
    conn.commit()
    assert 0 < partial < 200 and j["status"] == "running"             # died holding the lease, mid-way

    time.sleep(s.job_lease_seconds + 1)                                  # lease expires; the reaper requeues it
    worker = client.stack.worker
    assert worker.run_once() is True                                     # reaps, reclaims and finishes
    rows = unit_rows(conn, sid)
    assert len(rows) == 200 and len({r["ingest_key"] for r in rows}) == 200
    attempts = conn.execute("SELECT attempt, outcome FROM job_attempts WHERE job_id = %s ORDER BY attempt", (jid,)).fetchall()
    assert [a["outcome"] for a in attempts] == ["lease_expired", "succeeded"]
    assert one(conn, "SELECT state FROM sources WHERE id=%s", sid)["state"] == "ready"
    assert client.stack.embedder.texts_seen < 200                        # resumed: did not redo the committed pages


def test_dead_job_fails_source_and_course_then_retry_recovers(client, conn):
    sid, jid = upload(client, long_pdf(5))
    emb = client.stack.embedder

    def always():
        raise RuntimeError("gpu on fire")
    emb.delay = always
    with client.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 2 WHERE id = %s", (jid,))
    drain(client.stack.worker)
    j = jobs.get_job(conn, jid)
    conn.commit()
    assert j["status"] == "dead" and "gpu on fire" in j["last_error"]
    out = client.get(f"/courses/{client.cid}").json()
    assert out["state"] == "failed" and out["sources"][0]["state"] == "failed" and out["sources"][0]["job"]["status"] == "dead"

    emb.delay = None
    assert client.post(f"/jobs/{jid}/retry").json()["status"] == "queued"
    assert client.post(f"/jobs/{jid}/retry").status_code == 409        # no longer dead
    assert client.post("/jobs/99999/retry").status_code == 404
    mid = client.get(f"/courses/{client.cid}").json()
    assert mid["state"] == "ingesting" and mid["sources"][0]["state"] == "queued"
    drain(client.stack.worker)
    final = client.get(f"/courses/{client.cid}").json()
    assert final["sources"][0]["state"] == "ready" and len(unit_rows(conn, sid)) == 5


def test_lease_lost_mid_ingest_writes_nothing(client, conn):
    sid, jid = upload(client, long_pdf(10))
    emb = client.stack.embedder

    def expire_lease():
        with client.stack.pool.connection() as c:
            c.execute("UPDATE jobs SET lease_expires_at = clock_timestamp() - interval '1 second' WHERE id = %s", (jid,))
    emb.delay = expire_lease
    assert client.stack.worker.run_once() is True
    assert unit_rows(conn, sid) == []
    j = jobs.get_job(conn, jid)
    conn.commit()
    assert j["status"] == "running"                                      # the reaper, not the stale worker, decides next
    emb.delay = None
    time.sleep(0.1)
    assert jobs.reap(client.stack.pool) == [jid]
    drain(client.stack.worker)
    assert len(unit_rows(conn, sid)) == 10


def test_pdf_without_text_fails_with_clear_error(client, conn):
    doc = pymupdf.open()
    doc.new_page()
    sid, jid = upload(client, doc.tobytes())
    with client.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 1 WHERE id = %s", (jid,))
    drain(client.stack.worker)
    src = one(conn, "SELECT state, error FROM sources WHERE id = %s", sid)
    assert src["state"] == "failed" and "no extractable text" in src["error"]
