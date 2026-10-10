import threading
import time

import pytest

from app import courses, jobs
from app.worker import HANDLERS, Worker, handler, select_handlers

pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")


def test_voice_and_bulk_workers_claim_disjoint_kinds():
    handlers = {"transcribe_voice": lambda ctx: None, "fill_bank": lambda ctx: None,
                "ingest_source": lambda ctx: None}
    assert set(select_handlers(handlers, "voice")) == {"transcribe_voice"}
    assert set(select_handlers(handlers, "bulk")) == {"fill_bank", "ingest_source"}
    assert select_handlers(handlers, "all") == handlers
    with pytest.raises(ValueError, match="unknown worker queue"):
        select_handlers(handlers, "other")


def enq(conn, course, key="k", kind="build_taxonomy", **kw):
    job, _ = jobs.enqueue(conn, kind, course["id"], key, **kw)
    conn.commit()
    return job


def worker(pool, make_settings, handlers, **over):
    over.setdefault("job_backoff_base_seconds", 0)
    return Worker(pool, make_settings(**over), handlers=handlers, name="test-worker")


def row(conn, job_id):
    r = jobs.get_job(conn, job_id)
    conn.commit()
    return r


def test_registry_rejects_duplicates_and_default_is_empty():
    assert HANDLERS == {}  # S1A registers no real handlers
    @handler("crosslink")
    def _h(ctx): ...
    try:
        with pytest.raises(ValueError, match="already registered"):
            handler("crosslink")(lambda ctx: None)
    finally:
        HANDLERS.pop("crosslink")


def test_runs_handler_and_marks_succeeded(pool, conn, course, make_settings):
    seen = []
    j = enq(conn, course)
    w = worker(pool, make_settings, {"build_taxonomy": lambda ctx: seen.append((ctx.id, ctx.job["attempts"]))})
    assert w.run_once() is True
    assert seen == [(j["id"], 1)]
    r = row(conn, j["id"])
    assert r["status"] == "succeeded" and r["progress"] == 1
    assert w.run_once() is False


def test_only_claims_registered_kinds(pool, conn, course, make_settings):
    j = enq(conn, course, kind="crosslink")
    w = worker(pool, make_settings, {"build_taxonomy": lambda ctx: None})
    assert w.run_once() is False and row(conn, j["id"])["status"] == "queued"


def test_handler_exception_retries_then_dies_and_fails_course(pool, conn, course, make_settings):
    courses.transition(conn, course["id"], "ingesting", "t")
    courses.transition(conn, course["id"], "building_taxonomy", "t")
    calls = []

    def boom(ctx):
        calls.append(ctx.job["attempts"])
        raise RuntimeError("kaput")

    j = enq(conn, course, max_attempts=2)
    w = worker(pool, make_settings, {"build_taxonomy": boom})
    w.run_once()
    r = row(conn, j["id"])
    assert r["status"] == "queued" and r["last_error"] == "RuntimeError: kaput"
    w.run_once()
    assert calls == [1, 2]
    assert row(conn, j["id"])["status"] == "dead"
    assert courses.get_course(conn, course["id"])["state"] == "failed"


def test_checkpoint_survives_retry_so_handler_resumes(pool, conn, course, make_settings):
    def flaky(ctx):
        start = (ctx.job["checkpoint"] or {}).get("next", 0)
        for i in range(start, 4):
            ctx.checkpoint({"next": i + 1}, progress=(i + 1) / 4)
            if i == 1 and ctx.job["attempts"] == 1:
                raise RuntimeError("crash mid-way")
            done.append(i)

    done: list[int] = []
    j = enq(conn, course)
    w = worker(pool, make_settings, {"build_taxonomy": flaky})
    w.run_once()
    w.run_once()
    assert done == [0, 2, 3]  # item 1 crashed before completing, and nothing ran twice
    assert row(conn, j["id"])["status"] == "succeeded"


def test_handler_finish_is_atomic_with_next_enqueue(pool, conn, course, make_settings):
    def first(ctx):
        with ctx.transaction() as c:
            jobs.enqueue(c, "crosslink", ctx.job["course_id"], "next-step")
            ctx.finish(c)

    j = enq(conn, course)
    w = worker(pool, make_settings, {"build_taxonomy": first})
    w.run_once()
    assert row(conn, j["id"])["status"] == "succeeded"
    assert conn.execute("SELECT kind, status FROM jobs WHERE dedupe_key = 'next-step'").fetchone() == {
        "kind": "crosslink", "status": "queued"}
    conn.commit()


def test_failure_inside_transaction_discards_next_enqueue(pool, conn, course, make_settings):
    def bad(ctx):
        with ctx.transaction() as c:
            jobs.enqueue(c, "crosslink", ctx.job["course_id"], "never")
            raise RuntimeError("after enqueue, before finish")

    j = enq(conn, course, max_attempts=1)
    worker(pool, make_settings, {"build_taxonomy": bad}).run_once()
    assert row(conn, j["id"])["status"] == "dead"
    assert conn.execute("SELECT count(*) AS n FROM jobs WHERE dedupe_key = 'never'").fetchone()["n"] == 0
    conn.commit()


def test_heartbeat_keeps_long_job_alive(pool, conn, course, make_settings):
    """Lease 2s, handler runs 4.5s; only the heartbeat (every 1s) prevents reclaim."""
    reaped_during = []

    def slow(ctx):
        for _ in range(4):
            time.sleep(1.1)
            reaped_during.extend(jobs.reap(pool))
        ctx.check_lease()

    j = enq(conn, course)
    w = worker(pool, make_settings, {"build_taxonomy": slow}, job_lease_seconds=2, job_heartbeat_seconds=1)
    w.run_once()
    assert reaped_during == [] and row(conn, j["id"])["status"] == "succeeded"


def test_stalled_worker_is_fenced_out_after_reclaim(pool, conn, course, make_settings):
    """Worker A stalls past its lease; B reclaims and finishes. A wakes up and must write nothing."""
    outcome = {}

    def stalled(ctx):
        conn2 = pool.getconn()
        try:  # simulate the stall: lease expires, reaper reclaims, another worker takes over
            conn2.execute("UPDATE jobs SET lease_expires_at = now() - interval '1 second' WHERE id = %s", (ctx.id,))
            conn2.commit()
        finally:
            pool.putconn(conn2)
        assert jobs.reap(pool) == [ctx.id]
        taken = jobs.claim(pool, "worker-B", ["build_taxonomy"], 60)
        outcome["b_token"] = taken["lease_token"]
        try:
            with ctx.transaction() as c:
                c.execute("UPDATE jobs SET checkpoint = '{\"from\": \"A\"}' WHERE id = %s", (ctx.id,))
        except jobs.LeaseLost:
            outcome["a_fenced"] = True
            raise

    j = enq(conn, course)
    worker(pool, make_settings, {"build_taxonomy": stalled}).run_once()
    r = row(conn, j["id"])
    assert outcome["a_fenced"] is True
    assert r["status"] == "running" and r["lease_owner"] == "worker-B" and r["lease_token"] == outcome["b_token"]
    assert r["checkpoint"] is None and r["last_error"] == "lease expired"  # A neither wrote nor recorded a failure


def test_reclaimed_after_worker_process_dies(pool, conn, course, make_settings):
    """A worker claims and vanishes (kill -9). Its expired lease is reaped and the job re-run once."""
    ran = []
    j = enq(conn, course)
    ghost = jobs.claim(pool, "ghost", ["build_taxonomy"], 0.2)
    assert ghost["id"] == j["id"]
    time.sleep(0.4)
    w = worker(pool, make_settings, {"build_taxonomy": lambda ctx: ran.append(ctx.job["attempts"])})
    assert w.run_once() is True  # first loop reaps, then claims
    assert ran == [2] and row(conn, j["id"])["status"] == "succeeded"
    outcomes = [a["outcome"] for a in conn.execute("SELECT outcome FROM job_attempts ORDER BY attempt")]
    conn.commit()
    assert outcomes == ["lease_expired", "succeeded"]


def test_run_loop_processes_jobs_and_stops(pool, conn, course, make_settings):
    ids = [enq(conn, course, f"j{i}")["id"] for i in range(5)]
    seen = []
    w = worker(pool, make_settings, {"build_taxonomy": lambda ctx: seen.append(ctx.id)}, job_poll_seconds=0.05)
    stop = threading.Event()
    t = threading.Thread(target=w.run, args=(stop,))
    t.start()
    deadline = time.monotonic() + 15
    while len(seen) < 5 and time.monotonic() < deadline:
        time.sleep(0.05)
    stop.set()
    t.join(10)
    assert not t.is_alive() and sorted(seen) == sorted(ids)


def test_two_workers_never_run_the_same_job(pool, conn, course, make_settings):
    for i in range(30):
        enq(conn, course, f"j{i}")
    seen, lock = [], threading.Lock()

    def h(ctx):
        with lock:
            seen.append(ctx.id)

    stop = threading.Event()
    ws = [worker(pool, make_settings, {"build_taxonomy": h}, job_poll_seconds=0.05) for _ in range(2)]
    ts = [threading.Thread(target=w.run, args=(stop,)) for w in ws]
    [t.start() for t in ts]
    deadline = time.monotonic() + 30
    while len(seen) < 30 and time.monotonic() < deadline:
        time.sleep(0.05)
    stop.set()
    [t.join(10) for t in ts]
    assert len(seen) == len(set(seen)) == 30
