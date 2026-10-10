import threading
import time

import psycopg
import pytest
from conftest import make_serving

from app import courses, jobs

LEASE = 60
KINDS = ["build_taxonomy", "ingest_source", "crosslink"]


def enq(conn, course, key="k", kind="build_taxonomy", **kw):
    job, _created = jobs.enqueue(conn, kind, course["id"], key, **kw)
    conn.commit()
    return job


def expire(conn, job_id):
    conn.execute("UPDATE jobs SET lease_expires_at = now() - interval '1 second' WHERE id = %s", (job_id,))
    conn.commit()


def state(conn, cid):
    return courses.get_course(conn, cid)["state"]


# --- enqueue -----------------------------------------------------------------

def test_dedupe_key_blocks_second_active_job(conn, course):
    a, created_a = jobs.enqueue(conn, "build_taxonomy", course["id"], "build_taxonomy:course:1")
    b, created_b = jobs.enqueue(conn, "build_taxonomy", course["id"], "build_taxonomy:course:1")
    assert (created_a, created_b) == (True, False) and a["id"] == b["id"]
    conn.commit()


def test_dedupe_key_reusable_after_finish(pool, conn, course):
    a = enq(conn, course, "same")
    j = jobs.claim(pool, "w", KINDS, LEASE)
    with pool.connection() as c:
        jobs.succeed(c, j["id"], j["lease_token"])
    b, created = jobs.enqueue(conn, "build_taxonomy", course["id"], "same")
    assert created and b["id"] != a["id"]
    conn.commit()


def test_transactional_enqueue_rolls_back_with_its_transaction(conn, course):
    jobs.enqueue(conn, "build_taxonomy", course["id"], "rolled-back")
    conn.rollback()
    assert conn.execute("SELECT count(*) AS n FROM jobs").fetchone()["n"] == 0


def test_enqueue_rolls_back_with_failed_state_change(conn, course):
    """Enqueue and course event share one transaction: an illegal transition drops the job too."""
    with pytest.raises(courses.IllegalTransition):
        jobs.enqueue(conn, "build_taxonomy", course["id"], "paired")
        courses.transition(conn, course["id"], "ready", "illegal")
    conn.rollback()
    assert conn.execute("SELECT count(*) AS n FROM jobs").fetchone()["n"] == 0


# --- claim -------------------------------------------------------------------

def test_claim_sets_lease_and_records_attempt(pool, conn, course):
    job = enq(conn, course)
    got = jobs.claim(pool, "w1", KINDS, LEASE)
    assert got["id"] == job["id"] and got["status"] == "running" and got["attempts"] == 1
    assert got["lease_token"] and got["lease_owner"] == "w1" and got["started_at"]
    att = conn.execute("SELECT * FROM job_attempts WHERE job_id = %s", (job["id"],)).fetchall()
    assert len(att) == 1 and att[0]["lease_token"] == got["lease_token"] and att[0]["ended_at"] is None
    assert jobs.claim(pool, "w2", KINDS, LEASE) is None


def test_claim_order_priority_then_run_after(pool, conn, course):
    low = enq(conn, course, "low")
    high = enq(conn, course, "high", priority=5)
    assert jobs.claim(pool, "w", KINDS, LEASE)["id"] == high["id"]
    assert jobs.claim(pool, "w", KINDS, LEASE)["id"] == low["id"]


def test_yielded_bank_work_gives_new_ingest_priority_without_spending_retries(pool, conn, course):
    version = make_serving(conn, course["id"])
    background = enq(conn, course, "bank-cell", kind="fill_bank", taxonomy_version_id=version, priority=-10)
    kinds = [*KINDS, "fill_bank"]
    first = jobs.claim(pool, "w", kinds, LEASE)
    assert first["id"] == background["id"]
    with pool.connection() as c:
        jobs.yield_running(c, first["id"], first["lease_token"], progress=0.25,
                           checkpoint={"next_cell": 1})
    foreground = enq(conn, course, "new-source", kind="crosslink")
    assert jobs.claim(pool, "w", kinds, LEASE)["id"] == foreground["id"]
    resumed = jobs.claim(pool, "w", kinds, LEASE)
    assert resumed["id"] == background["id"] and resumed["attempts"] == 1
    row = jobs.get_job(conn, background["id"])
    assert row["checkpoint"] == {"next_cell": 1} and row["progress"] == pytest.approx(0.25)
    assert conn.execute("SELECT outcome FROM job_attempts WHERE job_id = %s ORDER BY attempt LIMIT 1",
                        (background["id"],)).fetchone()["outcome"] == "yielded"


def test_claim_respects_run_after_and_kinds(pool, conn, course):
    enq(conn, course, "later", run_after="2999-01-01")
    enq(conn, course, "other", kind="crosslink")
    assert jobs.claim(pool, "w", ["build_taxonomy"], LEASE) is None
    assert jobs.claim(pool, "w", ["crosslink"], LEASE)["dedupe_key"] == "other"


def test_claim_is_exclusive_across_concurrent_workers(pool, conn, course):
    ids = {enq(conn, course, f"j{i}")["id"] for i in range(60)}
    claimed, errs = [], []
    lock = threading.Lock()

    def worker(n):
        try:
            while (j := jobs.claim(pool, f"w{n}", KINDS, LEASE)) is not None:
                with lock:
                    claimed.append(j["id"])
        except Exception as e:  # noqa: BLE001  # pragma: no cover - collect any worker-thread failure for the main thread
            errs.append(e)

    ts = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errs
    assert len(claimed) == len(set(claimed)) == 60 and set(claimed) == ids
    assert conn.execute("SELECT count(*) AS n FROM job_attempts").fetchone()["n"] == 60


def test_skip_locked_does_not_wait_on_locked_row(pool, dsn, conn, course):
    first = enq(conn, course, "a")
    second = enq(conn, course, "b")
    with psycopg.connect(dsn) as holder:
        holder.execute("SELECT id FROM jobs WHERE id = %s FOR UPDATE", (first["id"],))
        t0 = time.monotonic()
        got = jobs.claim(pool, "w", KINDS, LEASE)
        assert got["id"] == second["id"]
        assert time.monotonic() - t0 < 2, "claim blocked on a locked row instead of skipping it"
        assert jobs.claim(pool, "w", KINDS, LEASE) is None  # the locked one is skipped, not stolen
        holder.rollback()
    assert jobs.claim(pool, "w", KINDS, LEASE)["id"] == first["id"]


# --- heartbeat, fencing -------------------------------------------------------

def test_heartbeat_extends_lease(pool, conn, course):
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, 5)
    assert jobs.heartbeat(pool, j["id"], j["lease_token"], 500)
    row = jobs.get_job(conn, j["id"])
    conn.commit()
    assert (row["lease_expires_at"] - row["heartbeat_at"]).total_seconds() > 400


def test_heartbeat_with_stale_token_reports_lost(pool, conn, course):
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    expire(conn, j["id"])
    jobs.reap(pool)
    assert jobs.heartbeat(pool, j["id"], j["lease_token"], LEASE) is False


def test_expired_lease_is_reclaimed_by_another_worker(pool, conn, course):
    enq(conn, course)
    j1 = jobs.claim(pool, "w1", KINDS, LEASE)
    assert jobs.reap(pool) == []  # lease still valid
    expire(conn, j1["id"])
    assert jobs.reap(pool) == [j1["id"]]
    j2 = jobs.claim(pool, "w2", KINDS, LEASE)
    assert j2["id"] == j1["id"] and j2["attempts"] == 2 and j2["lease_token"] != j1["lease_token"]
    outcomes = conn.execute("SELECT attempt, outcome FROM job_attempts ORDER BY attempt").fetchall()
    assert [(o["attempt"], o["outcome"]) for o in outcomes] == [(1, "lease_expired"), (2, None)]


def test_stale_worker_cannot_commit_after_reclaim(pool, conn, course):
    enq(conn, course)
    old = jobs.claim(pool, "w1", KINDS, LEASE)
    expire(conn, old["id"])
    jobs.reap(pool)
    new = jobs.claim(pool, "w2", KINDS, LEASE)
    with pytest.raises(jobs.LeaseLost), jobs.fenced(pool, old["id"], old["lease_token"]) as c:
        c.execute("UPDATE jobs SET progress = 0.9, checkpoint = '{\"stale\": true}' WHERE id = %s", (old["id"],))
    with pytest.raises(jobs.LeaseLost):
        jobs.save(pool, old["id"], old["lease_token"], progress=0.5)
    with pytest.raises(jobs.LeaseLost), pool.connection() as c:
        jobs.succeed(c, old["id"], old["lease_token"])
    with pytest.raises(jobs.LeaseLost):
        jobs.fail(pool, old["id"], old["lease_token"], "boom", base=0, cap=0)
    row = jobs.get_job(conn, old["id"])
    conn.commit()
    assert row["status"] == "running" and row["lease_token"] == new["lease_token"]
    assert row["progress"] == 0 and row["checkpoint"] is None
    # the current owner still can
    jobs.save(pool, new["id"], new["lease_token"], progress=0.5, checkpoint={"next_page": 3})
    row = jobs.get_job(conn, new["id"])
    conn.commit()
    assert row["progress"] == 0.5 and row["checkpoint"] == {"next_page": 3}


def test_fenced_write_blocks_reaper_until_commit(pool, conn, course):
    """The fence holds a row lock: a reaper cannot take the job mid-write."""
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    with jobs.fenced(pool, j["id"], j["lease_token"]) as c:
        c.execute("UPDATE jobs SET lease_expires_at = now() - interval '1 second' WHERE id = %s", (j["id"],))
        assert jobs.reap(pool) == []  # SKIP LOCKED: skipped while the worker's transaction is open
    assert jobs.reap(pool) == [j["id"]]


def test_progress_is_clamped(pool, conn, course):
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    jobs.save(pool, j["id"], j["lease_token"], progress=7)
    row = jobs.get_job(conn, j["id"])
    conn.commit()
    assert row["progress"] == 1


def test_succeed_finishes_job_and_attempt(pool, conn, course):
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    with pool.connection() as c:
        jobs.succeed(c, j["id"], j["lease_token"])
    row = jobs.get_job(conn, j["id"])
    att = conn.execute("SELECT outcome FROM job_attempts").fetchone()
    conn.commit()
    assert row["status"] == "succeeded" and row["progress"] == 1 and row["lease_token"] is None and row["finished_at"]
    assert att["outcome"] == "succeeded"


# --- retry and dead ------------------------------------------------------------

def test_backoff_grows_is_capped_and_jittered():
    lo, hi = (lambda: 0.0), (lambda: 1.0)
    assert [jobs.backoff_seconds(n, 10, 900, hi) for n in (1, 2, 3, 4)] == [10, 20, 40, 80]
    assert [jobs.backoff_seconds(n, 10, 900, lo) for n in (1, 2, 3)] == [5, 10, 20]
    assert jobs.backoff_seconds(50, 10, 900, hi) == 900 and jobs.backoff_seconds(50, 10, 900, lo) == 450
    assert jobs.backoff_seconds(10_000, 10, 900, hi) == 900  # no overflow


def test_fail_requeues_with_backoff_then_dies_after_max_attempts(pool, conn, course):
    enq(conn, course, max_attempts=3)
    delays = []
    for attempt in (1, 2, 3):
        # make it claimable regardless of backoff, but read the scheduled delay first
        row = conn.execute("SELECT * FROM jobs").fetchone()
        if attempt > 1:
            delays.append((row["run_after"] - conn.execute("SELECT now() AS n").fetchone()["n"]).total_seconds())
            conn.execute("UPDATE jobs SET run_after = now()")
        conn.commit()
        j = jobs.claim(pool, "w", KINDS, LEASE)
        assert j["attempts"] == attempt
        status = jobs.fail(pool, j["id"], j["lease_token"], f"err{attempt}", base=100, cap=10_000)
        assert status == ("dead" if attempt == 3 else "queued")
    row = conn.execute("SELECT * FROM jobs").fetchone()
    conn.commit()
    assert row["status"] == "dead" and row["last_error"] == "err3" and row["finished_at"] and row["lease_token"] is None
    assert 50 <= delays[0] <= 100 and 100 <= delays[1] <= 200, delays  # base*2^(n-1) with [0.5,1] jitter
    assert jobs.claim(pool, "w", KINDS, LEASE) is None


def test_failed_job_not_claimable_until_run_after(pool, conn, course):
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    assert jobs.fail(pool, j["id"], j["lease_token"], "x", base=1000, cap=1000) == "queued"
    assert jobs.claim(pool, "w", KINDS, LEASE) is None


def test_reaper_buries_job_out_of_attempts(pool, conn, course):
    enq(conn, course, max_attempts=1)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    expire(conn, j["id"])
    assert jobs.reap(pool) == [j["id"]]
    row = jobs.get_job(conn, j["id"])
    conn.commit()
    assert row["status"] == "dead" and "exhausted" in row["last_error"]


def test_dead_first_build_job_fails_the_course(pool, conn, course):
    courses.transition(conn, course["id"], "ingesting", "t")
    enq(conn, course, kind="ingest_source", source_id=_source(conn, course))
    j = jobs.claim(pool, "w", ["ingest_source"], LEASE)
    assert jobs.fail(pool, j["id"], j["lease_token"], "x", base=0, cap=0) == "queued"
    j = jobs.claim(pool, "w", ["ingest_source"], LEASE)
    conn.execute("UPDATE jobs SET max_attempts = 2 WHERE id = %s", (j["id"],))
    conn.commit()
    assert jobs.fail(pool, j["id"], j["lease_token"], "x", base=0, cap=0) == "dead"
    assert state(conn, course["id"]) == "failed"
    ev = conn.execute("SELECT reason, job_id FROM course_events ORDER BY id DESC LIMIT 1").fetchone()
    conn.commit()
    assert ev == {"reason": f"job_dead:{j['id']}", "job_id": j["id"]}


def _source(conn, course):
    sid = conn.execute(
        "INSERT INTO sources (course_id, kind, filename, path, sha256, bytes) VALUES (%s, 'pdf', 'a.pdf', 'p', 'h', 1)"
        " RETURNING id", (course["id"],)).fetchone()["id"]
    conn.commit()
    return sid


def test_dead_job_of_other_stage_leaves_course_alone(pool, conn, course):
    """A late source that dies while the taxonomy builds must not fail the whole course."""
    walk = ["ingesting", "building_taxonomy"]
    for s in walk:
        courses.transition(conn, course["id"], s, "t")
    enq(conn, course, kind="ingest_source", source_id=_source(conn, course), max_attempts=1)
    j = jobs.claim(pool, "w", ["ingest_source"], LEASE)
    assert jobs.fail(pool, j["id"], j["lease_token"], "x", base=0, cap=0) == "dead"
    assert state(conn, course["id"]) == "building_taxonomy"


def test_dead_job_during_update_returns_course_to_ready_and_fails_version(pool, conn, course):
    cid = course["id"]
    courses.transition(conn, cid, "ingesting", "t")
    courses.transition(conn, cid, "building_taxonomy", "t")
    v1 = make_serving(conn, cid)
    for s in ("filling_bank", "ready", "updating"):
        courses.transition(conn, cid, s, "t")
    v2 = conn.execute(
        "INSERT INTO taxonomy_versions (course_id, version, parent_version_id, config) VALUES (%s, 2, %s, '{}') RETURNING id",
        (cid, v1)).fetchone()["id"]
    conn.commit()
    enq(conn, course, max_attempts=1, taxonomy_version_id=v2)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    assert jobs.fail(pool, j["id"], j["lease_token"], "x", base=0, cap=0) == "dead"
    assert state(conn, cid) == "ready"
    c = conn.execute("SELECT active_taxonomy_version_id AS a FROM courses WHERE id = %s", (cid,)).fetchone()
    versions = {r["id"]: r["status"] for r in conn.execute("SELECT id, status FROM taxonomy_versions")}
    reason = conn.execute("SELECT reason FROM course_events ORDER BY id DESC LIMIT 1").fetchone()["reason"]
    conn.commit()
    assert c["a"] == v1 and versions == {v1: "activated", v2: "failed"}
    assert reason == f"update_failed:{j['id']}"


def test_manual_retry_resets_attempts_keeps_checkpoint_and_resumes_course(pool, conn, course):
    cid = course["id"]
    courses.transition(conn, cid, "ingesting", "t")
    courses.transition(conn, cid, "building_taxonomy", "t")
    enq(conn, course, max_attempts=1)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    jobs.save(pool, j["id"], j["lease_token"], checkpoint={"next": 4})
    jobs.fail(pool, j["id"], j["lease_token"], "x", base=0, cap=0)
    assert state(conn, cid) == "failed"
    retried = jobs.retry(conn, j["id"])
    conn.commit()
    assert retried["status"] == "queued" and retried["attempts"] == 0 and retried["checkpoint"] == {"next": 4}
    assert retried["finished_at"] is None
    assert state(conn, cid) == "building_taxonomy"
    got = jobs.claim(pool, "w", KINDS, LEASE)
    assert got["id"] == j["id"] and got["attempts"] == 1 and got["checkpoint"] == {"next": 4}
    log = conn.execute("SELECT attempt, outcome FROM job_attempts ORDER BY attempt").fetchall()
    conn.commit()
    assert [(a["attempt"], a["outcome"]) for a in log] == [(1, "failed"), (2, None)]  # log keeps counting after retry


def test_retry_only_dead_jobs(pool, conn, course):
    j = enq(conn, course)
    with pytest.raises(jobs.JobStateError):
        jobs.retry(conn, j["id"])
    conn.rollback()
    with pytest.raises(jobs.JobNotFound):
        jobs.retry(conn, 424242)
    conn.rollback()


def test_retry_conflicts_with_newer_active_job_of_same_key(pool, conn, course):
    enq(conn, course, "dup", max_attempts=1)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    jobs.fail(pool, j["id"], j["lease_token"], "x", base=0, cap=0)
    enq(conn, course, "dup")  # allowed: the dead one no longer holds the key
    with pytest.raises(jobs.JobConflict):
        jobs.retry(conn, j["id"])
    conn.rollback()
    assert jobs.get_job(conn, j["id"])["status"] == "dead"
    conn.commit()


# --- lease fencing: token + status running + unexpired (database clock) ---------

def _fenced_ops(pool, j):
    """Every fenced write path, as callables. Each takes the job dict to act as."""
    tok = j["lease_token"]

    def save():
        jobs.save(pool, j["id"], tok, progress=0.5, checkpoint={"x": 1})

    def fenced():
        with jobs.fenced(pool, j["id"], tok) as c:
            c.execute("UPDATE jobs SET progress = 0.5 WHERE id = %s", (j["id"],))

    def succeed():
        with pool.connection() as c:
            jobs.succeed(c, j["id"], tok)

    def fail():
        jobs.fail(pool, j["id"], tok, "boom", base=0, cap=0)

    def heartbeat():
        if not jobs.heartbeat(pool, j["id"], tok, LEASE):
            raise jobs.LeaseLost(j["id"])

    return {"save": save, "fenced": fenced, "succeed": succeed, "fail": fail, "heartbeat": heartbeat}


@pytest.mark.parametrize("op", ["save", "fenced", "succeed", "fail", "heartbeat"])
def test_expired_unreclaimed_worker_cannot_write(pool, conn, course, op):
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    expire(conn, j["id"])  # expired, but the reaper has not run
    before = jobs.get_job(conn, j["id"])
    conn.commit()
    with pytest.raises(jobs.LeaseLost):
        _fenced_ops(pool, j)[op]()
    after = jobs.get_job(conn, j["id"])
    open_attempts = conn.execute("SELECT count(*) AS n FROM job_attempts WHERE ended_at IS NULL").fetchone()["n"]
    conn.commit()
    assert after == before and open_attempts == 1  # same row, attempt still open, nothing written


@pytest.mark.parametrize("op", ["save", "fenced", "succeed", "fail", "heartbeat"])
def test_unexpired_worker_can_write(pool, conn, course, op):
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    _fenced_ops(pool, j)[op]()  # must not raise


def test_after_reclaim_only_new_token_can_write(pool, conn, course):
    enq(conn, course)
    old = jobs.claim(pool, "w1", KINDS, LEASE)
    expire(conn, old["id"])
    jobs.reap(pool)
    new = jobs.claim(pool, "w2", KINDS, LEASE)
    for op in ("save", "fenced", "succeed", "fail", "heartbeat"):
        with pytest.raises(jobs.LeaseLost):
            _fenced_ops(pool, old)[op]()
    _fenced_ops(pool, new)["save"]()
    _fenced_ops(pool, new)["succeed"]()
    assert jobs.get_job(conn, new["id"])["status"] == "succeeded"
    conn.commit()


def test_fence_failure_rolls_back_domain_write_finish_and_next_enqueue(pool, conn, course):
    """Handler-style atomic write: domain row + next job + finish. Lease expiring before the
    finish (JobContext.finish) voids all three together."""
    from app.worker import JobContext
    enq(conn, course)
    j = jobs.claim(pool, "w", KINDS, LEASE)
    ctx = JobContext(pool, j)
    with pytest.raises(jobs.LeaseLost), ctx.transaction() as c:  # fence passes: lease still valid
        c.execute("INSERT INTO courses (name) VALUES ('domain-write')")
        jobs.enqueue(c, "crosslink", course["id"], "next-step")
        c.execute("UPDATE jobs SET lease_expires_at = now() - interval '1 second' WHERE id = %s", (j["id"],))
        ctx.finish(c)  # lease now expired: fence fails
    assert not ctx.finished
    names = [r["name"] for r in conn.execute("SELECT name FROM courses")]
    nxt = conn.execute("SELECT count(*) AS n FROM jobs WHERE dedupe_key = 'next-step'").fetchone()["n"]
    row = jobs.get_job(conn, j["id"])
    conn.commit()
    assert names == ["c"] and nxt == 0
    assert row["status"] == "running" and row["lease_token"] == j["lease_token"] and row["progress"] == 0
