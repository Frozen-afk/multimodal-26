"""Postgres-backed durable job queue. SPEC §5.0.

Enqueue inside the caller's transaction; claim with FOR UPDATE SKIP LOCKED and a
lease; heartbeat to extend it; write only through `fenced()` so a worker that
lost its lease can never commit; reap expired leases; retry with jittered
exponential backoff; mark jobs `dead` when attempts run out. All times come from
the database clock. Rows are plain dicts.
"""

import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import errors
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app import courses

# Course state a job's stage runs in (SPEC §3.2, §5.0 pipeline). The bank is not a stage: `fill_bank` (warm-up) and
# `generate_questions` (one quiz's questions) run on a ready course, and their failure changes no course state.
STAGE_STATE = {
    "ingest_source": "ingesting", "crosslink": "ingesting",
    "build_taxonomy": "building_taxonomy", "activate_taxonomy": "building_taxonomy",
}
FIRST_BUILD_STATES = frozenset({"ingesting", "building_taxonomy", "filling_bank"})

_UNSET: Any = object()


class JobError(Exception):
    pass


class JobNotFound(JobError):
    pass


class JobStateError(JobError):
    """The job is not in a state that allows the action (e.g. retry of a non-dead job)."""


class JobConflict(JobError):
    """Another active job already holds the dedupe key."""


class LeaseLost(JobError):
    """The caller's lease_token no longer owns the job: stop, write nothing."""


# --- Enqueue -----------------------------------------------------------------

def enqueue(conn: psycopg.Connection, kind: str, course_id: int, dedupe_key: str, *,
            source_id: int | None = None, taxonomy_version_id: int | None = None,
            payload: dict | None = None, priority: int = 0, max_attempts: int = 5,
            run_after: Any = None) -> tuple[dict, bool]:
    """Insert a queued job in the caller's transaction (rolls back with it).

    If a queued/running job already has `dedupe_key`, returns (that job, False)
    instead of inserting.
    """
    for _ in range(3):  # the active job can finish between the insert and the lookup
        row = conn.execute(
            """INSERT INTO jobs (kind, course_id, source_id, taxonomy_version_id, payload,
                                 dedupe_key, priority, max_attempts, run_after)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, coalesce(%s, now()))
               ON CONFLICT (dedupe_key) WHERE status IN ('queued', 'running') DO NOTHING
               RETURNING *""",
            (kind, course_id, source_id, taxonomy_version_id, Jsonb(payload or {}),
             dedupe_key, priority, max_attempts, run_after)).fetchone()
        if row:
            return row, True
        row = conn.execute(
            "SELECT * FROM jobs WHERE dedupe_key = %s AND status IN ('queued', 'running')",
            (dedupe_key,)).fetchone()
        if row:
            return row, False
    raise JobConflict(dedupe_key)


def get_job(conn: psycopg.Connection, job_id: int) -> dict:
    row = conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()
    if row is None:
        raise JobNotFound(job_id)
    return row


# --- Claim, heartbeat, fencing -----------------------------------------------

def claim(pool: ConnectionPool, worker: str, kinds: list[str], lease_seconds: float) -> dict | None:
    """Claim the best runnable job of `kinds`, or None. Rows locked by others are skipped."""
    with pool.connection() as conn:
        job = conn.execute(
            """WITH next AS (
                   SELECT id FROM jobs
                   WHERE status = 'queued' AND run_after <= now() AND attempts < max_attempts
                         AND kind = ANY(%s)
                   ORDER BY priority DESC, run_after, id
                   FOR UPDATE SKIP LOCKED LIMIT 1)
               UPDATE jobs SET status = 'running', attempts = attempts + 1,
                      lease_token = gen_random_uuid(), lease_owner = %s,
                      lease_expires_at = now() + make_interval(secs => %s::float8),
                      heartbeat_at = now(), started_at = coalesce(started_at, now())
               FROM next WHERE jobs.id = next.id
               RETURNING jobs.*""", (kinds, worker, lease_seconds)).fetchone()
        if job:
            # jobs.attempts restarts at 0 on manual retry; the attempt log keeps counting.
            conn.execute(
                "INSERT INTO job_attempts (job_id, attempt, lease_token, worker, started_at)"
                " SELECT %s, coalesce(max(attempt), 0) + 1, %s, %s, now() FROM job_attempts WHERE job_id = %s",
                (job["id"], job["lease_token"], worker, job["id"]))
        return job


def heartbeat(pool: ConnectionPool, job_id: int, token: Any, lease_seconds: float) -> bool:
    """Extend the lease. False means the lease was lost and the handler must abort."""
    with pool.connection() as conn:
        cur = conn.execute(
            """UPDATE jobs SET lease_expires_at = now() + make_interval(secs => %s::float8),
                      heartbeat_at = now()
               WHERE id = %s AND lease_token = %s AND status = 'running'
                     AND lease_expires_at > clock_timestamp()""",
            (lease_seconds, job_id, token))
        return cur.rowcount == 1


def _fence(conn: psycopg.Connection, job_id: int, token: Any) -> dict:
    # clock_timestamp(), not now(): `conn` may have been in a transaction for a while.
    row = conn.execute(
        "SELECT * FROM jobs WHERE id = %s AND lease_token = %s AND status = 'running'"
        " AND lease_expires_at > clock_timestamp() FOR UPDATE",
        (job_id, token)).fetchone()
    if row is None:
        raise LeaseLost(job_id)
    return row


@contextmanager
def fenced(pool: ConnectionPool, job_id: int, token: Any) -> Iterator[psycopg.Connection]:
    """A transaction that first row-locks the job and checks the lease: matching
    lease_token, status 'running', and lease_expires_at still in the future (database clock).

    Every handler write goes through here. Raises LeaseLost (nothing written)
    when the lease is stale or expired, so a stalled worker cannot commit even
    before the reaper reclaims its job.
    """
    with pool.connection() as conn:
        _fence(conn, job_id, token)
        yield conn


def save(pool: ConnectionPool, job_id: int, token: Any, *, progress: float | None = None,
         checkpoint: Any = _UNSET) -> None:
    """Fenced write of progress (clamped to 0..1) and/or checkpoint."""
    with fenced(pool, job_id, token) as conn:
        if progress is not None:
            conn.execute("UPDATE jobs SET progress = %s WHERE id = %s",
                         (min(1.0, max(0.0, progress)), job_id))
        if checkpoint is not _UNSET:
            conn.execute("UPDATE jobs SET checkpoint = %s WHERE id = %s", (Jsonb(checkpoint), job_id))


# --- Finish, fail, reap, retry -----------------------------------------------

def _end_attempt(conn: psycopg.Connection, job: dict, outcome: str, error: str | None) -> None:
    conn.execute(
        "UPDATE job_attempts SET ended_at = now(), outcome = %s, error = %s"
        " WHERE job_id = %s AND lease_token = %s AND ended_at IS NULL",
        (outcome, error, job["id"], job["lease_token"]))


def succeed(conn: psycopg.Connection, job_id: int, token: Any) -> None:
    """Mark the job succeeded inside `conn`'s transaction (fenced), so a handler can
    enqueue its next step and finish atomically."""
    job = _fence(conn, job_id, token)
    conn.execute(
        """UPDATE jobs SET status = 'succeeded', progress = 1, finished_at = now(),
                  lease_token = NULL, lease_owner = NULL, lease_expires_at = NULL
           WHERE id = %s""", (job_id,))
    _end_attempt(conn, job, "succeeded", None)


def yield_running(conn: psycopg.Connection, job_id: int, token: Any, *, progress: float,
                  checkpoint: dict) -> None:
    """Keep a long job queued after a small unit of work so other jobs can run.

    A yield consumes no retry budget; the attempt log still records each lease.
    Called in the same fenced transaction as the handler's completed work.
    """
    job = _fence(conn, job_id, token)
    conn.execute(
        """UPDATE jobs SET status = 'queued', progress = %s, checkpoint = %s,
                  attempts = attempts - 1, run_after = now(),
                  lease_token = NULL, lease_owner = NULL, lease_expires_at = NULL
           WHERE id = %s""", (min(0.99, max(0.0, progress)), Jsonb(checkpoint), job_id))
    _end_attempt(conn, job, "yielded", None)


def backoff_seconds(attempts: int, base: float, cap: float, rng: Callable[[], float] = random.random) -> float:
    """min(cap, base * 2^(attempts-1)) with jitter in [0.5, 1.0] of that value."""
    raw = min(cap, base * 2 ** min(max(attempts - 1, 0), 30))
    return raw * (0.5 + 0.5 * rng())


def _bury(conn: psycopg.Connection, job: dict, error: str) -> None:
    """job -> dead, and apply the course consequence (SPEC §5.0 Dead jobs)."""
    conn.execute(
        """UPDATE jobs SET status = 'dead', finished_at = now(), last_error = %s,
                  lease_token = NULL, lease_owner = NULL, lease_expires_at = NULL
           WHERE id = %s""", (error, job["id"]))
    course = courses.get_course(conn, job["course_id"], lock=True)
    reason = f"job_dead:{job['id']}"
    if course["state"] in FIRST_BUILD_STATES and STAGE_STATE.get(job["kind"]) == course["state"]:
        courses.transition(conn, course["id"], "failed", reason, from_state=course["state"], job_id=job["id"])
    elif course["state"] == "updating" and job["kind"] in STAGE_STATE:   # not a job outside the pipeline (transcribe_voice)
        # Old version keeps serving; the version being built is abandoned.
        conn.execute(
            """UPDATE taxonomy_versions SET status = 'failed'
               WHERE course_id = %s AND status IN ('building', 'candidate')
                     AND (%s::int IS NULL OR id = %s)""",
            (course["id"], job["taxonomy_version_id"], job["taxonomy_version_id"]))
        courses.transition(conn, course["id"], "ready", f"update_failed:{job['id']}",
                           from_state="updating", job_id=job["id"])


def fail(pool: ConnectionPool, job_id: int, token: Any, error: str, *, base: float, cap: float,
         rng: Callable[[], float] = random.random) -> str:
    """Record a handler failure (fenced). Returns the new status: 'queued' (retry) or 'dead'."""
    with pool.connection() as conn:
        job = _fence(conn, job_id, token)
        _end_attempt(conn, job, "failed", error)
        if job["attempts"] >= job["max_attempts"]:
            _bury(conn, job, error)
            return "dead"
        delay = backoff_seconds(job["attempts"], base, cap, rng)
        conn.execute(
            """UPDATE jobs SET status = 'queued', last_error = %s,
                      run_after = now() + make_interval(secs => %s::float8),
                      lease_token = NULL, lease_owner = NULL, lease_expires_at = NULL
               WHERE id = %s""", (error, delay, job_id))
        return "queued"


def reap(pool: ConnectionPool, limit: int = 100) -> list[int]:
    """Requeue running jobs whose lease expired; bury those out of attempts. Returns their ids."""
    with pool.connection() as conn:
        expired = conn.execute(
            """SELECT * FROM jobs WHERE status = 'running' AND lease_expires_at < now()
               ORDER BY id LIMIT %s FOR UPDATE SKIP LOCKED""", (limit,)).fetchall()
        for job in expired:
            _end_attempt(conn, job, "lease_expired", "lease expired")
            if job["attempts"] >= job["max_attempts"]:
                _bury(conn, job, "lease expired; attempts exhausted")
            else:
                conn.execute(
                    """UPDATE jobs SET status = 'queued', run_after = now(), last_error = 'lease expired',
                              lease_token = NULL, lease_owner = NULL, lease_expires_at = NULL
                       WHERE id = %s""", (job["id"],))
        return [j["id"] for j in expired]


def retry(conn: psycopg.Connection, job_id: int) -> dict:
    """Manual retry of a dead job: fresh attempt budget, checkpoint kept so it resumes.

    A course that failed because of this stage returns to the stage state
    (SPEC §3.2 `failed -> ingesting | building_taxonomy`).
    """
    job = conn.execute("SELECT * FROM jobs WHERE id = %s FOR UPDATE", (job_id,)).fetchone()
    if job is None:
        raise JobNotFound(job_id)
    if job["status"] != "dead":
        raise JobStateError(f"job {job_id} is {job['status']}, only dead jobs can be retried")
    if job["taxonomy_version_id"]:
        v = conn.execute("SELECT version, status FROM taxonomy_versions WHERE id = %s",
                         (job["taxonomy_version_id"],)).fetchone()
        if v["status"] in ("failed", "rejected"):
            raise JobStateError(f"taxonomy version {v['version']} is {v['status']}; "
                                "start a new build with POST /courses/{id}/rebuild-taxonomy")
    try:
        with conn.transaction():
            job = conn.execute(
                """UPDATE jobs SET status = 'queued', attempts = 0, run_after = now(), finished_at = NULL
                   WHERE id = %s RETURNING *""", (job_id,)).fetchone()
    except errors.UniqueViolation as e:
        raise JobConflict(f"another active job holds dedupe key {job['dedupe_key']!r}") from e
    course = courses.get_course(conn, job["course_id"], lock=True)
    stage = STAGE_STATE.get(job["kind"])
    if course["state"] == "failed" and stage:
        courses.transition(conn, course["id"], stage, f"job_retry:{job_id}", from_state="failed", job_id=job_id)
    return job
