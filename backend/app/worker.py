"""Job worker process (`python -m app.worker`): claim with FOR UPDATE SKIP LOCKED,
heartbeat the lease, reap expired leases, retry with backoff, mark dead. SPEC §5.0.

Handlers are registered by job kind with `@handler("kind")` and take one
argument, a JobContext. A worker only claims kinds it has handlers for.
"""

import argparse
import logging
import os
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg_pool import ConnectionPool

from app import db, devices, jobs
from app.config import Settings

log = logging.getLogger("worker")

Handler = Callable[["JobContext"], None]
HANDLERS: dict[str, Handler] = {}

REAP_INTERVAL_SECONDS = 30


def handler(kind: str) -> Callable[[Handler], Handler]:
    """Register `fn` as the handler for job `kind` (one handler per kind)."""
    def register(fn: Handler) -> Handler:
        if kind in HANDLERS:
            raise ValueError(f"handler for {kind!r} already registered")
        HANDLERS[kind] = fn
        return fn
    return register


class JobContext:
    """What a handler sees: the claimed job and fenced ways to write.

    Every write goes through the lease_token check (jobs.fenced). Call
    check_lease() between long steps; it raises LeaseLost once a heartbeat
    found the lease gone.
    """

    def __init__(self, pool: ConnectionPool, job: dict):
        self.pool = pool
        self.job = job
        self.lost = threading.Event()
        self.finished = False
        self.yielded = False

    @property
    def id(self) -> int:
        return self.job["id"]

    @property
    def token(self) -> Any:
        return self.job["lease_token"]

    def check_lease(self) -> None:
        if self.lost.is_set():
            raise jobs.LeaseLost(self.id)

    def fence(self) -> None:
        """Ask the database, not the heartbeat flag, whether the lease is still ours: raises LeaseLost if not.
        Call it before side effects that cannot be rolled back (files, model calls)."""
        with self.transaction():
            pass

    @contextmanager
    def transaction(self) -> Iterator[psycopg.Connection]:
        """A fenced transaction: the handler's own writes plus, for example, the next enqueue."""
        self.check_lease()
        with jobs.fenced(self.pool, self.id, self.token) as conn:
            yield conn

    def progress(self, value: float) -> None:
        jobs.save(self.pool, self.id, self.token, progress=value)

    def checkpoint(self, data: Any, progress: float | None = None) -> None:
        jobs.save(self.pool, self.id, self.token, progress=progress, checkpoint=data)

    def finish(self, conn: psycopg.Connection) -> None:
        """Mark the job succeeded in `conn` (from transaction()), atomically with the
        handler's other writes. If a handler never calls this, the worker finishes it."""
        jobs.succeed(conn, self.id, self.token)
        self.finished = True

    def yield_to_queue(self, conn: psycopg.Connection, *, progress: float, checkpoint: dict) -> None:
        jobs.yield_running(conn, self.id, self.token, progress=progress, checkpoint=checkpoint)
        self.finished = True
        self.yielded = True


class Worker:
    def __init__(self, pool: ConnectionPool, settings: Settings, handlers: dict[str, Handler] | None = None,
                 name: str | None = None):
        self.pool = pool
        self.settings = settings
        self.handlers = HANDLERS if handlers is None else handlers
        self.name = name or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self._last_reap = float("-inf")

    def reap_if_due(self) -> list[int]:
        if time.monotonic() - self._last_reap < REAP_INTERVAL_SECONDS:
            return []
        self._last_reap = time.monotonic()
        reaped = jobs.reap(self.pool)
        if reaped:
            log.warning("reaped expired leases: %s", reaped)
        return reaped

    def run_once(self) -> bool:
        """Reap if due, then claim and run at most one job. True if a job ran."""
        self.reap_if_due()
        job = jobs.claim(self.pool, self.name, list(self.handlers), self.settings.job_lease_seconds)
        if job is None:
            return False
        self._execute(job)
        return True

    def run(self, stop: threading.Event) -> None:
        log.info("worker %s started, kinds=%s", self.name, sorted(self.handlers))
        while not stop.is_set():
            try:
                busy = self.run_once()
            except Exception:  # DB outage etc.: keep the process alive and try again
                log.exception("worker loop error")
                busy = False
            if not busy:
                stop.wait(self.settings.job_poll_seconds)
        log.info("worker %s stopped", self.name)

    def _execute(self, job: dict) -> None:
        s = self.settings
        ctx = JobContext(self.pool, job)
        done = threading.Event()
        beat = threading.Thread(target=self._heartbeat, args=(ctx, done), daemon=True, name=f"beat-{job['id']}")
        beat.start()
        try:
            self.handlers[job["kind"]](ctx)
            if not ctx.finished:
                with ctx.transaction() as conn:
                    ctx.finish(conn)
            log.info("job %s (%s) %s", job["id"], job["kind"], "yielded to queue" if ctx.yielded else "succeeded")
        except jobs.LeaseLost:
            log.warning("job %s lost its lease; abandoning without writes", job["id"])
        except Exception as e:
            log.exception("job %s (%s) failed", job["id"], job["kind"])
            try:
                status = jobs.fail(self.pool, job["id"], job["lease_token"], f"{type(e).__name__}: {e}",
                                   base=s.job_backoff_base_seconds, cap=s.job_backoff_max_seconds)
                log.info("job %s -> %s", job["id"], status)
            except jobs.LeaseLost:
                log.warning("job %s lost its lease before failure could be recorded", job["id"])
        finally:
            done.set()
            beat.join()

    def _heartbeat(self, ctx: JobContext, done: threading.Event) -> None:
        s = self.settings
        while not done.wait(s.job_heartbeat_seconds):
            try:
                if not jobs.heartbeat(self.pool, ctx.id, ctx.token, s.job_lease_seconds):
                    ctx.lost.set()
                    log.warning("job %s: heartbeat found lease lost", ctx.id)
                    return
            except Exception:  # transient DB error: try again next beat; the lease may still hold
                log.exception("job %s: heartbeat error", ctx.id)


def select_handlers(handlers: dict[str, Handler], queue: str) -> dict[str, Handler]:
    """Keep latency-sensitive voice transcription off the bulk ingestion/bank worker."""
    if queue == "all":
        return handlers
    if queue == "voice":
        return {kind: fn for kind, fn in handlers.items() if kind == "transcribe_voice"}
    if queue == "bulk":
        return {kind: fn for kind, fn in handlers.items() if kind != "transcribe_voice"}
    raise ValueError(f"unknown worker queue {queue!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the course companion job worker")
    parser.add_argument("--queue", choices=("all", "bulk", "voice"), default="all",
                        help="serve all jobs (default), bulk course jobs, or voice transcription only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()
    for w in settings.warnings():
        log.warning(w)
    for line in devices.describe(settings):
        log.info(line)
    db.migrate(settings.database_url)
    pool = db.open_pool(settings.database_url, max_size=8)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    from app.assessment.bank import make_fill_bank
    from app.assessment.ondemand import make_generate_questions
    from app.ingest.crosslink import make_crosslink
    from app.ingest.jobs import make_ingest_source
    from app.llm import Models
    from app.taxonomy import make_build_taxonomy
    from app.taxonomy_migration import make_activate_taxonomy
    from app.topics import make_summarize_topics
    from app.voice import make_transcribe_voice

    models = Models(settings, pool)  # registry sync: fails startup on a model/prompt mismatch
    if args.queue != "voice" and (why := models.embedding_status()):
        log.error("embedding unavailable, ingestion jobs will fail and retry: %s", why)
    handlers = {**HANDLERS, "ingest_source": make_ingest_source(settings, models),
                "crosslink": make_crosslink(settings, models),
                "build_taxonomy": make_build_taxonomy(settings, models),
                "activate_taxonomy": make_activate_taxonomy(settings, models),
                "fill_bank": make_fill_bank(settings, models),
                "generate_questions": make_generate_questions(settings, models),
                "summarize_topics": make_summarize_topics(settings, models),
                "transcribe_voice": make_transcribe_voice(settings, models)}
    try:
        Worker(pool, settings, handlers=select_handlers(handlers, args.queue)).run(stop)
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
