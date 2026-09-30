"""Real-PostgreSQL fixtures. Needs a Postgres with pgvector reachable at TEST_DATABASE_URL
(default: the docker-compose database). Each test gets its own database, cloned from a
template that has all migrations applied, so tests are isolated and can run any order."""

import os
import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app import db
from app.config import Settings

ADMIN_DSN = os.environ.get("TEST_DATABASE_URL", "postgresql://tutor:tutor@localhost:5432/tutor")


def _admin():
    return psycopg.connect(ADMIN_DSN, autocommit=True)


def _create(name: str, template: str | None = None) -> str:
    with _admin() as c:
        q = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
        if template:
            q += sql.SQL(" TEMPLATE {}").format(sql.Identifier(template))
        c.execute(q)
    return make_conninfo(ADMIN_DSN, dbname=name)


def _drop(name: str) -> None:
    with _admin() as c:
        c.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture(scope="session")
def template_db():
    try:
        _admin().close()
    except psycopg.OperationalError as e:
        pytest.exit(f"PostgreSQL not reachable at TEST_DATABASE_URL ({ADMIN_DSN}): {e}", returncode=2)
    name = f"tutor_tmpl_{uuid.uuid4().hex[:8]}"
    dsn = _create(name)
    db.migrate(dsn)
    yield name
    _drop(name)


@pytest.fixture
def empty_dsn():
    name = f"tutor_t_{uuid.uuid4().hex[:8]}"
    dsn = _create(name)
    yield dsn
    _drop(name)


@pytest.fixture
def dsn(template_db):
    name = f"tutor_t_{uuid.uuid4().hex[:8]}"
    yield _create(name, template_db)
    _drop(name)


@pytest.fixture
def pool(dsn):
    p = ConnectionPool(dsn, min_size=1, max_size=20, kwargs={"row_factory": dict_row}, open=True)
    yield p
    p.close()


@pytest.fixture
def conn(dsn):
    """Autocommit-off connection; tests that need commits use `with conn.transaction()` or commit()."""
    with psycopg.connect(dsn, row_factory=dict_row) as c:
        yield c


@pytest.fixture
def make_settings():
    def make(**over) -> Settings:
        def model(kind, name, family):
            return {"kind": kind, "name": name, "family": family, "version": "1"}

        base = {
            "database_url": "postgresql://localhost/unused", "llm_base_url": "http://localhost:1/v1",
            "gen": model("llm", "qwen", "qwen"), "verify": model("llm", "gemma", "gemma"),
            "vlm": model("vlm", "qwen-vl", "qwen"), "judge": model("llm", "llama", "llama"),
            "embed": model("embedder", "bge-m3", "bge"), "rerank": model("reranker", "bge-rr", "bge"),
            "asr": model("asr", "whisper", "whisper"), "parser": model("parser", "docling", "docling"),
        }
        base.update(over)
        return Settings(_env_file=None, **base)
    return make


ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "eval" / "gold" / "corpus" / "intro_ml.pdf"


@pytest.fixture
def stack(dsn, pool, make_settings, tmp_path):
    """Settings + Models wired to the fakes, a worker for ingest_source, and the course PDF."""
    from fakes import FakeChat, FakeEmbedder, FakeReranker

    from app.ingest.jobs import make_ingest_source
    from app.llm import Models
    from app.taxonomy import make_build_taxonomy
    from app.taxonomy_migration import make_activate_taxonomy
    from app.worker import Worker

    class Stack:
        pass

    st = Stack()
    st.settings = make_settings(
        database_url=dsn, data_dir=str(tmp_path / "data"), allow_provisional_thresholds=True,
        parser={"kind": "parser", "name": "pymupdf", "family": "pymupdf", "version": "1"},
        job_lease_seconds=4, job_heartbeat_seconds=1, job_backoff_base_seconds=0)
    st.pool, st.chat, st.embedder, st.reranker = pool, FakeChat(), FakeEmbedder(), FakeReranker()
    st.models = Models(st.settings, pool, chat=st.chat, embedder=st.embedder, reranker=st.reranker)
    st.worker = Worker(pool, st.settings, handlers={"ingest_source": make_ingest_source(st.settings, st.models)},
                       name="test-worker")
    # the whole pipeline: ingest -> build_taxonomy -> activate_taxonomy
    st.pipeline = Worker(pool, st.settings, name="test-pipeline", handlers={
        "ingest_source": make_ingest_source(st.settings, st.models),
        "build_taxonomy": make_build_taxonomy(st.settings, st.models),
        "activate_taxonomy": make_activate_taxonomy(st.settings, st.models)})
    st.factory = lambda s, p: Models(s, p, chat=st.chat, embedder=st.embedder, reranker=st.reranker)
    st.pdf = CORPUS
    return st


@pytest.fixture
def course(conn):
    row = conn.execute("INSERT INTO courses (name) VALUES ('c') RETURNING *").fetchone()
    conn.commit()
    return row


def make_serving(conn, course_id: int) -> int:
    """Give a course an activated taxonomy version so serving states are legal. Returns its id."""
    tv = conn.execute(
        "INSERT INTO taxonomy_versions (course_id, version, status, config, activated_at)"
        " VALUES (%s, 1, 'activated', '{}', now()) RETURNING id", (course_id,)).fetchone()["id"]
    conn.execute("UPDATE courses SET active_taxonomy_version_id = %s WHERE id = %s", (tv, course_id))
    conn.commit()
    return tv


def serve(pool, course_id: int) -> None:
    """Slice 1 tests only need a course that can chat. After ingestion the pipeline has queued a taxonomy
    build that an ingest-only worker never runs: cancel it and activate an empty version by hand."""
    with pool.connection() as c:
        course = c.execute("SELECT state FROM courses WHERE id = %s FOR UPDATE", (course_id,)).fetchone()
        if course["state"] != "building_taxonomy":
            return
        c.execute("UPDATE jobs SET status = 'cancelled', finished_at = now() WHERE course_id = %s"
                  " AND kind = 'build_taxonomy' AND status = 'queued'", (course_id,))
        c.execute("UPDATE taxonomy_versions SET status = 'rejected' WHERE course_id = %s AND status = 'building'",
                  (course_id,))
        tv = c.execute("INSERT INTO taxonomy_versions (course_id, version, status, config, activated_at)"
                       " VALUES (%s, (SELECT coalesce(max(version), 0) + 1 FROM taxonomy_versions WHERE course_id = %s),"
                       " 'activated', '{}', now()) RETURNING id", (course_id, course_id)).fetchone()["id"]
        c.execute("UPDATE courses SET active_taxonomy_version_id = %s WHERE id = %s", (tv, course_id))
        for to in ("filling_bank", "ready"):
            c.execute("INSERT INTO course_events (course_id, from_state, to_state, reason)"
                      " SELECT id, state, %s::course_state, 'test' FROM courses WHERE id = %s", (to, course_id))


@pytest.fixture
def ingest(stack):
    """ingest(pdf_path_or_bytes, course_id=None, name=..) -> (course_id, source_id): upload + run the ingest
    worker, then make the course serve (an empty taxonomy) so chat and retrieval tests can run."""
    import io

    from app import sources

    def do(pdf, course_id=None, name="intro_ml.pdf"):
        data = Path(pdf).read_bytes() if isinstance(pdf, (str, Path)) else pdf
        with stack.pool.connection() as c:
            if course_id is None:
                course_id = c.execute("INSERT INTO courses (name) VALUES ('c') RETURNING id").fetchone()["id"]
        up = sources.save_upload(stack.pool, stack.settings, course_id, name, io.BytesIO(data))
        while stack.worker.run_once():
            pass
        serve(stack.pool, course_id)
        return course_id, up.source["id"]
    return do


FILLER = " This passage is part of the course notes and is written for students who study the subject carefully."


def pad(text: str) -> str:
    """Extend a unit to at least 30 words without adding any course term."""
    while len(text.split()) < 32:
        text += FILLER
    return text


@pytest.fixture
def seed(stack):
    """seed(texts, course_id=None) -> (course_id, source_id, unit_ids): a ready source with one embedded unit per
    text (page i+1), inserted directly. A new course is moved to ingesting and then on to building_taxonomy
    with its build job queued, exactly as the last ingest job would do it."""
    import uuid

    from app.llm import RunRecord, vec_literal
    from app.taxonomy import after_source_ready

    def do(texts: list[str], course_id: int | None = None, modalities: list[str] | None = None):
        with stack.pool.connection() as c:
            if course_id is None:
                course_id = c.execute("INSERT INTO courses (name) VALUES ('c') RETURNING id").fetchone()["id"]
                c.execute("INSERT INTO course_events (course_id, from_state, to_state, reason)"
                          " VALUES (%s, 'created', 'ingesting', 'test')", (course_id,))
            sha = uuid.uuid4().hex
            sid = c.execute(
                "INSERT INTO sources (course_id, kind, filename, path, sha256, bytes, state)"
                " VALUES (%s, 'pdf', 'f.pdf', 'x', %s, 1, 'ready') RETURNING id", (course_id, sha)).fetchone()["id"]
            run = stack.models.record(c, RunRecord("parse", {}, sha, output={}))
            vectors = stack.embedder.embed(texts)
            ids = []
            for i, (t, v) in enumerate(zip(texts, vectors, strict=True)):
                ids.append(c.execute(
                    """INSERT INTO content_units (course_id, origin, modality, source_id, text, content_sha256, page,
                                                  bbox, order_idx, ingest_key, extraction_run_id, embedding,
                                                  embedding_model_id)
                       VALUES (%s, 'source', %s, %s, %s, %s, %s, '{0,0,100,100}', %s, %s, %s, %s::vector, %s)
                       RETURNING id""",
                    (course_id, (modalities or ["text"] * len(texts))[i], sid, t, f"h{i}", i + 1, i, f"p{i + 1}:b0", run,
                     vec_literal(v), stack.models.model_id("embed"))).fetchone()["id"])
            after_source_ready(c, stack.settings, stack.models, course_id, None)
        return course_id, sid, ids
    return do


def run_pipeline(stack) -> None:
    while stack.pipeline.run_once():
        pass
