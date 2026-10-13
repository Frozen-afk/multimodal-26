"""Real-PostgreSQL fixtures. Needs a Postgres with pgvector reachable at TEST_DATABASE_URL
(default: the docker-compose database). Each test gets a database in the state of a template that has all
migrations applied, so tests are isolated and can run in any order (and in parallel: pytest-xdist workers each
have their own template and databases).

Making and dropping a database per test was most of the suite's time: DROP DATABASE forces a checkpoint, and under
parallel load each one flushes every worker's dirty pages. So a worker reuses one database: after each test its
tables are emptied, the template's seed rows and sequence positions are put back, and its schema is compared with
the template's. A test that changed the schema gets its database replaced by a fresh clone (dropped at the end)."""

import copy
import inspect
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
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


# Databases to drop when the session ends. Concurrent drops share one checkpoint, so they go a few at a time in
# parallel (few enough to stay well under max_connections with several xdist workers ending together).
_pending: list[str] = []


def _drop_pending() -> None:
    names = _pending[:]
    _pending.clear()
    if names:
        with ThreadPoolExecutor(min(6, len(names))) as ex:
            list(ex.map(_drop, names))


@pytest.fixture(scope="session", autouse=True)
def _drop_test_databases():
    yield
    _drop_pending()


# What a test database is reset to: the template's schema fingerprint, seed rows and sequence positions.
_FINGERPRINT = """
SELECT md5(string_agg(x, E'\\n' ORDER BY x)) FROM (
    SELECT format('col %s.%s %s %s %s', c.relname, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,
                  pg_get_expr(d.adbin, d.adrelid)) AS x
    FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
         LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
    WHERE c.relnamespace = 'public'::regnamespace AND a.attnum > 0 AND NOT a.attisdropped
    UNION ALL SELECT format('con %s %s', conrelid::regclass, pg_get_constraintdef(oid)) FROM pg_constraint
    WHERE connamespace = 'public'::regnamespace
    UNION ALL SELECT format('idx %s', pg_get_indexdef(indexrelid)) FROM pg_index i JOIN pg_class c ON c.oid = i.indrelid
    WHERE c.relnamespace = 'public'::regnamespace
    UNION ALL SELECT format('trg %s %s', tgname, tgenabled) FROM pg_trigger WHERE NOT tgisinternal
    UNION ALL SELECT format('fn %s %s', oid::regprocedure, md5(prosrc)) FROM pg_proc
    WHERE pronamespace = 'public'::regnamespace
    UNION ALL SELECT format('rel %s %s', relname, relkind) FROM pg_class WHERE relnamespace = 'public'::regnamespace
) s"""


def _children_first(tables: list[str], edges: list[tuple[str, str]]) -> list[str]:
    """Tables ordered so that a table comes before every table it references (as far as cycles allow)."""
    refs = {t: {p for ch, p in edges if ch == t} for t in tables}
    order: list[str] = []
    seen: set[str] = set()

    def visit(t: str, path: set[str]) -> None:   # post-order over "is referenced by": referencing tables first
        if t in seen or t in path:
            return
        path.add(t)
        for ch, p in edges:
            if p == t:
                visit(ch, path)
        path.discard(t)
        seen.add(t)
        order.append(t)

    for t in sorted(tables, key=lambda t: len(refs[t])):
        visit(t, set())
    return order


class _Baseline:
    def __init__(self, dsn: str):
        with psycopg.connect(dsn, autocommit=True) as c:
            self.tables = [r[0] for r in c.execute(
                "SELECT quote_ident(tablename) FROM pg_tables WHERE schemaname = 'public' ORDER BY 1")]
            self.seed = {}
            for t in self.tables:
                rows = c.execute(f"SELECT coalesce(json_agg(t), '[]') FROM {t} t").fetchone()[0]
                if rows:
                    self.seed[t] = json.dumps(rows)
            self.sequences = c.execute(
                "SELECT format('%I.%I', schemaname, sequencename), coalesce(last_value, start_value), last_value IS NOT NULL"
                " FROM pg_sequences WHERE schemaname = 'public'").fetchall()
            self.fingerprint = c.execute(_FINGERPRINT).fetchone()[0]
            edges = c.execute(   # (child, parent) of every foreign key between two different tables
                "SELECT DISTINCT quote_ident(ch.relname), quote_ident(pa.relname) FROM pg_constraint k"
                " JOIN pg_class ch ON ch.oid = k.conrelid JOIN pg_class pa ON pa.oid = k.confrelid"
                " WHERE k.contype = 'f' AND k.connamespace = 'public'::regnamespace AND k.conrelid <> k.confrelid").fetchall()
        self.nonempty = " UNION ALL ".join(f"(SELECT '{t}' AS t FROM {t} LIMIT 1)" for t in self.tables)
        self.delete_order = _children_first(self.tables, edges)

    def reset(self, name: str, dsn: str) -> bool:
        """Put the database back in the template's state; False when its schema no longer matches."""
        with _admin() as a:   # whatever a test left connected (a killed child, an unclosed pool) holds locks
            a.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                      (name,))
        with psycopg.connect(dsn, autocommit=True) as c:
            if c.execute(_FINGERPRINT).fetchone()[0] != self.fingerprint:
                return False
            # Only the tables the test wrote to, and DELETE rather than TRUNCATE: TRUNCATE rebuilds every index of a
            # table and syncs each one to disk, which made a reset take up to seconds. Children go before parents; a
            # delete a foreign key still blocks (a cycle) is tried again after the others.
            used = {r[0] for r in c.execute(self.nonempty)}
            with c.transaction():
                left = [t for t in self.delete_order if t in used]
                for _ in range(3):
                    blocked = []
                    for t in left:
                        try:
                            with c.transaction():
                                c.execute(f"DELETE FROM {t}")
                        except psycopg.errors.ForeignKeyViolation:
                            blocked.append(t)
                    left = blocked
                    if not left:
                        break
                if left:
                    c.execute(f"TRUNCATE {', '.join(left)} CASCADE")
                for t, rows in self.seed.items():
                    c.execute(f"INSERT INTO {t} SELECT * FROM json_populate_recordset(NULL::{t}, %s)", (rows,))
                for seq, value, called in self.sequences:
                    c.execute("SELECT setval(%s, %s, %s)", (seq, value, called))
        return True


_baseline: _Baseline | None = None


@pytest.fixture(scope="session")
def template_db():
    global _baseline
    try:
        _admin().close()
    except psycopg.OperationalError as e:
        pytest.exit(f"PostgreSQL not reachable at TEST_DATABASE_URL ({ADMIN_DSN}): {e}", returncode=2)
    name = f"tutor_tmpl_{uuid.uuid4().hex[:8]}"
    dsn = _create(name)
    db.migrate(dsn)
    _baseline = _Baseline(dsn)
    yield name
    _drop(name)


@pytest.fixture
def empty_dsn():
    name = f"tutor_t_{uuid.uuid4().hex[:8]}"
    dsn = _create(name)
    yield dsn
    _pending.append(name)


_reusable: tuple[str, str] | None = None   # (name, dsn) of this worker's database, reset after every test


@pytest.fixture
def dsn(template_db):
    global _reusable
    if _reusable is None:
        name = f"tutor_t_{uuid.uuid4().hex[:8]}"
        _reusable = (name, _create(name, template_db))
        _pending.append(name)
    name, url = _reusable
    yield url
    try:
        ok = _baseline.reset(name, url)
    except Exception:
        _reusable = None   # a database that could not be reset is not reused either
        raise
    if not ok:
        _reusable = None   # the test changed the schema: the next test gets a fresh clone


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
            "asr": model("asr", "large-v3", "whisper"), "parser": model("parser", "docling", "docling"),
            # tests opt in to the starter fill and the expansion; `bankc` fills the whole bank itself
            "bank_starter_per_concept": 0, "bank_background_expansion": False,
            "topic_summaries": False,     # tests opt in (test_topics.py)
        }
        base.update(over)
        return Settings(_env_file=None, **base)
    return make


ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "eval" / "gold" / "corpus" / "intro_ml.pdf"


@pytest.fixture
def stack(dsn, pool, make_settings, tmp_path):
    """Settings + Models wired to the fakes, a worker for ingest_source, and the course PDF."""
    from fakes import FakeChat, FakeEmbedder, FakeMath, FakeReranker, fake_media

    from app.assessment.bank import make_fill_bank
    from app.assessment.ondemand import make_generate_questions
    from app.ingest.crosslink import make_crosslink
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
    st.media, st.math = fake_media(), FakeMath()
    st.models = Models(st.settings, pool, chat=st.chat, embedder=st.embedder, reranker=st.reranker, media=st.media,
                       math=st.math)
    st.worker = Worker(pool, st.settings, handlers={"ingest_source": make_ingest_source(st.settings, st.models)},
                       name="test-worker")
    # the whole pipeline: ingest -> build_taxonomy -> activate_taxonomy -> fill_bank (starter, expansion, refill), and quiz generation
    st.pipeline = Worker(pool, st.settings, name="test-pipeline", handlers={
        "generate_questions": make_generate_questions(st.settings, st.models),
        "ingest_source": make_ingest_source(st.settings, st.models),
        "crosslink": make_crosslink(st.settings, st.models),
        "build_taxonomy": make_build_taxonomy(st.settings, st.models),
        "activate_taxonomy": make_activate_taxonomy(st.settings, st.models),
        "fill_bank": make_fill_bank(st.settings, st.models)})
    st.factory = lambda s, p: Models(s, p, chat=st.chat, embedder=st.embedder, reranker=st.reranker, media=st.media,
                                     math=st.math)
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
        for to in ("ready",):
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
        up = sources.save_upload(stack.pool, stack.settings, course_id, name, io.BytesIO(data), stack.media)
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


FULL_BANK_TYPES = ("mcq", "short", "numeric")


def fill_full_bank(stack, course_id: int, per_cell: int = 2, types: tuple[str, ...] = FULL_BANK_TYPES) -> None:
    """The bank as the old per-cell fill made it: for every concept of the active version (syllabus order), every type
    it can carry and every difficulty, generate until `per_cell` servable questions exist; a cell whose tries all fail
    is skipped. Production writes questions on demand (ondemand.py); fixtures that test grading, selection, reports or
    flashcards need a full bank to choose from."""
    from app.assessment import bank

    with stack.pool.connection() as c:
        v = c.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (course_id,)).fetchone()["v"]
        concepts = [r["id"] for r in c.execute("SELECT id FROM concepts WHERE taxonomy_version_id = %s AND kind = 'concept'"
                                               " ORDER BY syllabus_order, id", (v,))]
        cells = [(cid, t, d) for cid in concepts for t in bank.concept_types(c, cid, types) for d in bank.DIFFICULTIES]
    for cid, qtype, difficulty in cells:
        while True:
            with stack.pool.connection() as c:
                if bank.servable_count(c, stack.settings, cid, qtype, difficulty) >= per_cell:
                    break
                ctx = bank.load_context(c, cid, qtype)
            if ctx is None:
                break

            def store(cand):
                with stack.pool.connection() as c, c.transaction():
                    return bank.store_candidate(c, stack.settings, cand)
            if bank._try_loop(stack.models, stack.settings, ctx, difficulty, None, store) is None:
                break


@pytest.fixture
def bankc(stack, seed):
    """A course with an activated taxonomy (the slice-2 TEXTS corpus) and a filled question bank, all through the
    worker with the deterministic fakes. Attributes: cid, sid, units, plus the usual stack.

    Building it is ~2.5 s and 166 tests use it, so a worker keeps what a build adds (rows, sequence positions and the
    fakes' recorded state) and puts it back when a later test reaches this fixture in the same state (same row counts,
    sequences and fake state, e.g. after the same earlier fixtures): the fakes are deterministic, so that is the build
    the test would have made. Anything else builds, as does a build that changed rows that were already there."""
    from test_taxonomy import TERMS, TEXTS, TRUTH

    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    before = _State.take(stack)
    if before is not None and before.key in _builds:
        _builds[before.key].apply(stack)
    else:
        cid, sid, units = seed(TEXTS)
        run_pipeline(stack)
        fill_full_bank(stack, cid)
        stack.cid, stack.sid, stack.units = cid, sid, units
        if before is not None:
            built = _Build.between(before, _State.take(stack), stack)
            if built is not None:
                _builds[before.key] = built
    return stack


def _plain(x, depth=0):
    """A fake's state as plain data, for comparing states (functions by name, objects by their attributes)."""
    if isinstance(x, (str, int, float, bool, type(None))):
        return x
    if isinstance(x, bytes):
        return f"bytes:{len(x)}:{hash(x)}"
    if isinstance(x, dict):
        return {str(k): _plain(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_plain(v, depth + 1) for v in x]
    if inspect.isroutine(x) or inspect.isclass(x):
        return f"fn:{getattr(x, '__qualname__', type(x).__name__)}"
    if hasattr(x, "__dict__") and depth < 4:
        return {"type": type(x).__name__, **{k: _plain(v, depth + 1) for k, v in vars(x).items()}}
    return f"obj:{type(x).__name__}"


class _State:
    """Every row and sequence of a test database and the fakes' state, at one moment."""
    FAKES = ("chat", "embedder", "reranker", "math", "media")

    @classmethod
    def take(cls, stack) -> "_State | None":
        st = cls()
        with stack.pool.connection() as c:
            if not c.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone()["rolsuper"]:
                return None   # putting rows back needs session_replication_role (superuser): always build instead
            st.rows = {t: {json.dumps(r, sort_keys=True) for r in c.execute(f"SELECT json_agg(t) AS j FROM {t} t")
                           .fetchone()["j"] or []} for t in _baseline.tables}
            st.sequences = [(r["s"], r["v"], r["called"]) for r in c.execute(
                "SELECT format('%I.%I', schemaname, sequencename) AS s, coalesce(last_value, start_value) AS v,"
                " last_value IS NOT NULL AS called FROM pg_sequences WHERE schemaname = 'public' ORDER BY 1")]
        st.fakes = {name: copy.deepcopy(vars(getattr(stack, name))) for name in cls.FAKES}
        st.key = json.dumps([{t: len(r) for t, r in st.rows.items()}, st.sequences,
                             _plain(st.fakes)], sort_keys=True, default=str)
        return st


class _Build:
    """What one bankc build added: new rows, the sequences after it, and the fakes' state after it."""

    @classmethod
    def between(cls, before: _State, after: _State, stack) -> "_Build | None":
        if any(not before.rows[t] <= after.rows[t] for t in before.rows):
            return None   # the build changed rows that were there before it: not a pure addition
        b = cls()
        b.rows = {}
        with stack.pool.connection() as c:
            for t in after.rows:
                new = after.rows[t] - before.rows[t]
                if new:
                    cols = ", ".join(r["c"] for r in c.execute(
                        "SELECT quote_ident(attname) AS c FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0"
                        " AND NOT attisdropped AND attgenerated = '' ORDER BY attnum", (t,)))
                    b.rows[t] = (cols, "[" + ",".join(new) + "]")
        b.sequences, b.fakes, b.ids = after.sequences, after.fakes, (stack.cid, stack.sid, stack.units)
        return b

    def apply(self, stack) -> None:
        with stack.pool.connection() as c:
            c.execute("SET LOCAL session_replication_role = replica")   # the rows are already consistent: no triggers
            for t, (cols, rows) in self.rows.items():
                c.execute(f"INSERT INTO {t} ({cols}) OVERRIDING SYSTEM VALUE"
                          f" SELECT {cols} FROM json_populate_recordset(NULL::{t}, %s)", (rows,))
            for seq, value, called in self.sequences:
                c.execute("SELECT setval(%s, %s, %s)", (seq, value, called))
        for name, state in self.fakes.items():
            vars(getattr(stack, name)).update(copy.deepcopy(state))
        stack.cid, stack.sid, stack.units = self.ids


_builds: dict[str, _Build] = {}


def concept_id(conn, course_id: int, name: str) -> int:
    return conn.execute(
        """SELECT c.id FROM concepts c JOIN courses o ON o.active_taxonomy_version_id = c.taxonomy_version_id
           WHERE o.id = %s AND c.name = %s""", (course_id, name)).fetchone()["id"]


def new_student(conn, name: str = "s") -> int:
    sid = conn.execute("INSERT INTO students (name) VALUES (%s) RETURNING id", (name,)).fetchone()["id"]
    conn.commit()
    return sid


def make_attempt(conn, student_id: int, course_id: int, question_id: int, kind: str = "quiz") -> int:
    """An unanswered attempt on `question_id` in a fresh assessment of the course's active taxonomy version."""
    v = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (course_id,)).fetchone()["v"]
    aid = conn.execute(
        "INSERT INTO assessments (student_id, course_id, taxonomy_version_id, kind, scope, selection_params)"
        " VALUES (%s, %s, %s, %s, '{}', '{}') RETURNING id", (student_id, course_id, v, kind)).fetchone()["id"]
    q = conn.execute("SELECT stem FROM questions WHERE id = %s", (question_id,)).fetchone()
    return conn.execute(
        "INSERT INTO attempts (assessment_id, student_id, question_id, rendered_stem) VALUES (%s, %s, %s, %s) RETURNING id",
        (aid, student_id, question_id, q["stem"])).fetchone()["id"]


def first_question(conn, course_id: int, concept: str, qtype: str = "mcq", difficulty: str = "medium") -> int:
    return conn.execute(
        """SELECT q.id FROM questions q JOIN question_concepts qc ON qc.question_id = q.id
           JOIN concepts c ON c.id = qc.concept_id JOIN courses o ON o.active_taxonomy_version_id = c.taxonomy_version_id
           WHERE o.id = %s AND c.name = %s AND q.type = %s AND q.difficulty_label = %s AND q.status = 'verified'
           ORDER BY q.id LIMIT 1""", (course_id, concept, qtype, difficulty)).fetchone()["id"]


def add_question(conn, stack, course_id: int, concept: str, *, qtype: str = "mcq", difficulty: str = "medium",
                 stem: str | None = None, status: str = "verified", level: int = 3, unique: str = "",
                 numeric_params: dict | None = None, b: float | None = None) -> int:
    """Insert a complete question by hand (verification row, links, embedding) so selection and grading tests
    control exactly what the bank holds. `level` 1 = same model, 3 = cross-family."""
    import json

    from psycopg.types.json import Jsonb

    from app.llm import RunRecord, vec_literal

    cid = concept_id(conn, course_id, concept)
    v = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (course_id,)).fetchone()["v"]
    gen_model = stack.models.model_id("gen")
    ver_role = "gen" if level == 1 else "verify"
    prompt_id = stack.models.registry.prompts["gen_question"][0]
    g = stack.models.record(conn, RunRecord("gen", {}, f"g{unique}{stem}{concept}{qtype}{difficulty}", output={}, prompt_id=prompt_id))
    r = stack.models.record(conn, RunRecord(ver_role, {}, f"v{unique}{stem}{concept}{qtype}{difficulty}", output={}, prompt_id=prompt_id))
    family = stack.settings.gen.family if level == 1 else stack.settings.verify.family
    ver = conn.execute(
        """INSERT INTO verifications (target_kind, generator_run_id, generator_model_id, generator_family, verifier_run_id,
                                      verifier_model_id, verifier_family, passed) VALUES ('question', %s, %s, %s, %s, %s, %s, true)
           RETURNING id""", (g, gen_model, stack.settings.gen.family, r, stack.models.model_id(ver_role), family)).fetchone()["id"]
    stem = stem or f"Question about {concept} {qtype} {difficulty} {unique}"
    options = rubric = spec = None
    if qtype == "mcq":
        mids = [conn.execute("INSERT INTO misconceptions (concept_id, description) VALUES (%s, %s) RETURNING id",
                             (cid, f"Wrong idea {i} about {concept} {unique}")).fetchone()["id"] for i in range(3)]
        options = [{"text": f"Right about {concept} {unique}", "correct": True, "misconception_id": None}] + [
            {"text": f"Wrong {i} {concept} {unique}", "correct": False, "misconception_id": mids[i]} for i in range(3)]
    elif qtype == "short":
        unit = conn.execute("SELECT unit_id FROM unit_concepts WHERE concept_id = %s AND status = 'accepted' LIMIT 1", (cid,)).fetchone()["unit_id"]
        rubric = [{"point": f"states idea one of {concept} {unique}", "unit_id": unit}, {"point": f"states idea two of {concept} {unique}", "unit_id": unit}]
    else:
        spec = {"params": numeric_params or {"a": [1, 5, 1], "b": [1, 5, 1]}, "solver": "def solve(**p):\n    return p['a'] * p['b']", "tolerance": 0.01}
        stem = stem if stem and "{a}" in stem else f"Compute {{a}} times {{b}} for {concept} {unique}"
    [vec] = stack.embedder.embed([stem])
    sig = f"{concept}|{qtype}|{difficulty}|{unique}|{stem}"
    qid = conn.execute(
        """INSERT INTO questions (course_id, taxonomy_version_id, type, stem, options, rubric, numeric_spec, explanation,
                                  difficulty_label, b, b_var, signature, stem_embedding, embedding_model_id, generator_run_id,
                                  verification_id, status, reason)
           VALUES (%s, %s, %s, %s, %s, %s, %s, 'Because it is so.', %s, %s, 1.0, %s, %s::vector, %s, %s, %s, %s, %s) RETURNING id""",
        (course_id, v, qtype, stem, Jsonb(options) if options else None, Jsonb(rubric) if rubric else None,
         Jsonb(spec) if spec else None, difficulty, {"easy": -1.0, "medium": 0.0, "hard": 1.0}[difficulty] if b is None else b,
         json.dumps(sig), vec_literal(vec), stack.models.model_id("embed"), g, ver, status,
         None if status != "rejected" else "test")).fetchone()["id"]
    conn.execute("INSERT INTO question_concepts (question_id, concept_id, weight) VALUES (%s, %s, 1.0)", (qid, cid))
    conn.execute("INSERT INTO question_sources (question_id, unit_id, unit_origin)"
                 " SELECT %s, unit_id, 'source' FROM unit_concepts WHERE concept_id = %s AND status = 'accepted' LIMIT 1", (qid, cid))
    return qid


def set_theta(conn, student_id: int, course_id: int, concept: str, theta: float, var: float = 0.5, n: int = 3,
              h: float = 5.0, last=None) -> int:
    """Put a student_concepts row straight in (selection tests: a known state, no event history needed)."""
    cid = concept_id(conn, course_id, concept)
    conn.execute(
        """INSERT INTO student_concepts (student_id, concept_id, theta, theta_var, n_obs, half_life_days, last_practiced)
           VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (student_id, concept_id) DO UPDATE SET theta = EXCLUDED.theta,
           theta_var = EXCLUDED.theta_var, n_obs = EXCLUDED.n_obs, half_life_days = EXCLUDED.half_life_days,
           last_practiced = EXCLUDED.last_practiced""", (student_id, cid, theta, var, n, h, last))
    return cid


@pytest.fixture
def api(stack):
    """TestClient on the real app with the fakes; `api.cid` is a new course, `api.stack` the stack.
    `api.up(data, name)` uploads to that course."""
    import io

    from fastapi.testclient import TestClient

    from app.main import create_app

    # the lexical fake reranker scores a word mentioned once as 1/3, so a question whose words each occur once scores 0.33
    stack.settings.provisional_thresholds["sufficiency"] = 0.3
    with TestClient(create_app(stack.settings, stack.factory)) as c:
        c.stack = stack
        c.cid = c.post("/courses", json={"name": "c"}).json()["id"]
        c.up = lambda data, name, cid=None: c.post(f"/courses/{cid or c.cid}/sources",
                                                    files={"file": (name, io.BytesIO(data), "application/octet-stream")})
        yield c


# --- authenticated API clients -------------------------------------------------------------------------------------------
# Every route except /health, /ready and the /auth/* entry points needs a bearer token. A TestClient entered with `with`
# is signed in as a fresh user (with its own student profile); `client.act_as(student_id)` switches to the user owning
# that student (linking a new user to a student made directly in the database), `client.act_as(name=...)` to a new user.
# Courses belong to one user, but most tests share one library between their learners: the acting user takes over every
# course when it signs in, and claims courses made directly in the database before each request. test_auth.py checks
# real isolation with clients that do not go through act_as.

def _act_as(self, student_id: int | None = None, name: str = "tester") -> int:
    from app import auth

    st = self.app.state
    with st.pool.connection() as c:
        if student_id is None:
            user_id = None
        else:
            row = c.execute("SELECT user_id FROM students WHERE id = %s", (student_id,)).fetchone()
            assert row is not None, f"no student {student_id}"
            user_id = row["user_id"]
        if user_id is None:
            user_id = c.execute(   # the hash is never checked: tests sign in by minting a token
                "INSERT INTO users (username, password_hash, display_name) VALUES (%s, '!', %s) RETURNING id",
                (f"u_{uuid.uuid4().hex[:12]}", name)).fetchone()["id"]
            if student_id is None:
                student_id = c.execute("INSERT INTO students (name, user_id) VALUES (%s, %s) RETURNING id",
                                       (name, user_id)).fetchone()["id"]
            else:
                c.execute("UPDATE students SET user_id = %s WHERE id = %s", (user_id, student_id))
        version = c.execute("SELECT token_version FROM users WHERE id = %s", (user_id,)).fetchone()["token_version"]
        c.execute("UPDATE courses SET owner_user_id = %s", (user_id,))
    token = auth.create_access_token(user_id, version, st.settings.jwt_secret_key,
                                     st.settings.jwt_access_token_expire_minutes)
    self.headers["Authorization"] = f"Bearer {token}"
    self.test_user_id = user_id
    return student_id


def _claim_unowned_courses(client) -> None:
    user_id = getattr(client, "test_user_id", None)
    if user_id is None:
        return
    try:
        with client.app.state.pool.connection() as c:
            c.execute("UPDATE courses SET owner_user_id = %s WHERE owner_user_id IS NULL", (user_id,))
    except Exception:   # noqa: BLE001 - a test that broke the database on purpose
        pass


@pytest.fixture(autouse=True)
def _signed_in_test_clients(monkeypatch):
    from fastapi.testclient import TestClient

    enter = TestClient.__enter__

    def signed_in_enter(self):
        client = enter(self)
        try:
            client.student_id = client.act_as()
        except Exception:   # noqa: BLE001 - a test of an unreachable/unmigrated database signs in nowhere
            pass
        return client

    request = TestClient.request

    def claiming_request(self, *args, **kwargs):
        _claim_unowned_courses(self)
        return request(self, *args, **kwargs)

    monkeypatch.setattr(TestClient, "__enter__", signed_in_enter)
    monkeypatch.setattr(TestClient, "request", claiming_request)
    monkeypatch.setattr(TestClient, "act_as", _act_as, raising=False)
