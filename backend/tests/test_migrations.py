import shutil
import threading

import psycopg
import pytest
from app import db
from psycopg.rows import dict_row


def versions(dsn):
    with psycopg.connect(dsn, row_factory=dict_row) as c:
        return [(r["version"], r["name"]) for r in c.execute("SELECT * FROM schema_migrations ORDER BY version")]


@pytest.fixture
def mdir(tmp_path):
    """Copy of the real migrations plus room to add more."""
    d = tmp_path / "migrations"
    shutil.copytree(db.MIGRATIONS_DIR, d)
    return d


def test_applies_in_order_and_records_checksums(empty_dsn):
    assert db.migrate(empty_dsn) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    with psycopg.connect(empty_dsn, row_factory=dict_row) as c:
        rows = c.execute("SELECT * FROM schema_migrations ORDER BY version").fetchall()
        assert [r["sha256"] for r in rows] == [m.sha256 for m in db.load_migrations()]
        assert c.execute("SELECT count(*) AS n FROM course_state_transitions").fetchone()["n"] == 20


def test_rerun_is_noop(empty_dsn):
    db.migrate(empty_dsn)
    assert db.migrate(empty_dsn) == []


def test_live_evaluation_upgrade_preserves_existing_course_and_chat_migrations(empty_dsn, mdir):
    (mdir / "0016_live_evaluation.sql").unlink()
    (mdir / "0017_on_demand_questions.sql").unlink()
    (mdir / "0018_topic_summaries.sql").unlink()
    assert db.migrate(empty_dsn, mdir)[-1] == 15
    with psycopg.connect(empty_dsn) as c:
        course_id = c.execute("INSERT INTO courses(name) VALUES ('Existing course') RETURNING id").fetchone()[0]
    assert db.migrate(empty_dsn) == [16, 17, 18]
    with psycopg.connect(empty_dsn) as c:
        assert c.execute("SELECT name FROM courses WHERE id = %s", (course_id,)).fetchone()[0] == "Existing course"
        assert c.execute("SELECT to_regclass('evaluation_sessions')").fetchone()[0] == "evaluation_sessions"
    assert versions(empty_dsn)[-3:] == [(16, "live_evaluation"), (17, "on_demand_questions"), (18, "topic_summaries")]


def test_on_demand_upgrade_moves_a_course_filling_its_bank_to_ready(empty_dsn, mdir):
    (mdir / "0017_on_demand_questions.sql").unlink()
    (mdir / "0018_topic_summaries.sql").unlink()
    db.migrate(empty_dsn, mdir)
    with psycopg.connect(empty_dsn, row_factory=dict_row) as c:
        cid = c.execute("INSERT INTO courses (name) VALUES ('Old course') RETURNING id").fetchone()["id"]
        tv = c.execute("INSERT INTO taxonomy_versions (course_id, version, status, config, activated_at)"
                       " VALUES (%s, 1, 'activated', '{}', now()) RETURNING id", (cid,)).fetchone()["id"]
        c.execute("UPDATE courses SET active_taxonomy_version_id = %s WHERE id = %s", (tv, cid))
        for a, b in (("created", "ingesting"), ("ingesting", "building_taxonomy"), ("building_taxonomy", "filling_bank")):
            c.execute("INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (%s, %s, %s, 'x')",
                      (cid, a, b))
    assert db.migrate(empty_dsn) == [17, 18]
    with psycopg.connect(empty_dsn, row_factory=dict_row) as c:
        assert c.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
        last = c.execute("SELECT from_state, to_state, reason FROM course_events WHERE course_id = %s ORDER BY id DESC"
                         " LIMIT 1", (cid,)).fetchone()
        assert (last["from_state"], last["to_state"], last["reason"]) == ("filling_bank", "ready", "on_demand_questions")


def test_new_files_apply_in_numeric_order(empty_dsn, mdir):
    (mdir / "0103_c.sql").write_text("CREATE TABLE t3 (n int); INSERT INTO t3 VALUES (3);")
    (mdir / "0102_b.sql").write_text("CREATE TABLE t2 (n int);")
    assert db.migrate(empty_dsn, mdir) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 102, 103]
    assert versions(empty_dsn) == [(1, "initial"), (2, "taxonomy_slice2"), (3, "assessment_slice3"), (4, "media_slice4"),
                                 (5, "tutor_enrichment"), (6, "enrichment_verification"), (7, "tutor_lesson"),
                                 (8, "cooperative_bank"), (9, "voice_transcription"), (10, "interactive_visuals"),
                                 (11, "auth"), (12, "auth_sessions"), (13, "course_owner"), (14, "chat_history"), (15, "chat_pending_and_preferences"), (16, "live_evaluation"), (17, "on_demand_questions"), (18, "topic_summaries"), (102, "b"), (103, "c")]


def test_modified_applied_file_fails(empty_dsn, mdir):
    db.migrate(empty_dsn, mdir)
    f = mdir / "0001_initial.sql"
    f.write_text(f.read_text() + "\n-- edited\n")
    with pytest.raises(db.MigrationError, match="was modified"):
        db.migrate(empty_dsn, mdir)


def test_missing_applied_file_fails(empty_dsn, mdir):
    db.migrate(empty_dsn, mdir)
    (mdir / "0001_initial.sql").unlink()
    with pytest.raises(db.MigrationError, match="missing from disk"):
        db.migrate(empty_dsn, mdir)


def test_late_lower_number_fails(empty_dsn, mdir):
    (mdir / "0105_e.sql").write_text("CREATE TABLE t5 (n int);")
    db.migrate(empty_dsn, mdir)
    (mdir / "0102_b.sql").write_text("CREATE TABLE t2 (n int);")
    with pytest.raises(db.MigrationError, match="sorts before"):
        db.migrate(empty_dsn, mdir)


def test_bad_names_and_duplicates_rejected(mdir):
    (mdir / "notes.sql").write_text("")
    with pytest.raises(db.MigrationError, match="bad migration file name"):
        db.load_migrations(mdir)
    (mdir / "notes.sql").unlink()
    (mdir / "0001_other.sql").write_text("")
    with pytest.raises(db.MigrationError, match="duplicate"):
        db.load_migrations(mdir)


def test_failed_migration_rolls_back_only_itself(empty_dsn, mdir):
    (mdir / "0102_ok.sql").write_text("CREATE TABLE ok2 (n int);")
    (mdir / "0103_bad.sql").write_text("CREATE TABLE half3 (n int); SELECT 1/0;")
    with pytest.raises(psycopg.errors.DivisionByZero):
        db.migrate(empty_dsn, mdir)
    assert versions(empty_dsn) == [(1, "initial"), (2, "taxonomy_slice2"), (3, "assessment_slice3"), (4, "media_slice4"), (5, "tutor_enrichment"), (6, "enrichment_verification"), (7, "tutor_lesson"), (8, "cooperative_bank"), (9, "voice_transcription"), (10, "interactive_visuals"), (11, "auth"), (12, "auth_sessions"), (13, "course_owner"), (14, "chat_history"), (15, "chat_pending_and_preferences"), (16, "live_evaluation"), (17, "on_demand_questions"), (18, "topic_summaries"), (102, "ok")]
    with psycopg.connect(empty_dsn) as c:
        assert c.execute("SELECT to_regclass('half3')").fetchone()[0] is None
        assert c.execute("SELECT to_regclass('ok2')").fetchone()[0] is not None


def test_concurrent_startups_apply_once(empty_dsn):
    results, errs = [], []

    def go():
        try:
            results.append(db.migrate(empty_dsn))
        except Exception as e:  # noqa: BLE001  # pragma: no cover - collect any thread failure for the main thread
            errs.append(e)

    threads = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in threads]
    [t.join(30) for t in threads]
    assert not errs
    assert sorted(map(tuple, results)) == [(), (), (), (), (), (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)]  # exactly one runner did the work
    assert versions(empty_dsn) == [(1, "initial"), (2, "taxonomy_slice2"), (3, "assessment_slice3"), (4, "media_slice4"), (5, "tutor_enrichment"), (6, "enrichment_verification"), (7, "tutor_lesson"), (8, "cooperative_bank"), (9, "voice_transcription"), (10, "interactive_visuals"), (11, "auth"), (12, "auth_sessions"), (13, "course_owner"), (14, "chat_history"), (15, "chat_pending_and_preferences"), (16, "live_evaluation"), (17, "on_demand_questions"), (18, "topic_summaries")]


def test_advisory_lock_blocks_runner(empty_dsn):
    holder = psycopg.connect(empty_dsn, autocommit=True)
    holder.execute("SELECT pg_advisory_lock(%s)", (db.MIGRATION_LOCK_KEY,))
    done = threading.Event()
    t = threading.Thread(target=lambda: (db.migrate(empty_dsn), done.set()))
    t.start()
    try:
        assert not done.wait(1.0), "migrate ran while the advisory lock was held"
        holder.execute("SELECT pg_advisory_unlock(%s)", (db.MIGRATION_LOCK_KEY,))
        assert done.wait(15), "migrate did not proceed after the lock was released"
    finally:
        holder.close()
        t.join(15)
    assert versions(empty_dsn) == [(1, "initial"), (2, "taxonomy_slice2"), (3, "assessment_slice3"), (4, "media_slice4"), (5, "tutor_enrichment"), (6, "enrichment_verification"), (7, "tutor_lesson"), (8, "cooperative_bank"), (9, "voice_transcription"), (10, "interactive_visuals"), (11, "auth"), (12, "auth_sessions"), (13, "course_owner"), (14, "chat_history"), (15, "chat_pending_and_preferences"), (16, "live_evaluation"), (17, "on_demand_questions"), (18, "topic_summaries")]


def test_lock_released_after_failure(empty_dsn, mdir):
    (mdir / "0102_bad.sql").write_text("SELECT 1/0;")
    with pytest.raises(psycopg.errors.DivisionByZero):
        db.migrate(empty_dsn, mdir)
    with psycopg.connect(empty_dsn, autocommit=True) as c:
        assert c.execute("SELECT pg_try_advisory_lock(%s)", (db.MIGRATION_LOCK_KEY,)).fetchone()[0] is True


def test_migrations_current(empty_dsn, mdir):
    with psycopg.connect(empty_dsn, row_factory=dict_row) as c:
        assert db.migrations_current(c, mdir) is False  # nothing applied yet
        c.rollback()
        db.migrate(empty_dsn, mdir)
        assert db.migrations_current(c, mdir) is True
        c.rollback()
        (mdir / "0102_b.sql").write_text("SELECT 1;")
        assert db.migrations_current(c, mdir) is False
