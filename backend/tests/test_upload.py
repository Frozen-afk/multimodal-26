import io
from pathlib import Path

import pymupdf
import pytest
from conftest import CORPUS, serve
from fastapi.testclient import TestClient

from app import courses, sources
from app.main import create_app


@pytest.fixture
def client(stack):
    with TestClient(create_app(stack.settings, stack.factory)) as c:
        c.stack = stack
        c.cid = c.post("/courses", json={"name": "c"}).json()["id"]
        yield c


def up(client, content, name="a.pdf", cid=None):
    return client.post(f"/courses/{cid or client.cid}/sources", files={"file": (name, io.BytesIO(content), "application/pdf")})


def tmp_left(client) -> list:
    d = Path(client.stack.settings.data_dir) / ".tmp"
    return list(d.iterdir()) if d.exists() else []


def small_pdf(text="hello", password=None) -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    if password:
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw=password, user_pw=password)
    return doc.tobytes()


def test_rejects_bad_extension_magic_and_unreadable(client):
    assert up(client, small_pdf(), "a.exe").status_code == 415
    assert up(client, small_pdf(), "noext").status_code == 415
    r = up(client, b"just some text, not a pdf", "a.pdf")
    assert r.status_code == 415 and "does not match" in r.json()["detail"]
    assert up(client, b"%PDF-1.4\nthis is garbage", "a.pdf").status_code == 422
    assert up(client, small_pdf(password="pw"), "a.pdf").status_code == 422
    assert up(client, b"", "a.pdf").status_code == 400
    assert tmp_left(client) == []
    assert client.get(f"/courses/{client.cid}").json()["sources"] == []
    assert client.get(f"/courses/{client.cid}").json()["state"] == "created"


def test_size_cap_is_enforced_while_streaming(client, monkeypatch):
    kind, magic, _ = sources.ALLOWED[".pdf"]
    monkeypatch.setitem(sources.ALLOWED, ".pdf", (kind, magic, 500))
    r = up(client, small_pdf("x" * 2000))
    assert r.status_code == 413
    assert tmp_left(client) == []
    huge = client.post(f"/courses/{client.cid}/sources", files={"file": ("a.pdf", io.BytesIO(small_pdf()))},
                       headers={"Content-Length": str(10 * 1024 * 1024)})
    assert huge.status_code == 413   # declared size over cap + slack is refused before the body is parsed


def test_client_filename_never_becomes_a_path(client):
    r = up(client, small_pdf(), "../../etc/passwd.pdf")
    assert r.status_code == 201
    src = r.json()["source"]
    assert src["filename"] == "passwd.pdf"
    root = Path(client.stack.settings.data_dir)
    files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    assert files == [f"{client.cid}/{src['id']}/original.pdf"]
    with client.stack.pool.connection() as c:
        assert c.execute("SELECT path FROM sources").fetchone()["path"] == files[0]


def test_duplicate_upload_returns_existing_source_without_new_job(client):
    pdf = small_pdf("same")      # PyMuPDF output differs between calls, so keep one byte string
    a = up(client, pdf)
    b = up(client, pdf, "other-name.pdf")
    assert (a.status_code, b.status_code) == (201, 200)
    assert b.json()["duplicate"] is True and b.json()["source"]["id"] == a.json()["source"]["id"]
    assert len(client.get(f"/courses/{client.cid}").json()["sources"]) == 1
    with client.stack.pool.connection() as c:
        assert c.execute("SELECT count(*) AS n FROM jobs").fetchone()["n"] == 1
    # the same bytes in another course is a separate source
    other = client.post("/courses", json={"name": "d"}).json()["id"]
    assert up(client, pdf, cid=other).status_code == 201


def test_unknown_and_archived_course(client):
    assert up(client, small_pdf(), cid=9999).status_code == 404
    assert client.post(f"/courses/{client.cid}/archive").status_code == 200
    r = up(client, small_pdf())
    assert r.status_code == 409 and tmp_left(client) == []


def test_upload_to_failed_course_resumes_ingesting(client):
    with client.stack.pool.connection() as c:
        courses.transition(c, client.cid, "ingesting", "t")
        courses.transition(c, client.cid, "failed", "t")
    assert up(client, small_pdf()).status_code == 201
    assert client.get(f"/courses/{client.cid}").json()["state"] == "ingesting"


def test_rolled_back_upload_leaves_no_file(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("enqueue failed")
    monkeypatch.setattr(sources.jobs, "enqueue", boom)
    with pytest.raises(RuntimeError):
        up(client, small_pdf())
    root = Path(client.stack.settings.data_dir)
    assert [p for p in root.rglob("*") if p.is_file()] == []
    with client.stack.pool.connection() as c:
        assert c.execute("SELECT count(*) AS n FROM sources").fetchone()["n"] == 0


def test_real_corpus_is_accepted(client):
    assert up(client, CORPUS.read_bytes(), "intro_ml.pdf").status_code == 201


def test_source_file_404s(client):
    assert client.get("/sources/999/file").status_code == 404
    sid = up(client, small_pdf()).json()["source"]["id"]
    Path(client.stack.settings.data_dir, str(client.cid), str(sid), "original.pdf").unlink()
    assert client.get(f"/sources/{sid}/file").status_code == 404


def test_remove_last_pdf_preserves_file_and_can_restore(client):
    pdf = small_pdf("a meaningful lesson")
    sid = up(client, pdf, "lesson.pdf").json()["source"]["id"]
    assert client.stack.worker.run_once()
    serve(client.stack.pool, client.cid)
    removed = client.delete(f"/courses/{client.cid}/sources/{sid}")
    assert removed.status_code == 200 and removed.json()["state"] == "created"
    assert removed.json()["sources"][0]["state"] == "retired"
    assert client.get(f"/sources/{sid}/file").status_code == 200
    assert up(client, pdf, "lesson.pdf").status_code == 409
    restored = client.post(f"/courses/{client.cid}/sources/{sid}/restore")
    assert restored.status_code == 200 and restored.json()["state"] == "building_taxonomy"
    assert restored.json()["sources"][0]["state"] == "ready"


def test_remove_queued_pdf_cancels_its_job_and_can_restore(client):
    sid = up(client, small_pdf("queued lesson"), "queued.pdf").json()["source"]["id"]
    removed = client.delete(f"/courses/{client.cid}/sources/{sid}")
    assert removed.status_code == 200 and removed.json()["state"] == "created"
    assert removed.json()["sources"][0]["state"] == "retired"
    with client.stack.pool.connection() as c:
        assert c.execute("SELECT status FROM jobs WHERE source_id = %s", (sid,)).fetchone()["status"] == "cancelled"
    assert client.stack.worker.run_once() is False
    restored = client.post(f"/courses/{client.cid}/sources/{sid}/restore")
    assert restored.status_code == 200 and restored.json()["state"] == "ingesting"
    assert restored.json()["sources"][0]["job"]["status"] == "queued"


def test_remove_one_queued_pdf_keeps_the_other_in_ingestion(client):
    first = up(client, small_pdf("first pending"), "one.pdf").json()["source"]["id"]
    second = up(client, small_pdf("second pending"), "two.pdf").json()["source"]["id"]
    removed = client.delete(f"/courses/{client.cid}/sources/{first}")
    assert removed.status_code == 200 and removed.json()["state"] == "ingesting"
    assert client.stack.worker.run_once()
    course = client.get(f"/courses/{client.cid}").json()
    assert {s["id"]: s["state"] for s in course["sources"]} == {first: "retired", second: "ready"}
    assert course["state"] == "building_taxonomy"


def test_second_pdf_starts_taxonomy_refresh_after_ingest(client):
    up(client, small_pdf("first lesson"), "one.pdf")
    assert client.stack.worker.run_once()
    serve(client.stack.pool, client.cid)
    assert up(client, small_pdf("second lesson"), "two.pdf").status_code == 201
    assert client.stack.worker.run_once()
    course = client.get(f"/courses/{client.cid}").json()
    assert course["state"] == "updating" and course["progress"] < 1
    assert any(j["kind"] == "build_taxonomy" and j["status"] == "queued" for j in course["jobs"])


def test_remove_one_of_multiple_pdfs_rebuilds_from_remaining_source(client):
    first = up(client, small_pdf("first source"), "one.pdf").json()["source"]["id"]
    second = up(client, small_pdf("second source"), "two.pdf").json()["source"]["id"]
    assert client.stack.worker.run_once()
    assert client.stack.worker.run_once()
    serve(client.stack.pool, client.cid)
    result = client.delete(f"/courses/{client.cid}/sources/{first}")
    assert result.status_code == 200 and result.json()["state"] == "updating"
    by_id = {s["id"]: s for s in result.json()["sources"]}
    assert by_id[first]["state"] == "retired" and by_id[second]["state"] == "ready"
    assert client.get(f"/sources/{first}/file").status_code == 200
    assert any(j["kind"] == "build_taxonomy" for j in result.json()["jobs"])


def test_failed_pdf_restore_requeues_ingestion_instead_of_marking_it_ready(client):
    sid = up(client, small_pdf("retry me"), "retry.pdf").json()["source"]["id"]
    with client.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET status = 'dead', finished_at = now() WHERE source_id = %s", (sid,))
        c.execute("UPDATE sources SET state = 'failed', error = 'test failure' WHERE id = %s", (sid,))
        courses.transition(c, client.cid, "failed", "test")
    assert client.delete(f"/courses/{client.cid}/sources/{sid}").json()["state"] == "created"
    restored = client.post(f"/courses/{client.cid}/sources/{sid}/restore")
    assert restored.status_code == 200 and restored.json()["state"] == "ingesting"
    assert restored.json()["sources"][0]["state"] == "queued"
    assert restored.json()["sources"][0]["job"]["status"] == "queued"


def test_delete_course_removes_database_and_files(client):
    sid = up(client, small_pdf("to delete"), "delete.pdf").json()["source"]["id"]
    path = Path(client.stack.settings.data_dir, str(client.cid), str(sid), "original.pdf")
    assert path.is_file()
    assert client.delete(f"/courses/{client.cid}").status_code == 204
    assert client.get(f"/courses/{client.cid}").status_code == 404
    assert not path.exists()


def test_source_path_escape_is_refused(client):
    sid = up(client, small_pdf()).json()["source"]["id"]
    with client.stack.pool.connection() as c:
        c.execute("UPDATE sources SET path = '../../../etc/hostname' WHERE id = %s", (sid,))
    assert client.get(f"/sources/{sid}/file").status_code == 404
