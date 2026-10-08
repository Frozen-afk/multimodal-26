"""GET /courses and the recovery paths behind the course picker: empty DB, first course, stale or deleted ids, volume reset."""

from fastapi.testclient import TestClient
from test_main import app_with_fakes


def client(settings):
    return TestClient(app_with_fakes(settings))


def test_fresh_empty_database_lists_nothing(empty_dsn, make_settings):
    with client(make_settings(database_url=empty_dsn)) as c:
        r = c.get("/courses")
        assert r.status_code == 200 and r.json() == []


def test_default_practice_profile_is_stable(empty_dsn, make_settings):
    with client(make_settings(database_url=empty_dsn)) as c:
        first = c.post("/students/default")
        second = c.post("/students/default")
        assert first.status_code == second.status_code == 200
        assert first.json()["id"] == second.json()["id"]


def test_create_first_course_then_list_and_select(empty_dsn, make_settings):
    with client(make_settings(database_url=empty_dsn)) as c:
        made = c.post("/courses", json={"name": "  Intro ML  "})
        assert made.status_code == 201 and made.json()["name"] == "Intro ML"
        assert c.get("/courses").json() == [{"id": made.json()["id"], "name": "Intro ML", "state": "created"}]
        assert c.get(f"/courses/{made.json()['id']}").json()["name"] == "Intro ML"
        assert c.post("/courses", json={"name": "   "}).status_code == 422
        renamed = c.patch(f"/courses/{made.json()['id']}", json={"name": "  Applied ML  "})
        assert renamed.status_code == 200 and renamed.json()["name"] == "Applied ML"
        assert c.get("/courses").json()[0]["name"] == "Applied ML"


def test_select_existing_among_several_newest_first(dsn, make_settings):
    with client(make_settings(database_url=dsn)) as c:
        ids = [c.post("/courses", json={"name": n}).json()["id"] for n in ("a", "b", "c")]
        listed = c.get("/courses").json()
        assert [x["id"] for x in listed] == ids[::-1]
        for x in listed:  # every listed id resolves
            assert c.get(f"/courses/{x['id']}").json()["name"] == x["name"]


def test_stale_saved_id_is_404_and_not_listed(dsn, make_settings):
    with client(make_settings(database_url=dsn)) as c:
        c.post("/courses", json={"name": "real"})
        r = c.get("/courses/99999")
        assert r.status_code == 404 and r.json() == {"detail": "course not found"}
        assert 99999 not in [x["id"] for x in c.get("/courses").json()]


def test_deleted_course_disappears(dsn, make_settings, conn):
    with client(make_settings(database_url=dsn)) as c:
        keep = c.post("/courses", json={"name": "keep"}).json()["id"]
        gone = c.post("/courses", json={"name": "gone"}).json()["id"]
        conn.execute("DELETE FROM courses WHERE id = %s", (gone,))
        conn.commit()
        assert c.get(f"/courses/{gone}").status_code == 404
        assert [x["id"] for x in c.get("/courses").json()] == [keep]


def test_recovery_after_volume_reset(dsn, empty_dsn, make_settings):
    """`docker compose down -v`: the old id is 404 against the empty database, the list is empty, a new course works."""
    with client(make_settings(database_url=dsn)) as old:
        for n in ("x", "y", "z"):
            old.post("/courses", json={"name": n})
        stale = old.get("/courses").json()[0]["id"]
    with client(make_settings(database_url=empty_dsn)) as c:  # same API, fresh volume
        assert c.get(f"/courses/{stale}").status_code == 404
        assert c.get("/courses").json() == []
        new = c.post("/courses", json={"name": "again"})
        assert new.status_code == 201
        assert [x["name"] for x in c.get("/courses").json()] == ["again"]
