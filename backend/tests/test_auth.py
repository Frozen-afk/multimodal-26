"""Registration, login, token refresh and revocation, rate limiting, and per-user access to learner data."""

import pytest
from app import auth
from fastapi.testclient import TestClient
from test_main import app_with_fakes

PASSWORD = "correct-horse-1"


@pytest.fixture
def anon(dsn, make_settings):
    """A client with no credentials (the autouse sign-in header removed)."""
    with TestClient(app_with_fakes(make_settings(database_url=dsn, login_max_failures=3))) as c:
        del c.headers["Authorization"]
        c.test_user_id = None   # no shared-library plumbing: real per-user isolation
        with c.app.state.pool.connection() as db:
            db.execute("DELETE FROM users")   # nor the auto-signed-in user: tests here start with no accounts
        yield c


def register(c, username="asha", password=PASSWORD, **kw):
    return c.post("/auth/register", json={"username": username, "password": password, "confirm_password": password,
                                          "display_name": "Asha", **kw})


def bearer(r):
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_register_login_me_and_profile(anon):
    r = register(anon)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == 30 * 60
    assert body["user"]["username"] == "asha" and body["user"]["student_id"]
    assert body["refresh_token"] and body["media_token"] and body["media_expires_in"] == 24 * 3600
    assert not r.headers.get_list("set-cookie")   # nothing shared by the browser's tabs: each tab keeps its own tokens
    assert r.headers["cache-control"] == "no-store"
    me = anon.get("/auth/me", headers=bearer(r))
    assert me.json() == body["user"]
    assert anon.get("/students/me", headers=bearer(r)).json()["id"] == body["user"]["student_id"]
    login = anon.post("/auth/login", json={"username": "ASHA", "password": PASSWORD})   # usernames ignore case
    assert login.status_code == 200 and login.json()["user"]["id"] == body["user"]["id"]


@pytest.mark.parametrize("override, detail", [
    ({"password": "short1"}, None),
    ({"password": "onlyletters"}, "letter and one digit"),
    ({"password": "x1" * 40}, "72 bytes"),
    ({"password": "asha12345", "username": "asha12345"}, "must not be the username"),
    ({"username": "a b"}, None),
    ({"display_name": "   "}, None),
])
def test_register_rejects_weak_or_malformed_input(anon, override, detail):
    pw = override.pop("password", PASSWORD)
    r = register(anon, password=pw, **override)
    assert r.status_code == 422, r.text
    if detail:
        assert detail in r.json()["detail"]


def test_register_rejects_mismatch_and_duplicate(anon):
    r = anon.post("/auth/register", json={"username": "bo", "password": PASSWORD, "confirm_password": PASSWORD + "x",
                                          "display_name": "B"})
    assert r.status_code == 422
    assert register(anon).status_code == 201
    dup = register(anon, username="ASHA")
    assert dup.status_code == 409 and dup.json()["detail"] == "username is already taken"


def test_wrong_password_and_unknown_user_look_the_same_then_rate_limit(anon):
    register(anon)
    wrong = anon.post("/auth/login", json={"username": "asha", "password": "nope-12345"})
    unknown = anon.post("/auth/login", json={"username": "ghost", "password": "nope-12345"})
    assert wrong.status_code == unknown.status_code == 401 and wrong.json() == unknown.json()
    anon.post("/auth/login", json={"username": "asha", "password": "nope-12345"})
    anon.post("/auth/login", json={"username": "asha", "password": "nope-12345"})
    blocked = anon.post("/auth/login", json={"username": "asha", "password": PASSWORD})   # even the right password
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0


def test_protected_routes_need_a_valid_access_token(anon, make_settings):
    assert anon.get("/health").status_code == 200
    assert anon.get("/courses").status_code == 401
    assert anon.get("/auth/me").status_code == 401
    assert anon.get("/courses", headers={"Authorization": "Bearer junk"}).status_code == 401
    r = register(anon)
    for other in ("refresh_token", "media_token"):   # wrong type
        assert anon.get("/courses", headers={"Authorization": f"Bearer {r.json()[other]}"}).status_code == 401
    s = anon.app.state.settings
    expired = auth.create_access_token(r.json()["user"]["id"], 0, s.jwt_secret_key, -1)
    assert anon.get("/courses", headers={"Authorization": f"Bearer {expired}"}).json()["detail"] == "token expired"
    forged = auth.create_access_token(r.json()["user"]["id"], 0, "x" * 40, 5)
    assert anon.get("/courses", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
    assert anon.get("/courses", headers=bearer(r)).status_code == 200


def test_the_media_token_only_opens_media_reads(anon):
    r = register(anon)
    media = {"media_token": r.json()["media_token"]}
    assert anon.get("/courses", params=media).status_code == 401                   # not a bearer token anywhere else
    assert anon.get("/units/999999/image", params=media).status_code == 404        # authenticated, just missing
    assert anon.get("/sources/999999/file", params=media).status_code == 404
    assert anon.get("/sources/999999/file").status_code == 401
    access = {"media_token": r.json()["access_token"]}                             # other token types do not open media
    assert anon.get("/sources/999999/file", params=access).status_code == 401
    other = {"media_token": register(anon, "bobby").json()["media_token"]}
    cid = anon.post("/courses", json={"name": "c"}, headers=bearer(r)).json()["id"]
    with anon.app.state.pool.connection() as db:
        sid = db.execute("INSERT INTO sources (course_id, kind, filename, path, sha256, bytes)"
                         " VALUES (%s, 'pdf', 'a.pdf', 'x', 'h', 1) RETURNING id", (cid,)).fetchone()["id"]
    assert anon.get(f"/sources/{sid}/file", params=media).json() == {"detail": "file not found"}   # owner gets past
    assert anon.get(f"/sources/{sid}/file", params=other).json() == {"detail": "source not found"}   # another user does not
    assert anon.delete(f"/courses/{cid}/chat", params=media).status_code == 401      # writes never take a media token


def test_refresh_rotates_and_logout_revokes_every_session(anon):
    first = register(anon)
    old_refresh = first.json()["refresh_token"]
    assert anon.post("/auth/refresh").status_code == 422                    # the tab sends its token in the body
    r = anon.post("/auth/refresh", json={"refresh_token": old_refresh})
    assert r.status_code == 200 and anon.get("/courses", headers=bearer(r)).status_code == 200
    assert r.json()["refresh_token"] and r.json()["user"]["id"] == first.json()["user"]["id"]
    junk = anon.post("/auth/refresh", json={"refresh_token": "junk"})
    assert junk.status_code == 401 and junk.json()["detail"] == "invalid token"
    access = anon.post("/auth/refresh", json={"refresh_token": first.json()["access_token"]})
    assert access.status_code == 401                                         # an access token cannot renew
    assert anon.post("/auth/logout", json={"refresh_token": r.json()["refresh_token"]}).json() == {"ok": True}
    gone = anon.post("/auth/refresh", json={"refresh_token": old_refresh})  # every copy is revoked
    assert gone.status_code == 401 and gone.json()["detail"] == "session revoked"
    revoked = anon.get("/courses", headers=bearer(first))                  # and so is an unexpired access token
    assert revoked.status_code == 401 and revoked.json()["detail"] == "session revoked"
    media = anon.get("/units/999999/image", params={"media_token": first.json()["media_token"]})
    assert media.status_code == 401 and media.json()["detail"] == "session revoked"
    assert anon.post("/auth/logout", json={"refresh_token": "junk"}).json() == {"ok": True}


def test_two_tabs_of_one_browser_stay_signed_in_to_two_accounts(anon):
    """One client stands for one browser: its two tabs hold two accounts, and neither renewal changes the other."""
    alice, bob = register(anon, "alice").json(), register(anon, "bobby").json()
    for _ in range(2):
        alice = anon.post("/auth/refresh", json={"refresh_token": alice["refresh_token"]}).json()
        bob = anon.post("/auth/refresh", json={"refresh_token": bob["refresh_token"]}).json()
        assert anon.get("/auth/me", headers={"Authorization": f"Bearer {alice['access_token']}"}).json()["username"] == "alice"
        assert anon.get("/auth/me", headers={"Authorization": f"Bearer {bob['access_token']}"}).json()["username"] == "bobby"
    anon.post("/auth/logout", json={"refresh_token": bob["refresh_token"]})   # Bob signing out leaves Alice's tab alone
    assert anon.post("/auth/refresh", json={"refresh_token": alice["refresh_token"]}).status_code == 200
    assert anon.post("/auth/refresh", json={"refresh_token": bob["refresh_token"]}).status_code == 401


def test_a_user_cannot_touch_another_users_learner_data(anon):
    a, b = register(anon, "alice"), register(anon, "bobby")
    sa, sb = a.json()["user"]["student_id"], b.json()["user"]["student_id"]
    hb = bearer(b)
    assert anon.get("/students", headers=hb).json() == [anon.get("/students/me", headers=hb).json()]
    assert anon.patch(f"/students/{sa}", json={"goals": "x"}, headers=hb).status_code == 404
    assert anon.patch(f"/students/{sb}", json={"goals": "mine"}, headers=hb).json()["goals"] == "mine"
    cid = anon.post("/courses", json={"name": "c"}, headers=hb).json()["id"]
    assert anon.get(f"/students/{sa}/dashboard", params={"course_id": cid}, headers=hb).status_code == 404
    assert anon.get(f"/students/{sa}/flashcards", params={"course_id": cid}, headers=hb).status_code == 404
    assert anon.post(f"/students/{sa}/intake", json={"course_id": cid, "self_ratings": {}}, headers=hb).status_code == 404
    assert anon.post("/assessments", json={"student_id": sa, "course_id": cid, "kind": "quiz", "n": 1},
                     headers=hb).status_code == 404
    assert anon.post("/chat", json={"course_id": cid, "message": "hi", "student_id": sa}, headers=hb).status_code == 404
    assert anon.get(f"/courses/{cid}/graph", params={"student_id": sa}, headers=hb).status_code == 404


def test_courses_belong_to_their_creator(anon, conn):
    ha, hb = bearer(register(anon, "alice")), bearer(register(anon, "bobby"))
    sb = anon.get("/students/me", headers=hb).json()["id"]
    cid = anon.post("/courses", json={"name": "Alice's"}, headers=ha).json()["id"]
    assert [c["id"] for c in anon.get("/courses", headers=ha).json()] == [cid]
    assert anon.get("/courses", headers=hb).json() == []
    for method, path, kw in [
        ("get", f"/courses/{cid}", {}), ("patch", f"/courses/{cid}", {"json": {"name": "mine"}}),
        ("delete", f"/courses/{cid}", {}), ("post", f"/courses/{cid}/archive", {}),
        ("get", f"/courses/{cid}/taxonomy", {}), ("get", f"/courses/{cid}/graph", {}),
        ("post", f"/courses/{cid}/rebuild-taxonomy", {}),
        ("post", f"/courses/{cid}/sources", {"files": {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}}),
        ("post", "/chat", {"json": {"course_id": cid, "message": "hi"}}),
        ("post", "/assessments", {"json": {"student_id": sb, "course_id": cid, "kind": "quiz", "n": 1}}),
        ("get", f"/students/{sb}/dashboard", {"params": {"course_id": cid}}),
        ("get", f"/students/{sb}/flashcards", {"params": {"course_id": cid}}),
        ("post", f"/students/{sb}/intake", {"json": {"course_id": cid, "self_ratings": {}}}),
    ]:
        r = getattr(anon, method)(path, headers=hb, **kw)
        assert r.status_code == 404, (method, path, r.status_code, r.text)
    assert anon.get(f"/courses/{cid}", headers=ha).json()["name"] == "Alice's"   # untouched
    # sources, units and jobs of another user's course are as missing as nonexistent ones
    src = conn.execute("INSERT INTO sources (course_id, kind, filename, path, sha256, bytes)"
                       " VALUES (%s, 'pdf', 'a.pdf', 'x', 'h', 1)"
                       " RETURNING id", (cid,)).fetchone()["id"]
    conn.commit()
    assert anon.get(f"/sources/{src}/file", headers=hb).json() == {"detail": "source not found"}
    assert anon.get("/sources/999999/file", headers=hb).json() == {"detail": "source not found"}
    assert anon.get(f"/sources/{src}/file", headers=ha).json() == {"detail": "file not found"}   # owner gets past the check


def test_first_account_inherits_courses_made_before_accounts(anon, conn):
    legacy = conn.execute("INSERT INTO courses (name) VALUES ('old') RETURNING id").fetchone()["id"]
    conn.commit()
    first = register(anon, "first")
    assert [c["id"] for c in anon.get("/courses", headers=bearer(first)).json()] == [legacy]
    second = register(anon, "second")
    assert anon.get("/courses", headers=bearer(second)).json() == []


def test_workspace_preferences_are_kept_with_the_account(anon):
    a, b = register(anon, "alice"), register(anon, "bobby")
    ha, hb = bearer(a), bearer(b)
    assert a.json()["user"]["course_id"] is None and a.json()["user"]["voice_language"] == "auto"
    mine = anon.post("/courses", json={"name": "c"}, headers=ha).json()["id"]
    theirs = anon.post("/courses", json={"name": "d"}, headers=hb).json()["id"]
    me = anon.patch("/auth/me", json={"course_id": mine, "voice_language": "hi"}, headers=ha).json()
    assert me["course_id"] == mine and me["voice_language"] == "hi"
    assert anon.get("/auth/me", headers=ha).json() == me                      # another device sees the same choice
    login = anon.post("/auth/login", json={"username": "alice", "password": PASSWORD})
    assert login.json()["user"] == me  # a new login restores the saved workspace
    assert anon.patch("/auth/me", json={"voice_language": "en"}, headers=ha).json()["course_id"] == mine   # left out = unchanged
    assert anon.patch("/auth/me", json={"course_id": theirs}, headers=ha).status_code == 404
    assert anon.patch("/auth/me", json={"voice_language": "fr"}, headers=ha).status_code == 422
    assert anon.get(f"/courses/{theirs}/chat", headers=ha).status_code == 404   # nor another user's conversation
    assert anon.delete(f"/courses/{mine}", headers=ha).status_code == 204
    assert anon.get("/auth/me", headers=ha).json()["course_id"] is None          # a deleted course clears the choice
    assert anon.patch("/auth/me", json={"course_id": None}, headers=hb).json()["course_id"] is None
