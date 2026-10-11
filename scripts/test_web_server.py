import httpx
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient
from web_server import create_app


@pytest.fixture
def dist(tmp_path):
    (tmp_path / "index.html").write_text("<html>Study Companion</html>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/app-a1.js").write_text("console.log('test')")
    return tmp_path


def test_spa_navigation_missing_assets_and_host_boundary(dist):
    app = create_app(dist, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        assert client.get("/courses/7").status_code == 200
        assert client.get("/courses/7").headers["cache-control"] == "no-cache"
        asset = client.get("/assets/app-a1.js")
        assert "immutable" in asset.headers["cache-control"]
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/%2e%2e/secret.txt").status_code == 404
        assert client.get("/", headers={"Host": "unexpected.example"}).status_code == 400


def test_proxy_preserves_auth_cookies_uploads_and_range_responses(dist):
    upstream = FastAPI()

    @upstream.post("/auth/login")
    async def login(response: Response):
        response.set_cookie("refresh_token", "test-refresh", path="/auth", httponly=True, secure=True)
        response.set_cookie("access_token", "test-access", path="/", httponly=True, secure=True)
        return {"ok": True}

    @upstream.post("/auth/refresh")
    async def refresh(request: Request):
        return {"refresh": request.cookies.get("refresh_token")}

    @upstream.post("/upload")
    async def upload(request: Request):
        assert "x-forwarded-for" not in request.headers and "x-forwarded-proto" not in request.headers
        return {"bytes": len(await request.body()), "auth": request.headers.get("authorization")}

    @upstream.get("/file")
    async def file(request: Request):
        assert request.headers["range"] == "bytes=0-2"
        return Response(b"PDF", status_code=206, headers={"Content-Range": "bytes 0-2/10"}, media_type="application/pdf")

    app = create_app(dist, transport=httpx.ASGITransport(app=upstream), allowed_hosts=["testserver"])
    with TestClient(app, base_url="https://testserver") as client:
        response = client.post("/api/auth/login")
        cookies = response.headers.get_list("set-cookie")
        assert len(cookies) == 2 and "Path=/api/auth" in cookies[0] and "Secure" in cookies[0]
        assert client.post("/api/auth/refresh").json()["refresh"] == "test-refresh"
        response = client.post("/api/upload", content=b"x" * 100_000,
                               headers={"Authorization": "Bearer test", "X-Forwarded-For": "spoofed-client",
                                        "X-Forwarded-Proto": "https"})
        assert response.json() == {"bytes": 100_000, "auth": "Bearer test"}
        response = client.get("/api/file", headers={"Range": "bytes=0-2"})
        assert response.status_code == 206 and response.content == b"PDF"
        assert response.headers["content-range"] == "bytes 0-2/10"


@pytest.mark.parametrize("error,status", [(httpx.ConnectError("offline"), 502), (httpx.ReadTimeout("slow"), 504)])
def test_unavailable_upstream_returns_retryable_error(dist, error, status):
    def fail(request):
        raise error
    app = create_app(dist, transport=httpx.MockTransport(fail), allowed_hosts=["testserver"])
    with TestClient(app) as client:
        response = client.get("/api/ready")
        assert response.status_code == status and "detail" in response.json()


def test_proxy_never_shares_one_browsers_cookies_with_another(dist):
    upstream = FastAPI()

    @upstream.post("/auth/login")
    async def login(response: Response):
        response.set_cookie("refresh_token", "alice-refresh", path="/auth", httponly=True)
        response.set_cookie("access_token", "alice-access", path="/", httponly=True)
        return {"ok": True}

    @upstream.post("/auth/refresh")
    async def refresh(request: Request):
        return {"refresh": request.cookies.get("refresh_token"), "access": request.cookies.get("access_token")}

    app = create_app(dist, transport=httpx.ASGITransport(app=upstream), allowed_hosts=["testserver"])
    with TestClient(app) as alice, TestClient(app) as bob:
        alice.post("/api/auth/login")
        assert alice.post("/api/auth/refresh").json()["refresh"] == "alice-refresh"
        # Bob's browser has no cookies: the gateway must not fill in the last user's.
        assert bob.post("/api/auth/refresh").json() == {"refresh": None, "access": None}
