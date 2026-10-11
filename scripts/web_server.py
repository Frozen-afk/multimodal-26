"""Serve the built SPA and stream /api traffic to the loopback backend.

TLS is terminated by the configured external HTTPS proxy/tunnel. No Vite preview process is required.
"""

import os
import re
from contextlib import asynccontextmanager
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[1]
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
               "transfer-encoding", "upgrade"}
FORWARDED_HEADERS = {"forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "cf-connecting-ip"}


def create_app(dist=None, api_url=None, transport=None, allowed_hosts=None):
    dist = Path(dist or ROOT / "frontend/dist").resolve()
    api_url = (api_url or os.environ.get("API_URL", "http://127.0.0.1:18080")).rstrip("/")
    hosts = allowed_hosts or ["localhost", "127.0.0.1", "[::1]"] + [
        h.strip() for h in (os.environ.get("WEB_ALLOWED_HOSTS", "") + "," +
                           os.environ.get("__VITE_ADDITIONAL_SERVER_ALLOWED_HOSTS", "")).split(",") if h.strip()]

    @asynccontextmanager
    async def lifespan(app):
        if not (dist / "index.html").is_file():
            raise RuntimeError("frontend build is missing; run npm run build first")
        # One client serves every browser: it must never keep a cookie, or it would hand the last user's session
        # to the next request that arrives without one.
        no_cookies = CookieJar(DefaultCookiePolicy(allowed_domains=[]))
        async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(900, connect=10, pool=10),
                                     follow_redirects=False, trust_env=False, cookies=no_cookies) as client:
            app.state.upstream = client
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    @app.api_route("/api/{path:path}", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def proxy(path: str, request: Request):
        # Construct from a fixed base; a client-supplied absolute path cannot change the upstream host.
        url = httpx.URL(api_url + "/" + path.lstrip("/")).copy_with(query=request.url.query.encode())
        blocked = HOP_HEADERS | FORWARDED_HEADERS | {"host"} | set(request.headers.get("connection", "").lower().split(","))
        headers = [(k, v) for k, v in request.headers.raw if k.decode().lower().strip() not in blocked]
        outbound = request.app.state.upstream.build_request(request.method, url, headers=headers,
                                                           content=request.stream())
        try:
            upstream = await request.app.state.upstream.send(outbound, stream=True)
        except httpx.TimeoutException:
            return JSONResponse({"detail": "The API did not respond in time."}, status_code=504)
        except httpx.RequestError:
            return JSONResponse({"detail": "The API is unavailable."}, status_code=502)
        response = StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code,
                                     background=BackgroundTask(upstream.aclose))
        blocked = HOP_HEADERS | set(upstream.headers.get("connection", "").lower().split(","))
        raw = []
        for key, value in upstream.headers.raw:
            if key.decode().lower().strip() in blocked:
                continue
            if key.lower() == b"set-cookie":
                value = re.sub(rb"(?i)(;\s*path=)/auth(?=;|$)", rb"\1/api/auth", value)
            elif key.lower() == b"location":
                # FastAPI slash redirects use an absolute upstream URL. Keep them on the browser's origin.
                location = value.decode()
                if location.startswith(api_url + "/"):
                    value = ("/api/" + location[len(api_url)+1:]).encode()
            raw.append((key, value))
        response.raw_headers = raw
        return response

    @app.get("/{path:path}")
    @app.head("/{path:path}")
    async def static(path: str, request: Request):
        target = (dist / path).resolve()
        if not target.is_relative_to(dist):
            raise HTTPException(404)
        if target.is_file():
            return FileResponse(target, headers={"Cache-Control": "public, max-age=31536000, immutable"
                                                if path.startswith("assets/") else "no-cache"})
        if path.startswith(("api/", "assets/")) or Path(path).suffix:
            raise HTTPException(404)
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
