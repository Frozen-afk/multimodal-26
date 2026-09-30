"""FastAPI app. Routes listed in SPEC.md §11. Thin: validate, call module, return.

S1A: liveness and readiness only. `/health` says the process is up; `/ready`
says the database answers and every migration is applied with intact checksums.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import db
from app.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        s = settings or Settings()
        db.migrate(s.database_url)
        app.state.pool = db.open_pool(s.database_url)
        try:
            yield
        finally:
            db.close_pool()

    app = FastAPI(title="Track D Study Companion", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    # Sync route: FastAPI runs it in a threadpool, so the blocking query does not stall the loop.
    @app.get("/ready")
    def ready(request: Request):
        try:
            with request.app.state.pool.connection(timeout=2) as conn:
                current = db.migrations_current(conn)
        except Exception as e:  # noqa: BLE001 - readiness probe: any failure means not ready
            return JSONResponse({"status": "unavailable", "detail": f"database: {type(e).__name__}"}, status_code=503)
        if not current:
            return JSONResponse({"status": "unavailable", "detail": "migrations not current"}, status_code=503)
        return {"status": "ready"}

    return app


app = create_app()
