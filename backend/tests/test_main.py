from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from app.main import create_app


def test_health_and_ready(dsn, make_settings):
    with TestClient(create_app(make_settings(database_url=dsn))) as client:
        assert client.get("/health").json() == {"status": "ok"}
        r = client.get("/ready")
        assert r.status_code == 200 and r.json() == {"status": "ready"}


def test_ready_503_when_migrations_not_current(dsn, make_settings, conn):
    with TestClient(create_app(make_settings(database_url=dsn))) as client:
        conn.execute("DELETE FROM schema_migrations")
        conn.commit()
        r = client.get("/ready")
        assert r.status_code == 503 and "migrations" in r.json()["detail"]
        assert client.get("/health").status_code == 200  # liveness is independent of the DB


def test_ready_503_when_database_unreachable(dsn, make_settings):
    with TestClient(create_app(make_settings(database_url=dsn))) as client:
        client.app.state.pool = ConnectionPool("postgresql://tutor@127.0.0.1:1/none", open=False)
        r = client.get("/ready")
        assert r.status_code == 503 and r.json()["status"] == "unavailable"
        assert client.get("/health").status_code == 200


def test_startup_applies_migrations(empty_dsn, make_settings):
    with TestClient(create_app(make_settings(database_url=empty_dsn))) as client:
        assert client.get("/ready").status_code == 200
