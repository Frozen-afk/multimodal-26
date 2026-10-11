"""Authentication: registration, login, JWT tokens and password hashing.

Users register with username + password + display_name. A linked student row
is created automatically (1:1). Access tokens (short-lived, in Authorization
header) protect every route; refresh tokens (long-lived) let the client silently
renew without re-entering credentials. No cookie is set: each browser tab keeps
its own refresh token, so two tabs can be signed in to two accounts. Media tokens
open only the read-only media URLs (<img>, <video>, pdf.js and downloads cannot
send a header). All carry the user's token_version, checked on every request, so
logout revokes every session of that user at once.
"""

import re
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
import psycopg
from fastapi import HTTPException, Request


USERNAME_RE = re.compile(r"^[a-zA-Z0-9_]{3,50}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72          # bcrypt ignores everything past 72 bytes
DEFAULT_JWT_SECRET = "change-me-in-production-use-a-long-random-string"
MIN_JWT_SECRET_LENGTH = 32


class AuthError(Exception):
    """Bad credentials or token (401)."""


class UsernameTaken(Exception):
    """Registration with an existing username (409)."""


class TooManyAttempts(Exception):
    """Login rate limit hit (429)."""

    def __init__(self, retry_after: int):
        super().__init__("too many failed login attempts; try again later")
        self.retry_after = retry_after


# --- Password hashing --------------------------------------------------------

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


def password_problem(password: str) -> str | None:
    """Why the password is unacceptable, or None."""
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"password must be at least {MIN_PASSWORD_LENGTH} characters"
    if len(password.encode()) > MAX_PASSWORD_BYTES:
        return f"password must be at most {MAX_PASSWORD_BYTES} bytes"
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        return "password must contain at least one letter and one digit"
    return None


# Compared against when the username does not exist, so a miss costs as much as a wrong password (no timing oracle).
_DUMMY_HASH = hash_password("dummy-password-for-timing-0")


# --- JWT tokens ---------------------------------------------------------------

def create_access_token(user_id: int, token_version: int, secret: str, expires_minutes: int = 30) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": str(user_id), "type": "access", "ver": token_version, "iat": now,
         "exp": now + timedelta(minutes=expires_minutes)},
        secret, algorithm="HS256",
    )


def create_refresh_token(user_id: int, token_version: int, secret: str, expires_days: int = 7) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": str(user_id), "type": "refresh", "ver": token_version, "iat": now,
         "exp": now + timedelta(days=expires_days)},
        secret, algorithm="HS256",
    )


def create_media_token(user_id: int, token_version: int, secret: str, expires_hours: int = 24) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": str(user_id), "type": "media", "ver": token_version, "iat": now,
         "exp": now + timedelta(hours=expires_hours)},
        secret, algorithm="HS256",
    )


def decode_token(token: str, secret: str, expected_type: str | None = None) -> dict:
    """Decode and validate a JWT. Raises AuthError on any problem."""
    try:
        payload = jwt.decode(token, secret, algorithms=["HS256"], options={"require": ["sub", "type", "exp"]})
    except jwt.ExpiredSignatureError:
        raise AuthError("token expired")
    except jwt.InvalidTokenError:
        raise AuthError("invalid token")
    if expected_type is not None and payload.get("type") != expected_type:
        raise AuthError("invalid token type")
    try:
        payload["sub"] = int(payload["sub"])
    except (TypeError, ValueError):
        raise AuthError("invalid token")
    return payload


# --- Login rate limiting ------------------------------------------------------

class LoginLimiter:
    """Failed logins per key in a sliding window (in-process; one per app)."""

    def __init__(self, max_failures: int = 10, window_seconds: int = 900):
        self.max_failures, self.window = max_failures, window_seconds
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._fails[key]
        while q and q[0] <= now - self.window:
            q.popleft()
        return q

    def check(self, *keys: str) -> None:
        now = time.monotonic()
        with self._lock:
            for key in keys:
                q = self._prune(key, now)
                if len(q) >= self.max_failures:
                    raise TooManyAttempts(int(q[0] + self.window - now) + 1)

    def fail(self, *keys: str) -> None:
        now = time.monotonic()
        with self._lock:
            for key in keys:
                self._prune(key, now).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


# --- User operations ----------------------------------------------------------

_USER_COLUMNS = ("u.id, u.username, u.display_name, u.token_version, u.active_course_id, u.voice_language,"
                 " s.id AS student_id")


def register_user(conn: psycopg.Connection, username: str, password: str, display_name: str) -> dict:
    """Create a user and a linked student row. Returns the user dict with student_id."""
    existing = conn.execute("SELECT 1 FROM users WHERE lower(username) = lower(%s)", (username,)).fetchone()
    if existing:
        raise UsernameTaken("username is already taken")
    try:
        with conn.transaction():
            user = conn.execute(
                "INSERT INTO users (username, password_hash, display_name) VALUES (%s, %s, %s)"
                " RETURNING id, username, display_name, token_version, active_course_id, voice_language",
                (username, hash_password(password), display_name.strip() or username),
            ).fetchone()
    except psycopg.errors.UniqueViolation:   # a concurrent registration won the race
        raise UsernameTaken("username is already taken")
    student = conn.execute(
        "INSERT INTO students (name, goals, exam_date, language, user_id) VALUES (%s, '', NULL, 'en', %s) RETURNING id",
        (user["display_name"], user["id"]),
    ).fetchone()
    # The first account on an install inherits the courses made before accounts existed (migration 0011).
    conn.execute("UPDATE courses SET owner_user_id = %s WHERE owner_user_id IS NULL"
                 " AND (SELECT count(*) FROM users) = 1", (user["id"],))
    return {**user, "student_id": student["id"]}


def authenticate_user(conn: psycopg.Connection, username: str, password: str) -> dict:
    """Verify credentials. Returns user dict with student_id or raises AuthError."""
    row = conn.execute(
        f"SELECT {_USER_COLUMNS}, u.password_hash FROM users u LEFT JOIN students s ON s.user_id = u.id "
        "WHERE lower(u.username) = lower(%s)", (username,),
    ).fetchone()
    too_long = len(password.encode()) > MAX_PASSWORD_BYTES   # registration never accepts these
    ok = verify_password(password.encode()[:MAX_PASSWORD_BYTES].decode(errors="ignore"),
                         row["password_hash"] if row else _DUMMY_HASH)
    if row is None or too_long or not ok:
        raise AuthError("invalid username or password")
    return {k: v for k, v in row.items() if k != "password_hash"}


def get_user_by_id(conn: psycopg.Connection, user_id: int) -> dict:
    """Fetch a user with student_id. Raises AuthError if not found."""
    row = conn.execute(
        f"SELECT {_USER_COLUMNS} FROM users u LEFT JOIN students s ON s.user_id = u.id WHERE u.id = %s", (user_id,),
    ).fetchone()
    if row is None:
        raise AuthError("user not found")
    return row


# Resources addressed by id in the path, and the query giving the owner of the course each belongs to.
OWNED_PATHS: list[tuple[re.Pattern, str, str]] = [
    (re.compile(r"^/courses/(\d+)(?:/|$)"), "course not found", "SELECT owner_user_id FROM courses WHERE id = %s"),
    (re.compile(r"^/sources/(\d+)(?:/|$)"), "source not found",
     "SELECT c.owner_user_id FROM sources s JOIN courses c ON c.id = s.course_id WHERE s.id = %s"),
    (re.compile(r"^/units/(\d+)(?:/|$)"), "unit not found",
     "SELECT c.owner_user_id FROM content_units u JOIN courses c ON c.id = u.course_id WHERE u.id = %s"),
    (re.compile(r"^/jobs/(\d+)(?:/|$)"), "job not found",
     "SELECT c.owner_user_id FROM jobs j JOIN courses c ON c.id = j.course_id WHERE j.id = %s"),
    (re.compile(r"^/voice/transcriptions/(\d+)(?:/|$)"), "transcription not found",
     "SELECT s.user_id AS owner_user_id FROM voice_transcriptions v JOIN students s ON s.id = v.student_id"
     " WHERE v.id = %s"),
    (re.compile(r"^/evaluation/sessions/(\d+)(?:/|$)"), "evaluation session not found",
     "SELECT user_id AS owner_user_id FROM evaluation_sessions WHERE id = %s"),
    (re.compile(r"^/evaluation/reports/(\d+)(?:/|$)"), "evaluation report not found",
     "SELECT s.user_id AS owner_user_id FROM evaluation_reports r JOIN evaluation_sessions s ON s.id = r.session_id"
     " WHERE r.id = %s"),
]


def path_access(pool, path: str, user_id: int) -> str | None:
    """None when the user may address the resource in `path` (or the path names none); else the 404 detail.
    Another user's resource and a missing one answer the same, so ids reveal nothing."""
    for pattern, missing, query in OWNED_PATHS:
        if m := pattern.match(path):
            with pool.connection() as conn:
                row = conn.execute(query, (int(m.group(1)),)).fetchone()
            return None if row is not None and row["owner_user_id"] == user_id else missing
    return None


def owns_course(conn: psycopg.Connection, user_id: int, course_id: int) -> bool:
    row = conn.execute("SELECT owner_user_id FROM courses WHERE id = %s", (course_id,)).fetchone()
    return row is not None and row["owner_user_id"] == user_id


def token_version(pool, user_id: int) -> int | None:
    """The user's current token_version; None when the user no longer exists."""
    with pool.connection() as conn:
        row = conn.execute("SELECT token_version FROM users WHERE id = %s", (user_id,)).fetchone()
    return row["token_version"] if row else None


def revoke_sessions(conn: psycopg.Connection, user_id: int) -> None:
    """Invalidate every refresh token issued to the user so far."""
    conn.execute("UPDATE users SET token_version = token_version + 1 WHERE id = %s", (user_id,))


def current_user_id(request: Request) -> int:
    """The user the auth middleware authenticated for this request."""
    user_id = getattr(request.state, "user_id", None)
    if user_id is None:
        raise HTTPException(401, "not authenticated")
    return user_id


def get_current_user(request: Request) -> dict:
    """The authenticated user's row (the middleware already validated the access token)."""
    with request.app.state.pool.connection() as conn:
        try:
            return get_user_by_id(conn, current_user_id(request))
        except AuthError as e:
            raise HTTPException(401, str(e))


def current_student_id(conn: psycopg.Connection, request: Request) -> int:
    """The authenticated user's student profile; created if a legacy user has none."""
    user_id = current_user_id(request)
    row = conn.execute("SELECT id FROM students WHERE user_id = %s", (user_id,)).fetchone()
    if row:
        return row["id"]
    user = conn.execute("SELECT display_name FROM users WHERE id = %s", (user_id,)).fetchone()
    if user is None:
        raise HTTPException(401, "user not found")
    return conn.execute(
        "INSERT INTO students (name, user_id) VALUES (%s, %s) RETURNING id",
        (user["display_name"], user_id),
    ).fetchone()["id"]
