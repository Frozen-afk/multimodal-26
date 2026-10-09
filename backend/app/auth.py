"""Authentication: registration, login, JWT tokens and password hashing.

Users register with username + password + display_name. A linked student row
is created automatically (1:1). Access tokens (short-lived, in Authorization
header) protect every route; refresh tokens (long-lived, httpOnly cookie) let
the client silently renew without re-entering credentials.
"""

import re
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
import psycopg
from fastapi import HTTPException, Request


USERNAME_RE = re.compile(r"^[a-zA-Z0-9_]{3,50}$")
MIN_PASSWORD_LENGTH = 8


class AuthError(Exception):
    """Bad credentials or token (401)."""


class UsernameTaken(Exception):
    """Registration with an existing username (409)."""


# --- Password hashing --------------------------------------------------------

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


# --- JWT tokens ---------------------------------------------------------------

def create_access_token(user_id: int, secret: str, expires_minutes: int = 30) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": str(user_id), "type": "access", "iat": now, "exp": now + timedelta(minutes=expires_minutes)},
        secret, algorithm="HS256",
    )


def create_refresh_token(user_id: int, secret: str, expires_days: int = 7) -> str:
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": str(user_id), "type": "refresh", "iat": now, "exp": now + timedelta(days=expires_days)},
        secret, algorithm="HS256",
    )


def decode_token(token: str, secret: str) -> dict:
    """Decode and validate a JWT. Raises AuthError on any problem."""
    try:
        return jwt.decode(token, secret, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise AuthError("token expired")
    except jwt.InvalidTokenError as e:
        raise AuthError(f"invalid token: {e}")


# --- User operations ----------------------------------------------------------

def register_user(conn: psycopg.Connection, username: str, password: str, display_name: str) -> dict:
    """Create a user and a linked student row. Returns the user dict with student_id."""
    existing = conn.execute("SELECT 1 FROM users WHERE lower(username) = lower(%s)", (username,)).fetchone()
    if existing:
        raise UsernameTaken(f"username '{username}' is already taken")
    user = conn.execute(
        "INSERT INTO users (username, password_hash, display_name) VALUES (%s, %s, %s) RETURNING *",
        (username, hash_password(password), display_name.strip() or username),
    ).fetchone()
    student = conn.execute(
        "INSERT INTO students (name, goals, exam_date, language, user_id) VALUES (%s, '', NULL, 'en', %s) RETURNING id",
        (user["display_name"], user["id"]),
    ).fetchone()
    return {**user, "student_id": student["id"]}


def authenticate_user(conn: psycopg.Connection, username: str, password: str) -> dict:
    """Verify credentials. Returns user dict with student_id or raises AuthError."""
    row = conn.execute(
        "SELECT u.*, s.id AS student_id FROM users u LEFT JOIN students s ON s.user_id = u.id "
        "WHERE lower(u.username) = lower(%s)", (username,),
    ).fetchone()
    if row is None or not verify_password(password, row["password_hash"]):
        raise AuthError("invalid username or password")
    return row


def get_user_by_id(conn: psycopg.Connection, user_id: int) -> dict:
    """Fetch a user with student_id. Raises AuthError if not found."""
    row = conn.execute(
        "SELECT u.id, u.username, u.display_name, s.id AS student_id FROM users u "
        "LEFT JOIN students s ON s.user_id = u.id WHERE u.id = %s", (user_id,),
    ).fetchone()
    if row is None:
        raise AuthError("user not found")
    return row


def get_current_user(request: Request) -> dict:
    """FastAPI dependency: extract and validate the Bearer token, return user dict."""
    authorization = request.headers.get("authorization", "")
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing authorization header")
    token = authorization[7:]
    try:
        payload = decode_token(token, request.app.state.settings.jwt_secret_key)
    except AuthError as e:
        raise HTTPException(401, str(e))
    if payload.get("type") != "access":
        raise HTTPException(401, "invalid token type")
    with request.app.state.pool.connection() as conn:
        try:
            return get_user_by_id(conn, int(payload["sub"]))
        except AuthError as e:
            raise HTTPException(401, str(e))
