"""FastAPI app. Routes listed in SPEC.md §11. Thin: validate, call module, return.

Routes: courses, sources (upload + file), taxonomy (rebuild, read), graph, jobs retry, chat, voice input, units, students
(+ intake, update), assessments, attempts, reports, unit images, dashboard, flashcards, taxonomy review (create a
reviewed candidate version, activate or reject it), live evaluation sessions and their reports (SPEC §12.4), plus
/health and /ready.
`/health` says the process is up; `/ready` says the database answers, every migration is applied
with intact checksums and the embedding model is usable (embedding is needed by ingestion and chat), and lists warnings. Routes are sync functions, so FastAPI runs them in a threadpool.
"""

import logging
import mimetypes
import re
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app import (
    agent_bot,
    auth,
    courses,
    dashboard,
    db,
    devices,
    evaluation,
    flashcards,
    grounding,
    imagegen,
    jobs,
    retrieval,
    sources,
    students,
    taxonomy,
    taxonomy_api,
    taxonomy_review,
    topics,
    tutor,
    visuals,
    voice,
)
from app.assessment import bank, grading, ondemand, report, selection
from app.config import Settings
from app.llm import LLMError, Models
from app.models import (
    AgentFastQARequest,
    AgentFastQAResponse,
    AgentStoryboard,
    AgentStoryboardRequest,
    Answer,
    AssessmentIn,
    AssessmentOut,
    AssessmentSummary,
    AttemptIn,
    ChatTurn,
    Citation,
    ConceptUnitOut,
    CourseOut,
    CourseSummary,
    Dashboard,
    Flashcard,
    Graded,
    GraphOut,
    IntakeIn,
    JobOut,
    Report,
    ReviewIn,
    SourceOut,
    StudentOut,
    StudentUpdate,
    TaxonomyOut,
    TopicsOut,
    VisualOut,
)

log = logging.getLogger("api")
CHAT_LOCK_NAMESPACE = 0x43544841
VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska"}


class CreateCourse(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_]+$")
    password: str = Field(min_length=8, max_length=128)
    confirm_password: str = Field(min_length=1, max_length=128)
    display_name: str = Field(min_length=1, max_length=100, pattern=r"\S")


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    id: int
    username: str
    display_name: str
    student_id: int | None
    course_id: int | None = None
    voice_language: Literal["auto", "en", "hi"] = "auto"


class PreferencesIn(BaseModel):
    course_id: int | None = None
    voice_language: Literal["auto", "en", "hi"] | None = None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int   # seconds
    refresh_token: str
    media_token: str   # ?media_token= on the read-only media URLs
    media_expires_in: int   # seconds
    user: UserOut


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=2048)


class ChatRequest(BaseModel):
    course_id: int
    message: str = Field(min_length=1, max_length=4000)
    scope: dict = {}
    student_id: int | None = None   # must be the caller's own student; omitted = the caller's student
    voice_transcription_id: int | None = None   # provenance: the transcript this message was edited from (SPEC §10.7)
    response_mode: Literal["brief", "deep"] = "brief"


class UploadOut(BaseModel):
    source: SourceOut
    job: JobOut | None
    duplicate: bool


def _job_out(j: dict) -> JobOut:
    return JobOut(**{k: j[k] for k in JobOut.model_fields})


def create_app(settings: Settings | None = None, models_factory: Callable[[Settings, object], Models] | None = None
               ) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        s = settings or Settings()
        db.migrate(s.database_url)
        app.state.pool = db.open_pool(s.database_url)
        app.state.settings = s
        for w in s.warnings():
            log.warning(w)
        if s.ephemeral_jwt_secret:
            log.warning("JWT_SECRET_KEY is not set: using a random per-process secret; sessions end on restart and "
                        "are not shared between workers. Set it in production.")
        for line in devices.describe(s):   # uvicorn configures only its own loggers
            logging.getLogger("uvicorn.error").info(line)
        voice.sweep_tmp(s)
        evaluation.fail_stale(app.state.pool)
        try:
            app.state.models = (models_factory or (lambda st, pool: Models(st, pool)))(s, app.state.pool)
            # recorded as the provider of evaluation reports: injected stand-ins are never "real"
            app.state.eval_provider = "real" if models_factory is None else "fake"
            yield
        finally:
            db.close_pool()

    app = FastAPI(title="Track D Study Companion", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    def _validation(_r, e: RequestValidationError):
        # Without the echoed `input`: a NaN or Infinity in the body cannot be serialised back (that was a 500).
        return JSONResponse({"detail": [{"loc": list(x["loc"]), "msg": x["msg"], "type": x["type"]} for x in e.errors()]},
                            status_code=422)

    @app.exception_handler(courses.CourseNotFound)
    def _course_404(_r, _e):
        return JSONResponse({"detail": "course not found"}, status_code=404)

    @app.exception_handler(jobs.JobNotFound)
    def _job_404(_r, _e):
        return JSONResponse({"detail": "job not found"}, status_code=404)

    @app.exception_handler(sources.UploadError)
    def _upload_error(_r, e: sources.UploadError):
        return JSONResponse({"detail": e.detail}, status_code=e.status)

    @app.exception_handler(voice.VoiceNotFound)
    def _voice_404(_r, _e):
        return JSONResponse({"detail": "transcription not found"}, status_code=404)

    @app.exception_handler(voice.VoiceStateError)
    def _voice_state(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(evaluation.EvaluationError)
    def _evaluation_error(_r, e: evaluation.EvaluationError):
        return JSONResponse({"detail": e.detail}, status_code=e.status)

    @app.exception_handler(LLMError)
    def _llm_error(_r, e):
        return JSONResponse({"detail": f"model backend unavailable: {e}"}, status_code=503)

    @app.exception_handler(retrieval.ThresholdMissing)
    def _threshold(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=503)

    @app.exception_handler(retrieval.RetrievalError)
    def _bad_scope(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(taxonomy_api.TaxonomyNotFound)
    def _taxonomy_404(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(tutor.ChatNotAllowed)
    def _chat_state(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(students.StudentNotFound)
    def _student_404(_r, _e):
        return JSONResponse({"detail": "student not found"}, status_code=404)

    @app.exception_handler(students.IntakeError)
    def _intake(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(selection.SelectionError)
    def _selection(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(selection.AssessmentNotAllowed)
    def _assessment_state(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(grading.AttemptNotFound)
    def _attempt_404(_r, _e):
        return JSONResponse({"detail": "attempt not found"}, status_code=404)

    @app.exception_handler(report.AssessmentNotFound)
    def _assessment_404(_r, _e):
        return JSONResponse({"detail": "assessment not found"}, status_code=404)

    @app.exception_handler(grading.AlreadyAnswered)
    def _answered(_r, _e):
        return JSONResponse({"detail": "this attempt was already answered"}, status_code=409)

    @app.exception_handler(grading.BadResponse)
    def _bad_response(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(grading.GradingError)
    def _grading(_r, e):
        return JSONResponse({"detail": f"grading failed, nothing was recorded: {e}"}, status_code=503)

    @app.exception_handler(dashboard.DashboardError)
    def _dashboard_state(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(taxonomy_review.ReviewError)
    def _review_invalid(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(taxonomy_review.ReviewNotAllowed)
    def _review_state(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(taxonomy.TaxonomyBusy)
    def _taxonomy_busy(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(bank.BankError)
    def _bank(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(auth.AuthError)
    def _auth_error(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=401)

    @app.exception_handler(auth.UsernameTaken)
    def _username_taken(_r, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(auth.TooManyAttempts)
    def _too_many(_r, e: auth.TooManyAttempts):
        return JSONResponse({"detail": str(e)}, status_code=429, headers={"Retry-After": str(e.retry_after)})

    # --- auth middleware: protect every route except the whitelist ------
    PUBLIC_PATHS = frozenset({"/health", "/ready", "/auth/register", "/auth/login", "/auth/refresh", "/auth/logout"})
    # <img>, <video>, the PDF viewer and download links cannot send an Authorization header; these read-only GETs also
    # accept a media token in the query. Nothing else does, so a media token cannot change anything.
    MEDIA_PATH = re.compile(r"^/(sources/\d+/file|units/\d+/image|answers/\d+/visual/image|evaluation/reports/\d+/files/.+)$")

    def _unauthorized(detail: str) -> JSONResponse:
        return JSONResponse({"detail": detail}, status_code=401, headers={"WWW-Authenticate": "Bearer"})

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        path = request.url.path
        if path in PUBLIC_PATHS:
            return await call_next(request)
        authorization = request.headers.get("authorization", "")
        if authorization.startswith("Bearer "):
            token, kind = authorization[7:], "access"
        elif request.method in ("GET", "HEAD") and MEDIA_PATH.match(path) and request.query_params.get("media_token"):
            token, kind = request.query_params["media_token"], "media"
        else:
            return _unauthorized("not authenticated")
        try:
            payload = auth.decode_token(token, request.app.state.settings.jwt_secret_key, kind)
        except auth.AuthError as e:
            return _unauthorized(str(e))
        version = await run_in_threadpool(auth.token_version, request.app.state.pool, payload["sub"])
        if version is None or payload.get("ver") != version:   # signed out everywhere, or the user is gone
            return _unauthorized("session revoked")
        if missing := await run_in_threadpool(auth.path_access, request.app.state.pool, path, payload["sub"]):
            return JSONResponse({"detail": missing}, status_code=404)
        request.state.user_id = payload["sub"]
        return await call_next(request)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        if request.url.path.startswith("/auth/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # --- auth helpers ---------------------------------------------------
    def _limiters(request: Request) -> tuple[auth.LoginLimiter, auth.LoginLimiter]:
        st = request.app.state
        if not hasattr(st, "login_limiter"):
            s = st.settings
            st.login_limiter = auth.LoginLimiter(s.login_max_failures, s.login_window_seconds)
            # one address may hold many accounts (or sit behind a proxy): a looser per-address bound
            st.address_limiter = auth.LoginLimiter(s.login_max_failures * 5, s.login_window_seconds)
        return st.login_limiter, st.address_limiter

    def _client(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def _user_out(u: dict) -> UserOut:
        return UserOut(id=u["id"], username=u["username"], display_name=u["display_name"], student_id=u.get("student_id"),
                       course_id=u.get("active_course_id"), voice_language=u.get("voice_language") or "auto")

    def _auth_response(user: dict, s: Settings) -> AuthResponse:
        ver = user["token_version"]
        return AuthResponse(
            access_token=auth.create_access_token(user["id"], ver, s.jwt_secret_key, s.jwt_access_token_expire_minutes),
            expires_in=s.jwt_access_token_expire_minutes * 60,
            refresh_token=auth.create_refresh_token(user["id"], ver, s.jwt_secret_key, s.jwt_refresh_token_expire_days),
            media_token=auth.create_media_token(user["id"], ver, s.jwt_secret_key, s.media_token_expire_hours),
            media_expires_in=s.media_token_expire_hours * 3600,
            user=_user_out(user))

    # --- auth routes ----------------------------------------------------
    @app.post("/auth/register", status_code=201)
    def auth_register(body: RegisterRequest, request: Request) -> AuthResponse:
        if body.password != body.confirm_password:
            raise HTTPException(422, "passwords do not match")
        if problem := auth.password_problem(body.password):
            raise HTTPException(422, problem)
        if body.password.lower() == body.username.lower():
            raise HTTPException(422, "password must not be the username")
        _, by_address = _limiters(request)
        key = f"register:{_client(request)}"
        by_address.check(key)
        by_address.fail(key)   # every registration counts: bounds account creation per address
        with request.app.state.pool.connection() as conn:
            user = auth.register_user(conn, body.username, body.password, body.display_name)
        return _auth_response(user, request.app.state.settings)

    @app.post("/auth/login")
    def auth_login(body: LoginRequest, request: Request) -> AuthResponse:
        by_user, by_address = _limiters(request)
        user_key, address_key = f"user:{body.username.lower()}", f"addr:{_client(request)}"
        by_user.check(user_key)
        by_address.check(address_key)
        with request.app.state.pool.connection() as conn:
            try:
                user = auth.authenticate_user(conn, body.username, body.password)
            except auth.AuthError:
                by_user.fail(user_key)
                by_address.fail(address_key)
                raise
        by_user.reset(user_key)
        return _auth_response(user, request.app.state.settings)

    @app.post("/auth/refresh")
    def auth_refresh(body: RefreshRequest, request: Request) -> AuthResponse:
        s = request.app.state.settings
        try:
            payload = auth.decode_token(body.refresh_token, s.jwt_secret_key, "refresh")
            with request.app.state.pool.connection() as conn:
                user = auth.get_user_by_id(conn, payload["sub"])
            if payload.get("ver") != user["token_version"]:
                raise auth.AuthError("session revoked")
        except auth.AuthError as e:
            return _unauthorized(str(e))
        return _auth_response(user, s)

    @app.post("/auth/logout")
    def auth_logout(body: RefreshRequest, request: Request) -> dict:
        """Ends every session of the user (all tabs and devices), not only this tab's."""
        s = request.app.state.settings
        try:
            payload = auth.decode_token(body.refresh_token, s.jwt_secret_key, "refresh")
            with request.app.state.pool.connection() as conn:
                auth.revoke_sessions(conn, payload["sub"])
        except auth.AuthError:
            pass   # already invalid: nothing to revoke
        return {"ok": True}

    @app.get("/auth/me")
    def auth_me(request: Request) -> UserOut:
        return _user_out(auth.get_current_user(request))

    @app.patch("/auth/me")
    def update_me(body: PreferencesIn, request: Request) -> UserOut:
        user_id = auth.current_user_id(request)
        with request.app.state.pool.connection() as conn:
            if "course_id" in body.model_fields_set:
                if body.course_id is not None and not auth.owns_course(conn, user_id, body.course_id):
                    raise courses.CourseNotFound(body.course_id)
                conn.execute("UPDATE users SET active_course_id = %s WHERE id = %s", (body.course_id, user_id))
            if body.voice_language is not None:
                conn.execute("UPDATE users SET voice_language = %s WHERE id = %s", (body.voice_language, user_id))
        return _user_out(auth.get_current_user(request))

    def _owns_answer(conn, request: Request, answer_id: int) -> bool:
        return conn.execute("SELECT 1 FROM chat_messages WHERE answer_id = %s AND student_id = %s",
                            (answer_id, auth.current_student_id(conn, request))).fetchone() is not None

    def _own_course(conn, request: Request, course_id: int) -> None:
        """For a course named in a body or query (path ids are checked by the auth middleware)."""
        if not auth.owns_course(conn, auth.current_user_id(request), course_id):
            raise courses.CourseNotFound(course_id)

    def _own_student(conn, request: Request, student_id: int | None) -> int:
        """The caller's student id; another learner's id is reported as missing (no existence oracle)."""
        own = auth.current_student_id(conn, request)
        if student_id is not None and student_id != own:
            raise students.StudentNotFound(student_id)
        return own

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        try:
            with request.app.state.pool.connection(timeout=2) as conn:
                current = db.migrations_current(conn)
        except Exception as e:  # noqa: BLE001 - readiness probe: any failure means not ready
            return JSONResponse({"status": "unavailable", "detail": f"database: {type(e).__name__}"}, status_code=503)
        if not current:
            return JSONResponse({"status": "unavailable", "detail": "migrations not current"}, status_code=503)
        embedding = request.app.state.models.embedding_status()
        body = {"components": {"database": "ok", "embedding": "ok" if embedding is None else f"unavailable: {embedding}"},
                "warnings": request.app.state.settings.warnings()}
        if embedding is not None:
            return JSONResponse({"status": "unavailable", "detail": f"embedding: {embedding}", **body}, status_code=503)
        return {"status": "ready", **body}

    # --- courses ---------------------------------------------------------------
    @app.get("/courses")
    def list_courses(request: Request) -> list[CourseSummary]:
        with request.app.state.pool.connection() as conn:
            return courses.list_courses(conn, auth.current_user_id(request))

    @app.post("/courses", status_code=201)
    def create_course(body: CreateCourse, request: Request) -> CourseOut:
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "Course name cannot be empty")
        with request.app.state.pool.connection() as conn:
            row = courses.create_course(conn, name, auth.current_user_id(request))
            return courses.course_out(conn, row["id"], request.app.state.settings)

    @app.get("/courses/{course_id}")
    def get_course(course_id: int, request: Request) -> CourseOut:
        with request.app.state.pool.connection() as conn:
            return courses.course_out(conn, course_id, request.app.state.settings)

    @app.patch("/courses/{course_id}")
    def rename_course(course_id: int, body: CreateCourse, request: Request) -> CourseOut:
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "Course name cannot be empty")
        with request.app.state.pool.connection() as conn:
            courses.get_course(conn, course_id, lock=True)
            conn.execute("UPDATE courses SET name = %s WHERE id = %s", (name, course_id))
            return courses.course_out(conn, course_id, request.app.state.settings)

    @app.delete("/courses/{course_id}", status_code=204)
    def delete_course(course_id: int, request: Request) -> None:
        st = request.app.state
        with st.pool.connection() as conn:
            try:
                courses.delete_course(conn, course_id)
            except courses.CourseBusy as e:
                raise HTTPException(409, str(e)) from e
        try:
            courses.remove_course_files(st.settings.data_dir, course_id)
        except OSError:
            log.exception("course %s deleted from DB but files could not be removed", course_id)

    @app.post("/courses/{course_id}/archive")
    def archive_course(course_id: int, request: Request) -> CourseOut:
        with request.app.state.pool.connection() as conn:
            try:
                courses.transition(conn, course_id, "archived", "api")
            except (courses.IllegalTransition, courses.StaleTransition) as e:
                raise HTTPException(409, f"course cannot be archived from its current state: {e}") from e
            return courses.course_out(conn, course_id, request.app.state.settings)

    @app.post("/courses/{course_id}/rebuild-taxonomy")
    def rebuild_taxonomy(course_id: int, request: Request) -> JobOut:
        """ready -> updating and queue the next taxonomy version. The active version keeps serving."""
        st = request.app.state
        with st.pool.connection() as conn:
            course = courses.get_course(conn, course_id, lock=True)
            if course["state"] != "ready":
                raise HTTPException(409, f"course is {course['state']}; a rebuild needs a ready course")
            taxonomy.check_thresholds(conn, st.settings, st.models)   # fail now, not after a doomed build
            try:
                _, job = taxonomy.start_build(conn, st.settings, st.models, course_id, "api")
                courses.transition(conn, course_id, "updating", f"rebuild:{job['id']}", from_state="ready",
                                   job_id=job["id"])
            except (taxonomy.TaxonomyBusy, courses.IllegalTransition, courses.StaleTransition) as e:
                raise HTTPException(409, str(e)) from e
            return _job_out(job)

    @app.get("/courses/{course_id}/taxonomy")
    def get_taxonomy(course_id: int, request: Request, version: int | None = None) -> TaxonomyOut:
        with request.app.state.pool.connection() as conn:
            return taxonomy_api.taxonomy_out(conn, course_id, version)

    @app.get("/courses/{course_id}/concepts/{concept_id}/units")
    def get_concept_units(course_id: int, concept_id: int, request: Request, version: int | None = None) -> list[ConceptUnitOut]:
        with request.app.state.pool.connection() as conn:
            return taxonomy_api.concept_units(conn, course_id, concept_id, version)

    @app.post("/courses/{course_id}/taxonomy/review", status_code=201)
    def review_taxonomy(course_id: int, body: ReviewIn, request: Request) -> TaxonomyOut:
        """Reviewer edits make the next version, as a candidate. Nothing changes for students until it is activated."""
        st = request.app.state
        with st.pool.connection() as conn:
            version = taxonomy_review.create_review(conn, st.settings, st.models, course_id, body.reviewer.strip(), body.edits)
            return taxonomy_api.taxonomy_out(conn, course_id, version)

    @app.post("/courses/{course_id}/taxonomy/{version}/activate")
    def activate_reviewed(course_id: int, version: int, request: Request) -> JobOut:
        st = request.app.state
        with st.pool.connection() as conn:
            return _job_out(taxonomy_review.activate_candidate(conn, st.settings, course_id, version))

    @app.post("/courses/{course_id}/taxonomy/{version}/reject")
    def reject_reviewed(course_id: int, version: int, request: Request) -> TaxonomyOut:
        with request.app.state.pool.connection() as conn:
            taxonomy_review.reject_candidate(conn, course_id, version)
            return taxonomy_api.taxonomy_out(conn, course_id, version)

    @app.get("/courses/{course_id}/graph")
    def get_graph(course_id: int, request: Request, student_id: int | None = None,
                  version: int | None = None) -> GraphOut:
        with request.app.state.pool.connection() as conn:
            if student_id is not None:
                student_id = _own_student(conn, request, student_id)
            return taxonomy_api.graph_out(conn, course_id, student_id, request.app.state.settings.learner_params_version,
                                          version)

    @app.post("/courses/{course_id}/sources")
    def upload_source(course_id: int, request: Request, file: UploadFile = File(...)):
        cap = sources.ALLOWED.get(Path(file.filename or "").suffix.lower(), (None, None, 200 * sources.MB))[2]
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > cap + 1024 * 1024:
            raise sources.UploadError(413, f"file exceeds the {cap // sources.MB} MB limit")
        up = sources.save_upload(request.app.state.pool, request.app.state.settings, course_id, file.filename, file.file,
                                 request.app.state.models.media)
        with request.app.state.pool.connection() as conn:
            out = courses.course_out(conn, course_id, request.app.state.settings)
        src = next(s for s in out.sources if s.id == up.source["id"])
        return JSONResponse(UploadOut(source=src, job=_job_out(up.job) if up.job else None,
                                      duplicate=not up.created).model_dump(mode="json"),
                            status_code=201 if up.created else 200)

    @app.delete("/courses/{course_id}/sources/{source_id}")
    def remove_pdf(course_id: int, source_id: int, request: Request) -> CourseOut:
        st = request.app.state
        with st.pool.connection() as conn:
            try:
                sources.retire(conn, st.settings, st.models, course_id, source_id)
            except taxonomy.TaxonomyBusy as e:
                raise HTTPException(409, str(e)) from e
            return courses.course_out(conn, course_id, request.app.state.settings)

    @app.post("/courses/{course_id}/sources/{source_id}/restore")
    def restore_pdf(course_id: int, source_id: int, request: Request) -> CourseOut:
        st = request.app.state
        with st.pool.connection() as conn:
            try:
                sources.restore(conn, st.settings, st.models, course_id, source_id)
            except taxonomy.TaxonomyBusy as e:
                raise HTTPException(409, str(e)) from e
            return courses.course_out(conn, course_id, request.app.state.settings)

    def _served(root: Path, rel: str) -> Path:
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "file not found")
        return path

    @app.get("/sources/{source_id}/file")
    def source_file(source_id: int, request: Request):
        """The PDF, the PDF converted from a deck (slide = page), or the video. Starlette answers Range requests, so a
        viewer can seek inside a video without downloading all of it."""
        s = request.app.state.settings
        with request.app.state.pool.connection() as conn:
            row = conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "source not found")
        if row["kind"] == "pptx" and not row["pdf_path"]:
            raise HTTPException(404, "the presentation has not been converted yet")
        path = _served(Path(s.data_dir).resolve(), row["pdf_path"] or row["path"])
        media_type = ("application/pdf" if row["kind"] in ("pdf", "pptx")
                      else VIDEO_TYPES.get(path.suffix.lower(), "application/octet-stream"))
        return FileResponse(path, media_type=media_type, filename=row["filename"], content_disposition_type="inline",
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/units/{unit_id}/image")
    def unit_image(unit_id: int, request: Request, course_id: int | None = None):
        """The crop, slide render or keyframe that a derived unit describes."""
        with request.app.state.pool.connection() as conn:
            row = conn.execute(
                """SELECT a.path, u.course_id FROM source_artifacts a JOIN content_units u ON u.id = a.unit_id
                   WHERE a.unit_id = %s""", (unit_id,)).fetchone()
        if row is None or (course_id is not None and row["course_id"] != course_id):
            raise HTTPException(404, "image not found")
        return FileResponse(_served(Path(request.app.state.settings.data_dir).resolve(), row["path"]),
                            media_type="image/png", headers={"X-Content-Type-Options": "nosniff"})

    # --- jobs ------------------------------------------------------------------
    @app.post("/jobs/{job_id}/retry")
    def retry_job(job_id: int, request: Request) -> JobOut:
        with request.app.state.pool.connection() as conn:
            try:
                job = jobs.retry(conn, job_id)
            except (jobs.JobStateError, jobs.JobConflict) as e:
                raise HTTPException(409, str(e)) from e
            if job["source_id"]:
                conn.execute("UPDATE sources SET state = 'queued', error = NULL WHERE id = %s AND state = 'failed'",
                             (job["source_id"],))
            return _job_out(job)

    # --- chat and citations ------------------------------------------------------
    @app.post("/chat")
    def chat(body: ChatRequest, request: Request) -> Answer:
        with request.app.state.pool.connection() as conn:
            student_id = _own_student(conn, request, body.student_id)
            _own_course(conn, request, body.course_id)
            user_id = auth.current_user_id(request)
            held = conn.execute("SELECT pg_try_advisory_lock(%s, %s) AS held", (CHAT_LOCK_NAMESPACE, user_id)).fetchone()["held"]
            if not held:
                raise HTTPException(429, "An answer is already being prepared for your account. Wait for it to finish.",
                                    headers={"Retry-After": "5"})
            try:
                answer = tutor.chat_turn(conn, request.app.state.models, request.app.state.settings, body.course_id,
                                         body.message, body.scope, student_id, body.voice_transcription_id,
                                         response_mode=body.response_mode)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s, %s)", (CHAT_LOCK_NAMESPACE, user_id))
            settings = request.app.state.settings
            answer.visual_available = bool(settings.image_base_url and settings.image_model)
            answer.interactive_visuals = settings.interactive_visuals and not answer.refused
            return answer

    # --- agent bot & interactive video explainer ---------------------------------
    @app.post("/courses/{course_id}/agent/storyboard")
    def agent_storyboard(course_id: int, body: AgentStoryboardRequest, request: Request) -> AgentStoryboard:
        with request.app.state.pool.connection() as conn:
            _own_course(conn, request, course_id)
            return agent_bot.generate_storyboard(
                conn, request.app.state.models, request.app.state.settings, course_id, body
            )

    @app.post("/courses/{course_id}/agent/fast-qa")
    def agent_fast_qa(course_id: int, body: AgentFastQARequest, request: Request) -> AgentFastQAResponse:
        with request.app.state.pool.connection() as conn:
            _own_course(conn, request, course_id)
            if body.course_id != course_id:
                raise HTTPException(422, "Course in request must match the URL")
            body.student_id = _own_student(conn, request, body.student_id)
            user_id = auth.current_user_id(request)
            held = conn.execute("SELECT pg_try_advisory_lock(%s, %s) AS held", (CHAT_LOCK_NAMESPACE, user_id)).fetchone()["held"]
            if not held:
                raise HTTPException(429, "An answer is already being prepared. Wait for it to finish.")
            try:
                result = agent_bot.fast_qa(conn, request.app.state.models, request.app.state.settings, body)
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s, %s)", (CHAT_LOCK_NAMESPACE, user_id))

    # --- live evaluation (SPEC §12.4) ----------------------------------------------
    # Session and report ids in the path are checked against their owner by the auth middleware (auth.OWNED_PATHS).
    @app.get("/courses/{course_id}/evaluation/sessions")
    def evaluation_sessions(course_id: int, request: Request) -> list[dict]:
        with request.app.state.pool.connection() as conn:
            return evaluation.list_sessions(conn, auth.current_user_id(request), course_id)

    @app.post("/courses/{course_id}/evaluation/sessions", status_code=201)
    def create_evaluation_session(course_id: int, body: evaluation.SessionIn, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.create_session(conn, auth.current_user_id(request), course_id, body.name)

    @app.get("/courses/{course_id}/evaluation/answers")
    def evaluation_answers(course_id: int, request: Request) -> list[dict]:
        """The caller's completed tutor answers in the course: what a session can select."""
        with request.app.state.pool.connection() as conn:
            return evaluation.candidates(conn, auth.current_student_id(conn, request), course_id)

    @app.get("/evaluation/sessions/{session_id}")
    def evaluation_session(session_id: int, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.session_out(conn, session_id)

    @app.post("/evaluation/sessions/{session_id}/items")
    def evaluation_add(session_id: int, body: evaluation.ItemsIn, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.add_items(conn, session_id, auth.current_student_id(conn, request), body.answer_ids)

    @app.delete("/evaluation/sessions/{session_id}/items/{item_id}")
    def evaluation_remove(session_id: int, item_id: int, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.remove_item(conn, session_id, item_id)

    @app.post("/evaluation/sessions/{session_id}/ask")
    def evaluation_ask(session_id: int, body: evaluation.AskIn, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.ask(conn, request.app.state.models, request.app.state.settings, session_id,
                                  auth.current_student_id(conn, request), body)

    @app.post("/evaluation/sessions/{session_id}/items/{item_id}/rerun")
    def evaluation_rerun(session_id: int, item_id: int, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.rerun(conn, request.app.state.models, request.app.state.settings, session_id,
                                    auth.current_student_id(conn, request), item_id)

    @app.put("/evaluation/sessions/{session_id}/items/{item_id}/annotation")
    def evaluation_annotate(session_id: int, item_id: int, body: evaluation.AnnotationIn, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.annotate(conn, session_id, item_id, body)

    @app.post("/evaluation/sessions/{session_id}/reports", status_code=202)
    def evaluation_generate(session_id: int, body: evaluation.ReportIn, request: Request) -> dict:
        """Freeze the session (first report) and start generating a report; poll GET /evaluation/reports/{id}."""
        st = request.app.state
        with st.pool.connection() as conn:
            row = evaluation.start_report(conn, session_id, body)
        evaluation.spawn_report(st.pool, st.models, st.settings, row["id"], st.eval_provider)   # after the commit
        return evaluation.report_out(row)

    @app.get("/evaluation/reports/{report_id}")
    def evaluation_report(report_id: int, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            return evaluation.report_out(evaluation.get_report(conn, report_id))

    @app.get("/evaluation/reports/{report_id}/files/{name:path}")
    def evaluation_file(report_id: int, name: str, request: Request):
        """One artifact of a finished report (system_evaluation.zip, .md, .json, the CSV files, charts/*.svg)."""
        with request.app.state.pool.connection() as conn:
            row = evaluation.get_report(conn, report_id)
        if row["status"] != "done":
            raise HTTPException(404, "the report has no files yet")
        path = _served((Path(request.app.state.settings.data_dir).resolve() / row["run_dir"]).resolve(), name)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                            filename=f"{Path(row['run_dir']).name}_{path.name}" if path.suffix == ".zip" else path.name,
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/courses/{course_id}/chat")
    def chat_history(course_id: int, request: Request) -> list[ChatTurn]:
        with request.app.state.pool.connection() as conn:
            turns = tutor.conversation(conn, auth.current_student_id(conn, request), course_id)
        settings = request.app.state.settings
        for turn in turns:
            if turn.answer is not None:
                turn.answer.visual_available = bool(settings.image_base_url and settings.image_model)
                turn.answer.interactive_visuals = settings.interactive_visuals and not turn.answer.refused
        return turns

    @app.delete("/courses/{course_id}/chat", status_code=204)
    def clear_chat(course_id: int, request: Request) -> Response:
        with request.app.state.pool.connection() as conn:
            tutor.clear_conversation(conn, auth.current_student_id(conn, request), course_id)
        return Response(status_code=204)

    # --- voice input (SPEC §10.7) -------------------------------------------------
    @app.get("/voice/config")
    def voice_config(request: Request) -> voice.VoiceConfig:
        return voice.config(request.app.state.settings)

    @app.post("/voice/transcriptions")
    def create_transcription(request: Request, file: UploadFile = File(...), course_id: int = Form(...),
                             language: voice.Language = Form("auto"), student_id: int | None = Form(None)):
        """Store a recorded question and queue its transcription. 202 = queued; 200 = these bytes are already here."""
        st = request.app.state
        cap = st.settings.voice_max_mb * sources.MB
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > cap + sources.MB:
            raise sources.UploadError(413, f"file exceeds the {st.settings.voice_max_mb} MB limit")
        with st.pool.connection() as conn:
            student_id = _own_student(conn, request, student_id)
            _own_course(conn, request, course_id)
        out, created = voice.create(st.pool, st.settings, course_id, student_id, language, file.content_type, file.file)
        return JSONResponse(out.model_dump(mode="json"), status_code=202 if created else 200)

    @app.get("/voice/transcriptions/pending")
    def pending_transcription(course_id: int, request: Request, student_id: int | None = None) -> voice.VoiceOut | None:
        """What a returning client restores: a transcription in flight, finished while it was away, or failed."""
        with request.app.state.pool.connection() as conn:
            sid = _own_student(conn, request, student_id)
            _own_course(conn, request, course_id)
            return voice.pending(conn, sid, course_id)

    @app.get("/voice/transcriptions/{voice_id}")
    def get_transcription(voice_id: int, request: Request) -> voice.VoiceOut:
        with request.app.state.pool.connection() as conn:
            return voice.get(conn, voice_id)

    @app.post("/voice/transcriptions/{voice_id}/retry")
    def retry_transcription(voice_id: int, request: Request) -> voice.VoiceOut:
        with request.app.state.pool.connection() as conn:
            return voice.retry(conn, voice_id)

    @app.delete("/voice/transcriptions/{voice_id}")
    def close_transcription(voice_id: int, request: Request) -> voice.VoiceOut:
        """Cancel a queued, running or failed transcription, or mark a finished one as taken."""
        st = request.app.state
        with st.pool.connection() as conn:
            return voice.close(conn, st.settings, voice_id)

    @app.post("/answers/{answer_id}/interactive-visual")
    def interactive_visual(answer_id: int, request: Request) -> VisualOut:
        """The optional interactive visual of an answer (SPEC §8.3), asked for after the answer is shown. Generated,
        validated and verified once, then served from `answer_visuals`."""
        st = request.app.state
        if not st.settings.interactive_visuals:
            raise HTTPException(404, "interactive visuals are disabled")
        with st.pool.connection() as conn:
            if not _owns_answer(conn, request, answer_id):
                raise HTTPException(404, "answer not found")
            try:
                return visuals.create(conn, st.models, st.settings, answer_id)
            except visuals.VisualNotFound as e:
                raise HTTPException(404, "answer not found") from e

    @app.post("/answers/{answer_id}/visual")
    def generate_visual(answer_id: int, request: Request) -> imagegen.GeneratedVisual:
        """Generate and cache an optional visual from shown, supported claims only."""
        st = request.app.state
        with st.pool.connection() as conn:
            if not _owns_answer(conn, request, answer_id):
                raise HTTPException(404, "answer not found")
            try:
                ctx = imagegen.context(conn, answer_id)
            except imagegen.VisualNotFound as e:
                raise HTTPException(404, "answer not found") from e
            except imagegen.VisualNotSupported as e:
                raise HTTPException(422, str(e)) from e
        try:
            return imagegen.create(st.settings, ctx)
        except imagegen.VisualUnavailable as e:
            raise HTTPException(503, str(e)) from e

    @app.get("/answers/{answer_id}/visual/image")
    def generated_visual_image(answer_id: int, request: Request):
        st = request.app.state
        with st.pool.connection() as conn:
            if not _owns_answer(conn, request, answer_id):
                raise HTTPException(404, "visual not found")
            try:
                ctx = imagegen.context(conn, answer_id)
            except (imagegen.VisualNotFound, imagegen.VisualNotSupported) as e:
                raise HTTPException(404, "visual not found") from e
        try:
            path = imagegen.image_path(st.settings, ctx)
        except imagegen.VisualNotFound as e:
            raise HTTPException(404, "visual not found") from e
        root = Path(st.settings.data_dir).resolve()
        return FileResponse(_served(root, str(path.relative_to(root))), media_type="image/png",
                            headers={"X-Content-Type-Options": "nosniff"})

    # --- students, assessments, reports ---------------------------------------------------
    # Every learner profile belongs to one user (created at registration); a caller only ever sees its own.
    @app.get("/students")
    def list_students(request: Request) -> list[StudentOut]:
        with request.app.state.pool.connection() as conn:
            return [students.get_student(conn, auth.current_student_id(conn, request))]

    @app.get("/students/me")
    def my_student(request: Request) -> StudentOut:
        with request.app.state.pool.connection() as conn:
            return students.get_student(conn, auth.current_student_id(conn, request))

    @app.patch("/students/{student_id}")
    def update_student(student_id: int, body: StudentUpdate, request: Request) -> StudentOut:
        with request.app.state.pool.connection() as conn:
            return students.update_student(conn, _own_student(conn, request, student_id), body)

    @app.get("/students/{student_id}/dashboard")
    def student_dashboard(student_id: int, course_id: int, request: Request,
                          daily_minutes: int = Query(60, ge=dashboard.MIN_MINUTES, le=dashboard.MAX_MINUTES)) -> Dashboard:
        st = request.app.state
        with st.pool.connection() as conn:
            sid = _own_student(conn, request, student_id)
            _own_course(conn, request, course_id)
            return dashboard.dashboard(conn, st.settings, sid, course_id, daily_minutes)

    @app.get("/students/{student_id}/flashcards")
    def student_flashcards(student_id: int, course_id: int, request: Request, concept_ids: list[int] = Query([]),
                           topic_ids: list[int] = Query([]), limit: int = Query(20, ge=1, le=flashcards.MAX_CARDS)
                           ) -> list[Flashcard]:
        st = request.app.state
        with st.pool.connection() as conn:
            sid = _own_student(conn, request, student_id)
            _own_course(conn, request, course_id)
            return flashcards.flashcards(conn, st.settings, sid, course_id,
                                         {k: v for k, v in (("concept_ids", concept_ids), ("topic_ids", topic_ids)) if v}, limit)

    @app.post("/students/{student_id}/intake")
    def student_intake(student_id: int, body: IntakeIn, request: Request) -> dict:
        st = request.app.state
        with st.pool.connection() as conn:
            sid = _own_student(conn, request, student_id)
            _own_course(conn, request, body.course_id)
            n = students.intake(conn, st.settings, sid, body.course_id, body.self_ratings)
        return {"ok": True, "concepts_rated": n}

    @app.post("/assessments", status_code=201)
    def create_assessment(body: AssessmentIn, request: Request) -> AssessmentOut:
        st = request.app.state
        with st.pool.connection() as conn:
            _own_student(conn, request, body.student_id)
            _own_course(conn, request, body.course_id)
            aid, attempts = selection.create_assessment(conn, st.models, st.settings, body.student_id, body.course_id,
                                                        body.kind, body.scope, body.n, body.types,
                                                        counts=body.counts.as_dict() if body.counts else None)
            version = conn.execute(
                "SELECT v.version FROM assessments a JOIN taxonomy_versions v ON v.id = a.taxonomy_version_id"
                " WHERE a.id = %s", (aid,)).fetchone()["version"]
            return AssessmentOut(id=aid, kind=body.kind, taxonomy_version=version,
                                 questions=[selection.question_out(conn, a) for a in attempts],
                                 generation=ondemand.generation(conn, aid),
                                 bank=bank.coverage(conn, st.settings, courses.get_course(conn, body.course_id)))

    @app.get("/courses/{course_id}/topics")
    def course_topics(course_id: int, request: Request) -> TopicsOut:
        """Topics and their concepts with summaries, where each appears in the material, prerequisites and the
        caller's mastery. Summaries are written in the background (`summarize_topics`)."""
        st = request.app.state
        with st.pool.connection() as conn:
            _own_course(conn, request, course_id)
            return topics.topics_out(conn, st.settings, course_id, auth.current_student_id(conn, request))

    @app.post("/courses/{course_id}/topics/summaries", status_code=202)
    def write_topic_summaries(course_id: int, request: Request) -> TopicsOut:
        """Queue the summaries of the active map when none are being written (a course mapped before summaries existed,
        or a stopped run). Nodes already summarised are kept."""
        st = request.app.state
        with st.pool.connection() as conn:
            _own_course(conn, request, course_id)
            course = courses.get_course(conn, course_id)
            if course["active_taxonomy_version_id"] is None:
                raise HTTPException(409, "the course has no topic map yet")
            if not st.settings.topic_summaries:
                raise HTTPException(409, "topic summaries are turned off on this server (TOPIC_SUMMARIES=false)")
            topics.enqueue(conn, st.settings, course_id, course["active_taxonomy_version_id"])
            return topics.topics_out(conn, st.settings, course_id, auth.current_student_id(conn, request))

    @app.get("/courses/{course_id}/assessments")
    def course_assessments(course_id: int, request: Request) -> list[AssessmentSummary]:
        """The caller's past quizzes, exams and diagnostics of this course, newest first."""
        with request.app.state.pool.connection() as conn:
            _own_course(conn, request, course_id)
            return report.history(conn, auth.current_student_id(conn, request), course_id)

    @app.get("/assessments/{assessment_id}")
    def get_assessment(assessment_id: int, request: Request) -> AssessmentOut:
        """Every question so far and, while questions are still being written for it, how far that is (poll this)."""
        with request.app.state.pool.connection() as conn:
            row = conn.execute(
                """SELECT a.student_id, a.kind, a.course_id, v.version FROM assessments a
                   JOIN taxonomy_versions v ON v.id = a.taxonomy_version_id WHERE a.id = %s""", (assessment_id,)).fetchone()
            if row is None or row["student_id"] != auth.current_student_id(conn, request):
                raise report.AssessmentNotFound(assessment_id)
            return AssessmentOut(id=assessment_id, kind=row["kind"], taxonomy_version=row["version"],
                                 questions=selection.assessment_questions(conn, assessment_id),
                                 generation=ondemand.generation(conn, assessment_id),
                                 bank=bank.coverage(conn, request.app.state.settings,
                                                    courses.get_course(conn, row["course_id"])))

    @app.post("/attempts/{attempt_id}")
    def answer_attempt(attempt_id: int, body: AttemptIn, request: Request) -> Graded:
        st = request.app.state
        with st.pool.connection() as conn:
            owner = conn.execute("SELECT student_id FROM attempts WHERE id = %s", (attempt_id,)).fetchone()
            if owner is None or owner["student_id"] != auth.current_student_id(conn, request):
                raise grading.AttemptNotFound(attempt_id)
            return grading.grade_attempt(conn, st.models, st.settings, attempt_id, body)

    @app.get("/attempts/{attempt_id}/feedback")
    def attempt_feedback(attempt_id: int, request: Request) -> dict:
        with request.app.state.pool.connection() as conn:
            owner = conn.execute("SELECT student_id FROM attempts WHERE id = %s", (attempt_id,)).fetchone()
            if owner is None or owner["student_id"] != auth.current_student_id(conn, request):
                raise grading.AttemptNotFound(attempt_id)
            return grading.saved_feedback(conn, attempt_id)

    @app.get("/assessments/{assessment_id}/report")
    def assessment_report(assessment_id: int, request: Request) -> Report:
        st = request.app.state
        with st.pool.connection() as conn:
            owner = conn.execute("SELECT student_id FROM assessments WHERE id = %s", (assessment_id,)).fetchone()
            if owner is None or owner["student_id"] != auth.current_student_id(conn, request):
                raise report.AssessmentNotFound(assessment_id)
            return report.build_report(conn, st.settings, assessment_id)

    @app.get("/units/{unit_id}")
    def get_unit(unit_id: int, request: Request, course_id: int | None = None) -> Citation:
        with request.app.state.pool.connection() as conn:
            cites = grounding.build_citations(conn, [unit_id])
            owner = conn.execute("SELECT course_id FROM content_units WHERE id = %s", (unit_id,)).fetchone()
        if unit_id not in cites or (course_id is not None and owner["course_id"] != course_id):
            raise HTTPException(404, "unit not found")  # generated units are never citable
        return cites[unit_id]

    return app



app = create_app()
