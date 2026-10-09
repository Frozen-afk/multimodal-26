"""FastAPI app. Routes listed in SPEC.md §11. Thin: validate, call module, return.

Routes: courses, sources (upload + file), taxonomy (rebuild, read), graph, jobs retry, chat, units, students
(+ intake, update), assessments, attempts, reports, unit images, dashboard, flashcards, taxonomy review (create a
reviewed candidate version, activate or reject it), plus /health and /ready.
`/health` says the process is up; `/ready` says the database answers, every migration is applied
with intact checksums and the embedding model is usable (embedding is needed by ingestion and chat), and lists warnings. Routes are sync functions, so FastAPI runs them in a threadpool.
"""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app import (
    auth,
    courses,
    dashboard,
    db,
    devices,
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
    tutor,
)
from app.assessment import bank, grading, report, selection
from app.config import Settings
from app.llm import LLMError, Models
from app.models import (
    Answer,
    AssessmentIn,
    AssessmentOut,
    AttemptIn,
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
    StudentIn,
    StudentOut,
    StudentUpdate,
    TaxonomyOut,
)

log = logging.getLogger("api")
VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska"}


class CreateCourse(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_]+$")
    password: str = Field(min_length=8, max_length=128)
    confirm_password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=200)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class UserOut(BaseModel):
    id: int
    username: str
    display_name: str
    student_id: int | None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class ChatRequest(BaseModel):
    course_id: int
    message: str = Field(min_length=1, max_length=4000)
    scope: dict = {}
    student_id: int | None = None   # no auth: a student is picked by the client; omitted = the demo student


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
        for line in devices.describe(s):   # uvicorn configures only its own loggers
            logging.getLogger("uvicorn.error").info(line)
        try:
            app.state.models = (models_factory or (lambda st, pool: Models(st, pool)))(s, app.state.pool)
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

    # --- auth middleware: protect every route except the whitelist ------
    PUBLIC_PATHS = frozenset({"/health", "/ready"})

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        path = request.url.path
        if path in PUBLIC_PATHS or path.startswith("/auth/"):
            return await call_next(request)
        authorization = request.headers.get("authorization", "")
        if not authorization.startswith("Bearer "):
            return JSONResponse({"detail": "not authenticated"}, status_code=401)
        token = authorization[7:]
        try:
            payload = auth.decode_token(token, request.app.state.settings.jwt_secret_key)
            if payload.get("type") != "access":
                return JSONResponse({"detail": "invalid token type"}, status_code=401)
            request.state.user_id = int(payload["sub"])
        except Exception:  # noqa: BLE001 – any decode/validation failure = 401
            return JSONResponse({"detail": "invalid or expired token"}, status_code=401)
        return await call_next(request)

    # --- auth helpers ---------------------------------------------------
    def _set_refresh_cookie(response: Response, token: str, max_age_days: int) -> None:
        response.set_cookie(
            key="refresh_token", value=token, httponly=True,
            samesite="lax", secure=False, path="/auth",
            max_age=max_age_days * 86400,
        )

    def _user_out(u: dict) -> UserOut:
        return UserOut(id=u["id"], username=u["username"], display_name=u["display_name"], student_id=u.get("student_id"))

    def _auth_response(response: Response, user: dict, s: Settings) -> AuthResponse:
        access = auth.create_access_token(user["id"], s.jwt_secret_key, s.jwt_access_token_expire_minutes)
        refresh = auth.create_refresh_token(user["id"], s.jwt_secret_key, s.jwt_refresh_token_expire_days)
        _set_refresh_cookie(response, refresh, s.jwt_refresh_token_expire_days)
        return AuthResponse(access_token=access, user=_user_out(user))

    # --- auth routes ----------------------------------------------------
    @app.post("/auth/register", status_code=201)
    def auth_register(body: RegisterRequest, request: Request, response: Response) -> AuthResponse:
        if body.password != body.confirm_password:
            raise HTTPException(422, "passwords do not match")
        with request.app.state.pool.connection() as conn:
            user = auth.register_user(conn, body.username, body.password, body.display_name)
        return _auth_response(response, user, request.app.state.settings)

    @app.post("/auth/login")
    def auth_login(body: LoginRequest, request: Request, response: Response) -> AuthResponse:
        with request.app.state.pool.connection() as conn:
            user = auth.authenticate_user(conn, body.username, body.password)
        return _auth_response(response, user, request.app.state.settings)

    @app.post("/auth/refresh")
    def auth_refresh(request: Request, response: Response) -> AuthResponse:
        token = request.cookies.get("refresh_token")
        if not token:
            raise HTTPException(401, "no refresh token")
        try:
            payload = auth.decode_token(token, request.app.state.settings.jwt_secret_key)
        except auth.AuthError as e:
            raise HTTPException(401, str(e))
        if payload.get("type") != "refresh":
            raise HTTPException(401, "invalid token type")
        with request.app.state.pool.connection() as conn:
            user = auth.get_user_by_id(conn, int(payload["sub"]))
        return _auth_response(response, user, request.app.state.settings)

    @app.post("/auth/logout")
    def auth_logout(response: Response) -> dict:
        response.delete_cookie("refresh_token", path="/auth")
        return {"ok": True}

    @app.get("/auth/me")
    def auth_me(request: Request) -> UserOut:
        user = auth.get_current_user(request)
        return _user_out(user)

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
            return courses.list_courses(conn)

    @app.post("/courses", status_code=201)
    def create_course(body: CreateCourse, request: Request) -> CourseOut:
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "Course name cannot be empty")
        with request.app.state.pool.connection() as conn:
            row = courses.create_course(conn, name)
            return courses.course_out(conn, row["id"])

    @app.get("/courses/{course_id}")
    def get_course(course_id: int, request: Request) -> CourseOut:
        with request.app.state.pool.connection() as conn:
            return courses.course_out(conn, course_id)

    @app.patch("/courses/{course_id}")
    def rename_course(course_id: int, body: CreateCourse, request: Request) -> CourseOut:
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "Course name cannot be empty")
        with request.app.state.pool.connection() as conn:
            courses.get_course(conn, course_id, lock=True)
            conn.execute("UPDATE courses SET name = %s WHERE id = %s", (name, course_id))
            return courses.course_out(conn, course_id)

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
            return courses.course_out(conn, course_id)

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
            if student_id is not None and not conn.execute(
                    "SELECT 1 FROM students WHERE id = %s", (student_id,)).fetchone():
                raise HTTPException(404, "student not found")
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
            out = courses.course_out(conn, course_id)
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
            return courses.course_out(conn, course_id)

    @app.post("/courses/{course_id}/sources/{source_id}/restore")
    def restore_pdf(course_id: int, source_id: int, request: Request) -> CourseOut:
        st = request.app.state
        with st.pool.connection() as conn:
            try:
                sources.restore(conn, st.settings, st.models, course_id, source_id)
            except taxonomy.TaxonomyBusy as e:
                raise HTTPException(409, str(e)) from e
            return courses.course_out(conn, course_id)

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
            if body.student_id is not None and not conn.execute(
                    "SELECT 1 FROM students WHERE id = %s", (body.student_id,)).fetchone():
                raise HTTPException(404, "student not found")
            answer = tutor.chat_turn(conn, request.app.state.models, request.app.state.settings, body.course_id,
                                     body.message, body.scope, body.student_id)
            settings = request.app.state.settings
            answer.visual_available = bool(settings.image_base_url and settings.image_model)
            return answer

    @app.post("/answers/{answer_id}/visual")
    def generate_visual(answer_id: int, request: Request) -> imagegen.GeneratedVisual:
        """Generate and cache an optional visual from shown, supported claims only."""
        st = request.app.state
        with st.pool.connection() as conn:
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
    @app.post("/students", status_code=201)
    def create_student(body: StudentIn, request: Request) -> StudentOut:
        with request.app.state.pool.connection() as conn:
            return students.create_student(conn, body)

    @app.get("/students")
    def list_students(request: Request) -> list[StudentOut]:
        with request.app.state.pool.connection() as conn:
            return students.list_students(conn)

    @app.post("/students/default")
    def default_student(request: Request) -> StudentOut:
        """Keep a single learner profile for the simple UI without discarding quiz/mastery history."""
        with request.app.state.pool.connection() as conn:
            return students.get_student(conn, tutor.default_student(conn))

    @app.patch("/students/{student_id}")
    def update_student(student_id: int, body: StudentUpdate, request: Request) -> StudentOut:
        with request.app.state.pool.connection() as conn:
            return students.update_student(conn, student_id, body)

    @app.get("/students/{student_id}/dashboard")
    def student_dashboard(student_id: int, course_id: int, request: Request,
                          daily_minutes: int = Query(60, ge=dashboard.MIN_MINUTES, le=dashboard.MAX_MINUTES)) -> Dashboard:
        st = request.app.state
        with st.pool.connection() as conn:
            return dashboard.dashboard(conn, st.settings, student_id, course_id, daily_minutes)

    @app.get("/students/{student_id}/flashcards")
    def student_flashcards(student_id: int, course_id: int, request: Request, concept_ids: list[int] = Query([]),
                           topic_ids: list[int] = Query([]), limit: int = Query(20, ge=1, le=flashcards.MAX_CARDS)
                           ) -> list[Flashcard]:
        st = request.app.state
        with st.pool.connection() as conn:
            return flashcards.flashcards(conn, st.settings, student_id, course_id,
                                         {k: v for k, v in (("concept_ids", concept_ids), ("topic_ids", topic_ids)) if v}, limit)

    @app.post("/students/{student_id}/intake")
    def student_intake(student_id: int, body: IntakeIn, request: Request) -> dict:
        st = request.app.state
        with st.pool.connection() as conn:
            n = students.intake(conn, st.settings, student_id, body.course_id, body.self_ratings)
        return {"ok": True, "concepts_rated": n}

    @app.post("/assessments", status_code=201)
    def create_assessment(body: AssessmentIn, request: Request) -> AssessmentOut:
        st = request.app.state
        with st.pool.connection() as conn:
            students.get_student(conn, body.student_id)
            courses.get_course(conn, body.course_id)
            aid, attempts = selection.create_assessment(conn, st.models, st.settings, body.student_id, body.course_id,
                                                        body.kind, body.scope, body.n, body.types)
            version = conn.execute(
                "SELECT v.version FROM assessments a JOIN taxonomy_versions v ON v.id = a.taxonomy_version_id"
                " WHERE a.id = %s", (aid,)).fetchone()["version"]
            return AssessmentOut(id=aid, kind=body.kind, taxonomy_version=version,
                                 questions=[selection.question_out(conn, a) for a in attempts])

    @app.post("/attempts/{attempt_id}")
    def answer_attempt(attempt_id: int, body: AttemptIn, request: Request) -> Graded:
        st = request.app.state
        with st.pool.connection() as conn:
            return grading.grade_attempt(conn, st.models, st.settings, attempt_id, body)

    @app.get("/assessments/{assessment_id}/report")
    def assessment_report(assessment_id: int, request: Request) -> Report:
        st = request.app.state
        with st.pool.connection() as conn:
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
