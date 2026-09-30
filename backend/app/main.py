"""FastAPI app. Routes listed in SPEC.md §11. Thin: validate, call module, return.

Routes: courses, sources (upload + file), taxonomy (rebuild, read), graph, jobs retry, chat, units,
plus /health and /ready. (Students, assessments and the dashboard are slice 3+.)
`/health` says the process is up; `/ready` says the database answers and every migration is applied
with intact checksums. Routes are sync functions, so FastAPI runs them in a threadpool.
"""

from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app import courses, db, grounding, jobs, retrieval, sources, taxonomy, taxonomy_api, tutor
from app.config import Settings
from app.llm import LLMError, Models
from app.models import Answer, Citation, CourseOut, GraphOut, JobOut, SourceOut, TaxonomyOut


class CreateCourse(BaseModel):
    name: str = Field(min_length=1, max_length=200)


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
        try:
            app.state.models = (models_factory or (lambda st, pool: Models(st, pool)))(s, app.state.pool)
            yield
        finally:
            db.close_pool()

    app = FastAPI(title="Track D Study Companion", lifespan=lifespan)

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
        return {"status": "ready"}

    # --- courses ---------------------------------------------------------------
    @app.post("/courses", status_code=201)
    def create_course(body: CreateCourse, request: Request) -> CourseOut:
        with request.app.state.pool.connection() as conn:
            row = courses.create_course(conn, body.name.strip() or "Untitled")
            return courses.course_out(conn, row["id"])

    @app.get("/courses/{course_id}")
    def get_course(course_id: int, request: Request) -> CourseOut:
        with request.app.state.pool.connection() as conn:
            return courses.course_out(conn, course_id)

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
        cap = max(cap for _, _, cap in sources.ALLOWED.values())
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > cap + 1024 * 1024:
            raise sources.UploadError(413, f"file exceeds the {cap // sources.MB} MB limit")
        up = sources.save_upload(request.app.state.pool, request.app.state.settings, course_id, file.filename, file.file)
        with request.app.state.pool.connection() as conn:
            out = courses.course_out(conn, course_id)
        src = next(s for s in out.sources if s.id == up.source["id"])
        return JSONResponse(UploadOut(source=src, job=_job_out(up.job) if up.job else None,
                                      duplicate=not up.created).model_dump(mode="json"),
                            status_code=201 if up.created else 200)

    @app.get("/sources/{source_id}/file")
    def source_file(source_id: int, request: Request):
        s = request.app.state.settings
        with request.app.state.pool.connection() as conn:
            row = conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "source not found")
        root = Path(s.data_dir).resolve()
        path = (root / (row["pdf_path"] or row["path"])).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "file not found")
        return FileResponse(path, media_type="application/pdf", filename=row["filename"],
                            content_disposition_type="inline", headers={"X-Content-Type-Options": "nosniff"})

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
            return tutor.chat_turn(conn, request.app.state.models, request.app.state.settings, body.course_id,
                                   body.message, body.scope, body.student_id)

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
