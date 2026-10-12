"""Course progress stays below 100% until ingestion and the topic map finish; question writing never counts."""

import pytest

from app.courses import pipeline_progress
from app.models import JobOut, SourceOut


def job(kind: str, progress: float, status: str = "running") -> JobOut:
    return JobOut(id=1, kind=kind, status=status, progress=progress, attempts=1, max_attempts=5)


def source(state: str, progress: float = 0) -> SourceOut:
    return SourceOut(id=1, kind="pdf", filename="notes.pdf", state=state,
                     job=job("ingest_source", progress) if state != "ready" else None)


def test_pipeline_progress_is_ingestion_then_taxonomy():
    assert pipeline_progress("created", [], []) == 0.0
    assert pipeline_progress("ingesting", [source("processing", 0.5)], []) == pytest.approx(0.35)
    assert pipeline_progress("ingesting", [source("ready")], []) == pytest.approx(0.69)       # map not built yet
    assert pipeline_progress("building_taxonomy", [source("ready")], [job("build_taxonomy", 0.5)]) == pytest.approx(0.84)
    assert pipeline_progress("building_taxonomy", [source("ready")], [job("activate_taxonomy", 0)]) == pytest.approx(0.98)
    assert pipeline_progress("ready", [source("ready")], []) == 1.0


def test_new_source_lowers_ready_course_progress():
    assert pipeline_progress("ready", [source("ready"), source("queued")], []) < 1


def test_question_jobs_do_not_hold_a_ready_course_back():
    assert pipeline_progress("ready", [source("ready")], [job("fill_bank", 0.3)]) == 1.0
    assert pipeline_progress("ready", [source("ready")], [job("generate_questions", 0.1)]) == 1.0
