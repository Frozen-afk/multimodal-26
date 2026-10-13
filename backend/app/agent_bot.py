"""Narrated source walkthroughs and independently verified follow-up answers.

Scenes quote indexed course passages; they do not infer mastery or invent narration.
Follow-ups reuse the existing retrieval and grounding pipeline without learner updates.
"""

import psycopg
from fastapi import HTTPException
from psycopg.types.json import Jsonb

from app import grounding, retrieval
from app.config import Settings
from app.llm import Models
from app.models import (
    AgentFastQARequest,
    AgentFastQAResponse,
    AgentScene,
    AgentStoryboard,
    AgentStoryboardRequest,
    AgentVisual,
    ScoredUnit,
    SufficiencyCheck,
)


def _find_topic_units(conn: psycopg.Connection, course_id: int, concept_id: int | None = None,
                      concept_name: str | None = None, source_id: int | None = None,
                      page: int | None = None, limit: int = 8) -> list[dict]:
    clauses = ["u.course_id = %s", "u.retired_at IS NULL", "s.state = 'ready'", "s.retired_at IS NULL",
               "u.origin IN ('source', 'derived')", "u.embedding IS NOT NULL"]
    params: list = [course_id]
    if source_id is not None:
        clauses.append("u.source_id = %s")
        params.append(source_id)
    if page is not None:
        clauses.append("u.page = %s")
        params.append(page)
    if concept_id is not None or concept_name:
        clauses.append("""EXISTS (
            SELECT 1 FROM unit_concepts uc JOIN concepts c ON c.id = uc.concept_id
            JOIN courses co ON co.id = u.course_id
            WHERE uc.unit_id = u.id AND uc.status = 'accepted'
              AND uc.taxonomy_version_id = co.active_taxonomy_version_id
              AND c.taxonomy_version_id = co.active_taxonomy_version_id
              AND (c.id = %s OR c.parent_id = %s OR c.name ILIKE %s))""")
        params.extend([concept_id, concept_id, concept_name.strip() if concept_name else None])
    params.append(limit)
    return conn.execute(
        f"""SELECT u.id, u.source_id, u.origin, u.modality, u.page, u.t_start, u.t_end, u.text,
                   s.filename, s.kind AS source_kind
            FROM content_units u JOIN sources s ON s.id = u.source_id
            WHERE {' AND '.join(clauses)} ORDER BY s.id, u.order_idx, u.id LIMIT %s""", params).fetchall()


def generate_storyboard(conn: psycopg.Connection, models: Models, settings: Settings,
                        course_id: int, req: AgentStoryboardRequest) -> AgentStoryboard:
    units = _find_topic_units(conn, course_id, req.topic_id, req.concept_name, req.source_id, req.page)
    if not units:
        raise HTTPException(409, "No indexed material matches this selection. Choose a ready source or course topic.")
    citations = grounding.build_citations(conn, [u["id"] for u in units])
    scenes = []
    for unit in units:
        citation = citations.get(unit["id"])
        if citation is None or not unit["text"].strip():
            continue
        excerpt = citation.excerpt
        title = f"{citation.filename} · " + (f"page {citation.page}" if citation.page else f"{citation.t_start:.0f}s")
        kind = "video_clip" if citation.source_kind == "video" else (
            "diagram" if citation.image_kind else "takeaway")
        scenes.append(AgentScene(
            id=len(scenes) + 1, title=title, narration=excerpt,
            visual=AgentVisual(type=kind, unit_id=unit["id"], source_id=citation.source_id,
                               filename=citation.filename, excerpt=excerpt, citation=citation,
                               start=citation.t_start, end=citation.t_end, bullets=[excerpt],
                               badge="AI-described source region" if citation.origin == "derived" else "Course source excerpt"),
            duration_est_sec=max(5, round(len(excerpt.split()) / 2.5)),
            quick_questions=["Explain this passage simply", "Give an example of this idea"],
        ))
    if not scenes:
        raise HTTPException(409, "No readable source passages are available yet.")
    return AgentStoryboard(topic_name=req.concept_name or "Course source walkthrough",
                           summary="Narrated excerpts from your material. Use the source buttons to inspect their locations.",
                           scenes=scenes)


def fast_qa(conn: psycopg.Connection, models: Models, settings: Settings,
            req: AgentFastQARequest) -> AgentFastQAResponse:
    # A selected passage is a direct lookup, not an unqualified course-wide search.
    # Still ask the independent verifier for sufficiency, then verify every generated claim.
    question = req.question.strip()
    if req.unit_id is not None:
        unit = conn.execute(
            """SELECT u.id, u.text, u.origin, u.source_id, co.active_taxonomy_version_id AS version
               FROM content_units u JOIN sources s ON s.id = u.source_id JOIN courses co ON co.id = u.course_id
               WHERE u.id = %s AND u.course_id = %s AND u.retired_at IS NULL
                 AND u.origin IN ('source', 'derived') AND u.embedding IS NOT NULL
                 AND s.state = 'ready' AND s.retired_at IS NULL""", (req.unit_id, req.course_id)).fetchone()
        if not unit:
            raise HTTPException(404, "Ready source passage not found in this course")
        question += "\nThis question refers to the selected course passage supplied as evidence."
        check = models.complete("verify", "sufficiency", {
            "question": question, "passages": f"[U{unit['id']}] {unit['text']}"}, SufficiencyCheck, fresh=True)
        rid = conn.execute(
            """INSERT INTO retrievals (course_id, taxonomy_version_id, query, scope, mode, embedding_model_id,
                                       sufficiency_run_id, sufficient, evidence)
               VALUES (%s, %s, %s, %s, 'hybrid', %s, %s, %s, %s) RETURNING id""",
            (req.course_id, unit["version"], question, Jsonb({"source_ids": [unit["source_id"]]}),
             models.model_id("embed"), check.run_id, check.output.sufficient,
             Jsonb({"selected_unit_id": unit["id"], "selection": "located_passage"}))).fetchone()["id"]
        conn.execute("INSERT INTO retrieval_results (retrieval_id, unit_id, via, final_rank) VALUES (%s, %s, 'direct', 1)",
                     (rid, unit["id"]))
        found = retrieval.Retrieval(id=rid, course_id=req.course_id, query=question, mode="hybrid",
                                   sufficient=check.output.sufficient, top_rerank_score=None,
                                   units=[ScoredUnit(unit_id=unit["id"], origin=unit["origin"], via="direct")],
                                   texts={unit["id"]: unit["text"]}, nearest=[unit["id"]], sufficiency_run_id=check.run_id)
    else:
        found = retrieval.search(conn, models, settings, question, req.course_id, enrich=False)
    answer = grounding.answer(conn, models, settings, question, found, response_mode="brief")
    return AgentFastQAResponse(answer=" ".join(c.text for c in answer.claims) if not answer.refused else
                               "I could not confirm a reliable explanation from this material yet. Try another scene or ask about a specific sentence.",
                               citations=answer.citations, refused=answer.refused,
                               quick_followup=["Resume video"])
