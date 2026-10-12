"""Flashcards. SPEC §11 (optional feature 6b): made only from the verified question bank, never generated on request.

A card is one servable question (`bank.servable_sql`: verified, passed, level >= VERIFY_MIN_LEVEL) that still has at
least one live source or derived evidence unit. Front = the question, back = its stored answer key and explanation,
with the citations of `question_sources`. Numeric questions use the first value of every parameter range, so a card is
the same every time. No model is called and nothing is written: studying a card is not an observation, so it never
reaches the learner model (answer the question in a quiz for that).
"""

import logging
from datetime import UTC, datetime

import psycopg

from app import courses, grounding, learner, students
from app.assessment import bank, numeric, selection
from app.config import Settings
from app.models import Flashcard, VerificationLevel

log = logging.getLogger("flashcards")

MAX_CARDS = 50
PER_CONCEPT = 2
DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2}
LETTERS = "ABCDEFGHIJ"


def _card_text(q: dict) -> tuple[str, str]:
    """(front, back) from the stored question. Raises numeric.SolverRejected/SolverError for a numeric card that cannot be made."""
    if q["type"] == "mcq":
        front = q["stem"] + "\n" + "\n".join(f"{LETTERS[i]}. {o['text']}" for i, o in enumerate(q["options"]))
        right = next(i for i, o in enumerate(q["options"]) if o["correct"])
        return front, f"{LETTERS[right]}. {q['options'][right]['text']}"
    if q["type"] == "msq":
        front = (q["stem"] + "\n" + "\n".join(f"{LETTERS[i]}. {o['text']}" for i, o in enumerate(q["options"]))
                 + "\n(Select all that apply.)")
        return front, "\n".join(f"{LETTERS[i]}. {o['text']}" for i, o in enumerate(q["options"]) if o["correct"])
    if q["type"] == "short":
        return q["stem"], "; ".join(r["point"] for r in q["rubric"])
    spec = q["numeric_spec"]
    params = {k: numeric.grid(tuple(v))[0] for k, v in sorted(spec["params"].items())}
    value = numeric.run_solver(spec["solver"], params)
    return numeric.render_stem(q["stem"], params), f"{value:.6g}"


def flashcards(conn: psycopg.Connection, settings: Settings, student_id: int, course_id: int, scope: dict,
               limit: int = 20, now: datetime | None = None) -> list[Flashcard]:
    now = now or datetime.now(UTC)
    course = courses.get_course(conn, course_id)
    if course["state"] not in courses.ASSESSMENT_STATES:
        raise selection.AssessmentNotAllowed(f"course is {course['state']}; flashcards need a ready course")
    students.get_student(conn, student_id)                    # StudentNotFound -> 404
    version_id = course["active_taxonomy_version_id"]
    graph = selection.load_graph(conn, version_id)
    wanted = selection.scope_concepts(conn, graph, scope)
    params = learner.load_params(conn, settings.learner_params_version)
    table = selection.concept_table(conn, student_id, graph, wanted, params, now)
    # concepts the student most needs first: due soonest, then weakest (the revision-schedule order)
    order = [c for c, _ in learner.schedule({c: table[c][0] for c in wanted}, params, now)]

    rows = conn.execute(
        f"""SELECT DISTINCT ON (q.id) q.id, q.type, q.stem, q.options, q.rubric, q.numeric_spec, q.explanation,
                   q.difficulty_label, v.level, qc.concept_id FROM questions q
            JOIN verifications v ON v.id = q.verification_id
            JOIN question_concepts qc ON qc.question_id = q.id
            WHERE qc.concept_id = ANY(%(concepts)s) AND {bank.servable_sql()}
              AND EXISTS (SELECT 1 FROM question_sources qs JOIN content_units u ON u.id = qs.unit_id
                          JOIN sources s ON s.id = u.source_id
                          WHERE qs.question_id = q.id AND u.retired_at IS NULL AND s.state = 'ready'
                                AND s.retired_at IS NULL)
            ORDER BY q.id, qc.weight DESC, qc.concept_id""",
        {"concepts": wanted, "min_level": int(settings.verify_min_level)}).fetchall()
    per_concept: dict[int, list[dict]] = {}
    for q in sorted(rows, key=lambda r: (DIFFICULTY_ORDER[r["difficulty_label"]], r["id"])):
        per_concept.setdefault(q["concept_id"], []).append(q)

    limit = max(1, min(limit, MAX_CARDS))
    cards: list[Flashcard] = []
    for c in order:
        for q in per_concept.get(c, [])[:PER_CONCEPT]:
            if len(cards) >= limit:
                return cards
            try:
                front, back = _card_text(q)
            except (numeric.SolverRejected, numeric.SolverError) as e:
                log.warning("no flashcard for question %s: %s", q["id"], e)
                continue
            cite_ids = [r["unit_id"] for r in conn.execute(
                "SELECT unit_id FROM question_sources WHERE question_id = %s ORDER BY unit_id", (q["id"],))]
            cites = grounding.build_citations(conn, cite_ids)
            cards.append(Flashcard(
                question_id=q["id"], concept_id=c, concept=graph.concepts[c]["name"], type=q["type"],
                difficulty=q["difficulty_label"], front=front, back=back, explanation=q["explanation"],
                verification_level=VerificationLevel(q["level"]), citations=[cites[u] for u in cite_ids if u in cites]))
    return cards
