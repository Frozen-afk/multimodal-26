"""Grade attempts: MCQ/MSQ/numeric by code, short answer by key-point marks. Cited feedback. SPEC §10.3.

MCQ: index compare. MSQ (multiple select): partial credit. Marking any wrong option scores 0 and
the first wrong option marked names the misconception; otherwise the score is the share of correct options marked. Numeric: |x - solve(params)| <= tol * |solve(params)| with the solver run in the sandbox. Short:
`verify` marks each rubric key point hit or missed (recorded as `grading_run_id`) and code computes hits / total.
A wrong MCQ distractor sets `attempts.misconception_id` directly; a wrong short answer asks `verify` to pick from the
concept's misconception list, and only a named match is recorded.

All model and solver work happens before the write. The write (attempt row, learner events + projection, item
recalibration, assessment finish, the next diagnostic question) is one savepoint in the caller's transaction, so a
failure anywhere leaves no partial state.
"""

from datetime import UTC, datetime

import psycopg
from psycopg.types.json import Jsonb

from app import grounding, learner
from app.assessment import numeric, ondemand, selection
from app.config import Settings
from app.llm import Models
from app.models import AttemptIn, ConceptState, Graded, KeyPointMarks, MisconceptionPick

WRONG_BELOW = 0.5              # a short answer below this counts as wrong for misconception picking


class GradingError(Exception):
    """The attempt cannot be graded now (missing solver result, marks that do not fit the rubric). Maps to 503."""


class AttemptNotFound(Exception):
    pass


class AlreadyAnswered(Exception):
    """The attempt was graded before (409): an answer is final."""


class BadResponse(ValueError):
    """The response does not fit the question type (422)."""


def resolve_misconception(conn: psycopg.Connection, misconception_id: int, version_id: int) -> int:
    """A carried question still names the misconception of the version it was written in; in a later version the
    carried copy (migrated_from_id) is the one tied to that version's concept. Follows the copies; if the concept did
    not survive, the original id stays."""
    row = conn.execute(
        """WITH RECURSIVE m(id, concept_id, depth) AS (
               SELECT id, concept_id, 0 FROM misconceptions WHERE id = %s
               UNION ALL SELECT x.id, x.concept_id, m.depth + 1 FROM misconceptions x JOIN m ON x.migrated_from_id = m.id)
           SELECT m.id FROM m JOIN concepts c ON c.id = m.concept_id WHERE c.taxonomy_version_id = %s
           ORDER BY m.depth LIMIT 1""", (misconception_id, version_id)).fetchone()
    return row["id"] if row else misconception_id


def _check_shape(qtype: str, resp: AttemptIn) -> None:
    if qtype == "mcq" and resp.choice is None:
        raise BadResponse("a multiple-choice answer needs `choice`")
    if qtype == "msq" and not resp.choices:
        raise BadResponse("a multiple-select answer needs `choices` (at least one option)")
    if qtype == "numeric" and resp.value is None:
        raise BadResponse("a numeric answer needs `value`")
    if qtype == "short" and not (resp.text or "").strip():
        raise BadResponse("a short answer needs non-empty `text`")


def grade_attempt(conn: psycopg.Connection, models: Models, settings: Settings, attempt_id: int, response: AttemptIn,
                  now: datetime | None = None) -> Graded:
    now = now or datetime.now(UTC)
    a = conn.execute(
        """SELECT a.*, q.type, q.options, q.rubric, q.numeric_spec, q.explanation, q.id AS qid, s.taxonomy_version_id
           FROM attempts a JOIN questions q ON q.id = a.question_id JOIN assessments s ON s.id = a.assessment_id
           WHERE a.id = %s FOR UPDATE OF a""", (attempt_id,)).fetchone()
    if a is None:
        raise AttemptNotFound(attempt_id)
    if a["score"] is not None:
        raise AlreadyAnswered(attempt_id)
    _check_shape(a["type"], response)
    version_id = a["taxonomy_version_id"]
    weights = {r["concept_id"]: r["weight"] for r in conn.execute(
        """SELECT qc.concept_id, qc.weight FROM question_concepts qc JOIN concepts c ON c.id = qc.concept_id
           WHERE qc.question_id = %s AND c.taxonomy_version_id = %s""", (a["qid"], version_id))}
    if not weights:
        raise GradingError("the question tests no concept of this assessment's taxonomy version")

    misconception_id: int | None = None
    grading_run_id: int | None = None
    if a["type"] == "mcq":
        options = a["options"]
        if not 0 <= response.choice < len(options):
            raise BadResponse(f"choice must be 0..{len(options) - 1}")
        score = 1.0 if options[response.choice]["correct"] else 0.0
        if options[response.choice].get("misconception_id"):
            misconception_id = resolve_misconception(conn, options[response.choice]["misconception_id"], version_id)
        correct_answer = next(o["text"] for o in options if o["correct"])
        stored = {"choice": response.choice}
    elif a["type"] == "msq":
        options = a["options"]
        marked = sorted(set(response.choices))
        if any(not 0 <= c < len(options) for c in marked):
            raise BadResponse(f"choices must be 0..{len(options) - 1}")
        right = [i for i, o in enumerate(options) if o["correct"]]
        score = 0.0 if any(c not in right for c in marked) else len(marked) / len(right)
        wrong = next((options[c] for c in marked if not options[c]["correct"] and options[c].get("misconception_id")), None)
        if wrong:
            misconception_id = resolve_misconception(conn, wrong["misconception_id"], version_id)
        correct_answer = "; ".join(options[i]["text"] for i in right)
        stored = {"choices": marked}
    elif a["type"] == "numeric":
        spec = a["numeric_spec"]
        try:
            truth = numeric.run_solver(spec["solver"], a["params"])
        except (numeric.SolverRejected, numeric.SolverError) as e:
            raise GradingError(f"the solver failed: {e}") from e
        score = 1.0 if numeric.within_tolerance(response.value, truth, spec["tolerance"]) else 0.0
        correct_answer = f"{truth:.6g}"
        stored = {"value": response.value}
    else:
        rubric = a["rubric"]
        marks = models.complete("verify", "mark_keypoints", {
            "question": a["rendered_stem"], "points": "\n".join(f"{i + 1}. {r['point']}" for i, r in enumerate(rubric)),
            "answer": response.text.strip()}, KeyPointMarks, fresh=True)
        if len(marks.output.hits) != len(rubric):
            raise GradingError("the marks do not match the rubric (one boolean per key point is required)")
        grading_run_id = marks.run_id
        score = sum(marks.output.hits) / len(rubric)
        correct_answer = "; ".join(r["point"] for r in rubric)
        stored = {"text": response.text.strip(), "hits": marks.output.hits}
        if score < WRONG_BELOW:
            listed = conn.execute("SELECT id, description FROM misconceptions WHERE concept_id = ANY(%s) ORDER BY id",
                                  (list(weights),)).fetchall()
            if listed:
                pick = models.complete("verify", "pick_misconception", {
                    "question": a["rendered_stem"], "misconceptions": "\n".join(f"{m['id']}: {m['description']}" for m in listed),
                    "answer": response.text.strip()}, MisconceptionPick, fresh=True)
                if pick.output.misconception_id in {m["id"] for m in listed}:    # only a named match counts
                    misconception_id = pick.output.misconception_id

    description = None
    if misconception_id:
        description = conn.execute("SELECT description FROM misconceptions WHERE id = %s", (misconception_id,)).fetchone()["description"]
    feedback = a["explanation"] + (f" Common misconception: {description}" if description else "")
    cite_ids = [r["unit_id"] for r in conn.execute("SELECT unit_id FROM question_sources WHERE question_id = %s ORDER BY unit_id",
                                                   (a["qid"],))]

    params = learner.load_params(conn, settings.learner_params_version)
    before = {c: learner.mastery(st, params, now)
              for c, (st, _) in learner.current_states(conn, a["student_id"], sorted(weights), params, now).items()}
    next_attempt = None
    with conn.transaction():
        conn.execute(
            """UPDATE attempts SET response = %s, score = %s, misconception_id = %s, grading_run_id = %s, feedback = %s,
                      answered_at = %s WHERE id = %s""",
            (Jsonb(stored), score, misconception_id, grading_run_id,
             Jsonb({"text": feedback, "citation_unit_ids": cite_ids}), now, attempt_id))
        learner.apply_observation(conn, a["student_id"], attempt_id, a["qid"], weights, score, a["type"],
                                  settings.learner_params_version, params, now)
        kind = conn.execute("SELECT kind FROM assessments WHERE id = %s", (a["assessment_id"],)).fetchone()["kind"]
        if kind == "diagnostic":
            next_attempt = selection.diagnostic_next(conn, models, settings, a["assessment_id"], now)
            done = next_attempt is None
        else:   # questions still being written for it (ondemand.py) keep the assessment open
            done = conn.execute("SELECT count(*) AS n FROM attempts WHERE assessment_id = %s AND score IS NULL",
                                (a["assessment_id"],)).fetchone()["n"] == 0 and not ondemand.is_writing(conn, a["assessment_id"])
        if done:
            conn.execute("UPDATE assessments SET finished_at = coalesce(finished_at, %s) WHERE id = %s",
                         (now, a["assessment_id"]))

    states = learner.load_states(conn, a["student_id"], list(weights))
    names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM concepts WHERE id = ANY(%s)", (list(states),))}
    cites = grounding.build_citations(conn, cite_ids)
    result = Graded(
        attempt_id=attempt_id, score=score, correct_answer=correct_answer, feedback=feedback,
        citations=[cites[u] for u in cite_ids if u in cites], misconception=description,
        mastery_after=[ConceptState(concept_id=c, mastery=learner.mastery(states[c], params, now),
                                    confidence=learner.confidence(states[c], params), name=names.get(c),
                                    mastery_before=before.get(c), answers=states[c].n) for c in sorted(states)],
        assessment_done=done, next_question=selection.question_out(conn, next_attempt) if next_attempt else None)
    conn.execute("UPDATE attempts SET feedback = feedback || %s WHERE id = %s",
                 (Jsonb({"graded": result.model_dump(mode="json")}), attempt_id))
    return result


def saved_feedback(conn: psycopg.Connection, attempt_id: int) -> dict:
    """Read a submitted response and feedback. Never grades again or writes learner observations."""
    row = conn.execute(
        """SELECT a.*, q.type, q.options, q.rubric, q.numeric_spec FROM attempts a
           JOIN questions q ON q.id = a.question_id WHERE a.id = %s""", (attempt_id,)).fetchone()
    if row is None:
        raise AttemptNotFound(attempt_id)
    if row["score"] is None:
        return {"graded": None, "response": None}
    feedback = row["feedback"] or {}
    if feedback.get("graded"):
        result = Graded.model_validate(feedback["graded"])
    else:
        # Legacy attempts already store score and cited explanation. Rebuild the key without model grading.
        if row["type"] == "mcq":
            correct = next(o["text"] for o in row["options"] if o["correct"])
        elif row["type"] == "msq":
            correct = "; ".join(o["text"] for o in row["options"] if o["correct"])
        elif row["type"] == "short":
            correct = "; ".join(r["point"] for r in row["rubric"])
        else:
            try:
                correct = f"{numeric.run_solver(row['numeric_spec']['solver'], row['params']):.6g}"
            except (numeric.SolverRejected, numeric.SolverError) as error:
                raise GradingError(f"stored solver could not be read: {error}") from error
        ids = feedback.get("citation_unit_ids", [])
        cites = grounding.build_citations(conn, ids)
        description = conn.execute("SELECT description FROM misconceptions WHERE id = %s",
                                   (row["misconception_id"],)).fetchone() if row["misconception_id"] else None
        done = not conn.execute("SELECT 1 FROM attempts WHERE assessment_id = %s AND score IS NULL LIMIT 1",
                                (row["assessment_id"],)).fetchone()
        result = Graded(attempt_id=attempt_id, score=row["score"], correct_answer=correct,
                        feedback=feedback.get("text", ""), citations=[cites[u] for u in ids if u in cites],
                        misconception=description["description"] if description else None,
                        mastery_after=[], assessment_done=done)
    response = {k: v for k, v in (row["response"] or {}).items() if k in ("choice", "choices", "value", "text")}
    return {"graded": result.model_dump(mode="json"), "response": response}
