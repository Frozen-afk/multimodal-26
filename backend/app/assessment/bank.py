"""Question bank: generate per concept x type x difficulty, cross-model blind verification, dedup signature + stem
embedding. SPEC §10.1.

Questions are written on demand: a quiz asks for so many single-correct (mcq), multiple-select (msq) and numeric
questions, and what the verified bank cannot supply is written for it by `generate_questions` (ondemand.py). The bank
never holds the course back: activation makes it ready, then the `fill_bank` job writes a starter bank (one verified
medium question per concept), a lower-priority expansion fills other types and difficulties while the worker is idle,
and selection queues an urgent refill for a concept it finds short. Short answers are still graded (older banks hold
them) but no longer written by any product path.

One question = gen (`gen_question`) -> structural checks by code -> blind verification by `verify` (fresh run, never sees
the key) -> dedup (signature, stem cosine) -> stored as `verified` only if it passed and the DB-computed level reaches
VERIFY_MIN_LEVEL, else `rejected` with a reason. Only `verified` questions at that level are served (`servable_sql`).

The work is split so no database transaction is held open across a model call:
  load_context()    read what the prompt needs (concept, evidence units, earlier stems)
  build_candidate() all model calls and checks, no database connection
  store_candidate() writes the verification row, the question and its links in the caller's transaction
The `fill_bank` phases and the per-quiz `generate_questions` job use these; `generate_one` (synchronous) is for
scripts and tests only: no request path calls it.
"""

import hashlib
import json
import logging
import random
import re
from dataclasses import dataclass, field

import psycopg
from psycopg import errors
from psycopg.types.json import Jsonb

from app import courses, jobs, learner, taxonomy_migration
from app.assessment import numeric
from app.config import Settings
from app.llm import InvalidOutput, Models, vec_literal
from app.models import BankStatusOut, BlindAnswer, GeneratedQuestion, KeyPointMarks
from app.retrieval import get_threshold
from app.worker import Handler, JobContext

log = logging.getLogger("bank")

TYPES = ("mcq", "msq", "short", "numeric")          # every type the bank stores and grading accepts
GEN_TYPES = ("mcq", "msq", "numeric")                # types a quiz can ask for; short answers are no longer written
DIFFICULTIES = ("easy", "medium", "hard")
DIFFICULTY_B = {"easy": -1.0, "medium": 0.0, "hard": 1.0}      # starting value of b; the data moves it (SPEC §3.4)
MCQ_OPTIONS = 4
MSQ_CORRECT = (2, 3)                                           # an msq has 2 or 3 correct options out of MCQ_OPTIONS
CHOICE_TYPES = ("mcq", "msq")
UNITS_PER_QUESTION = 4
SHORT_PASS = 0.75                                              # verifier's own short answer must score >= this
AVOID_STEMS = 8
ROLE_ORDER = {"definition": 0, "example": 1, "derivation": 2, "figure": 3, "mention": 4}
# A unit "contains equations" if it has an assignment-like `=` next to a digit, an operator or a greek/math symbol.
EQUATION = re.compile(r"(?:[A-Za-z_][\w ]*\s*=\s*\S*[\d+\-*/^(])|[∑√∫≈≤≥]|\d\s*[*/^]\s*\d")
# A stem the student reads alone must not point at the passages the generator saw ("according to the provided text",
# "the visual guide", "the passage above"); it names the file and page instead, and the card shows the source.
UNSEEN_REFERENCE = re.compile(
    r"\b(?:provided|given|accompanying|above|following|supplied|attached)\s+(?:text|texts|passage|passages|excerpt|"
    r"excerpts|visual(?:\s+guide)?|guide|image|images|picture|diagram|figure|context|material|document|notes?)\b"
    r"|\b(?:text|passage|excerpt|figure|diagram|image|graph|table)s?\s+(?:above|below|provided|shown here)\b"
    r"|\b(?:the|these|this)\s+passages?\b|\bvisual guide\b|\[U\d+\]", re.I)
_NUMBER = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|[-+]?\.\d+")

TYPE_RULES = {
    "mcq": ('Write a multiple-choice question with exactly 4 options in "options": exactly 1 has correct=true, and the other 3 '
            'are plausible wrong answers, each with correct=false and a "misconception" naming the specific mistaken idea a '
            'student who picks it holds (one short sentence). Leave "misconception" null on the correct option. '
            'Set "type" to "mcq".'),
    "msq": ('Write a multiple-select question with exactly 4 options in "options": exactly 2 or 3 have correct=true, and '
            'each wrong option has correct=false and a "misconception" naming the specific mistaken idea a student who picks '
            'it holds (one short sentence). Leave "misconception" null on the correct options. Every correct option must '
            'be stated or directly implied by the passages on its own. Do not write "all of the above" or "none of the '
            'above". The stem must say that more than one option is correct (for example "Select all that apply."). '
            'Set "type" to "msq".'),
    "short": ('Write a short-answer question. "rubric" lists 2 to 4 key points a complete answer states, each '
              '{"point": "...", "unit_id": <passage id that supports it>}. Set "type" to "short".'),
    "numeric": ('Write a numeric question with a parameterised stem. Put parameter slots in the stem as {name}. '
                '"numeric" is {"params": {"name": [low, high, step]}, "solver": "def solve(**p):\\n    ...return a number", '
                '"tolerance": 0.01}. The solver is a single Python function `solve(**p)` that may only `import math`, '
                'uses no loops except `for` over range(), and computes the answer from the parameters using the formula in the '
                'passages. Every {slot} in the stem must be a parameter. Set "type" to "numeric".'),
}


class BankError(RuntimeError):
    """The bank cannot serve or build what was asked (no evidence, no servable question)."""


@dataclass
class Context:
    concept_id: int
    concept: str
    definition: str
    version_id: int
    course_id: int
    qtype: str
    units: dict[int, str]                       # unit id -> text, evidence order
    avoid: list[str]
    variant: int                                # how many questions of this concept and type exist, all statuses
    labels: dict[int, str] = field(default_factory=dict)   # unit id -> where it is ("Lecture 1.pdf, page 4, figure")


@dataclass
class Candidate:
    ctx: Context
    difficulty: str
    gq: GeneratedQuestion
    options: list[dict]                         # mcq, in the order shown to students
    gen_run_id: int
    gen_model_id: int
    verifier_run_id: int | None = None
    verifier_model_id: int | None = None
    passed: bool = False
    reason: str | None = None
    details: dict = field(default_factory=dict)
    stem_vec: list[float] | None = None
    embed_model_id: int | None = None
    signature: str = ""


# --- What is servable ---------------------------------------------------------------------------------------------

def servable_sql(alias: str = "q", ver: str = "v") -> str:
    """WHERE fragment (needs JOIN verifications {ver} ON {ver}.id = {alias}.verification_id and %(min_level)s):
    only verified questions whose DB-computed verification level reaches VERIFY_MIN_LEVEL are ever served."""
    return f"{alias}.status = 'verified' AND {ver}.passed AND {ver}.level >= %(min_level)s"


def servable_count(conn: psycopg.Connection, settings: Settings, concept_id: int, qtype: str, difficulty: str) -> int:
    return conn.execute(
        f"""SELECT count(DISTINCT q.id) AS n FROM questions q JOIN verifications v ON v.id = q.verification_id
            JOIN question_concepts qc ON qc.question_id = q.id
            WHERE qc.concept_id = %(c)s AND q.type = %(t)s AND q.difficulty_label = %(d)s AND {servable_sql()}""",
        {"c": concept_id, "t": qtype, "d": difficulty, "min_level": int(settings.verify_min_level)}).fetchone()["n"]


# --- Evidence ------------------------------------------------------------------------------------------------------

def concept_units(conn: psycopg.Connection, concept_id: int, limit: int = UNITS_PER_QUESTION) -> dict[int, str]:
    """The concept's best evidence: accepted tags on source/derived units, definitions and examples first."""
    rows = conn.execute(
        """SELECT u.id, u.text, uc.role, uc.weight FROM unit_concepts uc JOIN content_units u ON u.id = uc.unit_id
           JOIN sources s ON s.id = u.source_id
           WHERE uc.concept_id = %s AND uc.status = 'accepted' AND u.origin IN ('source', 'derived')
                 AND u.retired_at IS NULL AND s.state = 'ready' AND s.retired_at IS NULL""", (concept_id,)).fetchall()
    rows.sort(key=lambda r: (ROLE_ORDER[r["role"]], -r["weight"], r["id"]))
    return {r["id"]: r["text"] for r in rows[:limit]}


def has_numeric_content(conn: psycopg.Connection, concept_id: int) -> bool:
    """SPEC §10.1: a concept has numeric content if its tagged units contain equations."""
    rows = conn.execute(
        """SELECT u.text FROM unit_concepts uc JOIN content_units u ON u.id = uc.unit_id
           WHERE uc.concept_id = %s AND uc.status = 'accepted' AND u.origin IN ('source', 'derived')
                 AND u.retired_at IS NULL""", (concept_id,)).fetchall()
    return any(EQUATION.search(r["text"]) for r in rows)


def concept_types(conn: psycopg.Connection, concept_id: int, types: tuple[str, ...] = GEN_TYPES) -> list[str]:
    """The types a question about this concept can have: numeric only when its units contain equations."""
    return [t for t in types if t != "numeric" or has_numeric_content(conn, concept_id)]


def type_supported(settings: Settings, qtype: str) -> bool:
    try:
        check_type_supported(settings, qtype)
    except BankError:
        return False
    return True


def check_type_supported(settings: Settings, qtype: str) -> None:
    """An msq needs the verifier prompt that asks for every correct letter (blind_answer v2 or later)."""
    if qtype == "msq" and settings.prompt_versions.get("blind_answer", 1) < 2:
        raise BankError("multiple-select questions need PROMPT_VERSIONS blind_answer >= 2")


def load_context(conn: psycopg.Connection, concept_id: int, qtype: str) -> Context | None:
    c = conn.execute(
        """SELECT c.id, c.name, c.definition, c.taxonomy_version_id, v.course_id FROM concepts c
           JOIN taxonomy_versions v ON v.id = c.taxonomy_version_id WHERE c.id = %s AND c.kind = 'concept'""",
        (concept_id,)).fetchone()
    if c is None:
        raise BankError(f"concept {concept_id} does not exist")
    units = concept_units(conn, concept_id)
    if not units:
        return None
    stems = conn.execute(
        """SELECT q.stem FROM questions q JOIN question_concepts qc ON qc.question_id = q.id
           WHERE qc.concept_id = %s AND q.type = %s ORDER BY q.id DESC""", (concept_id, qtype)).fetchall()
    return Context(c["id"], c["name"], c["definition"], c["taxonomy_version_id"], c["course_id"], qtype, units,
                   [r["stem"] for r in stems[:AVOID_STEMS]], len(stems), unit_labels(conn, list(units)))


def unit_labels(conn: psycopg.Connection, unit_ids: list[int]) -> dict[int, str]:
    """Where each unit is in the student's material, as the student would name it: "Lecture 1.pdf, page 4",
    "Week 2.pptx, slide 3", "Lecture.mp4, at 12:30"; a derived unit adds what it describes ("figure")."""
    out: dict[int, str] = {}
    for r in conn.execute(
            """SELECT u.id, u.origin, u.modality, u.page, u.t_start, s.kind, s.filename FROM content_units u
               JOIN sources s ON s.id = u.source_id WHERE u.id = ANY(%s)""", (unit_ids,)):
        if r["kind"] == "video" and r["t_start"] is not None:
            where = f"at {int(r['t_start']) // 60}:{int(r['t_start']) % 60:02d}"
        elif r["page"] is not None:
            where = f"{'slide' if r['kind'] == 'pptx' else 'page'} {r['page']}"
        else:
            where = ""
        what = {"figure": "figure", "table": "table"}.get(r["modality"], "")
        if r["origin"] == "derived" and r["kind"] == "video":
            what = "video frame"
        out[r["id"]] = ", ".join(x for x in (r["filename"], where, what) if x)
    return out


# --- Checks and keys -----------------------------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _rng(*parts: object) -> random.Random:
    return random.Random(int(hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:12], 16))


def structural_check(gq: GeneratedQuestion, qtype: str, allowed: set[int], rng: random.Random) -> str | None:
    """SPEC §10.1 step 2. Returns the reason the draft is unusable, or None."""
    if gq.type != qtype:
        return f"type {gq.type!r} is not the requested {qtype!r}"
    if len(gq.stem.strip()) < 10 or not gq.explanation.strip():
        return "stem or explanation is empty"
    if not set(gq.source_unit_ids) <= allowed:
        return "source_unit_ids names a unit that was not given"
    if UNSEEN_REFERENCE.search(gq.stem):
        return "the stem points at text the student is not shown (\"the provided text\"); it must name the file and page"
    if qtype in CHOICE_TYPES:
        opts = gq.options or []
        if len(opts) != MCQ_OPTIONS:
            return f"{qtype} needs exactly {MCQ_OPTIONS} options, got {len(opts)}"
        right = sum(o.correct for o in opts)
        if qtype == "mcq" and right != 1:
            return "mcq needs exactly one correct option"
        if qtype == "msq" and not MSQ_CORRECT[0] <= right <= MSQ_CORRECT[1]:
            return f"msq needs {MSQ_CORRECT[0]} to {MSQ_CORRECT[1]} correct options, got {right}"
        if any(not o.correct and not (o.misconception or "").strip() for o in opts):
            return "every distractor must name a misconception"
        if len({_norm(o.text) for o in opts}) != len(opts) or any(not o.text.strip() for o in opts):
            return "options must be distinct and non-empty"
    elif qtype == "short":
        rubric = gq.rubric or []
        if not 1 <= len(rubric) <= 6:
            return "short answer needs 1 to 6 rubric points"
        if any(r.unit_id not in set(gq.source_unit_ids) for r in rubric) or any(not r.point.strip() for r in rubric):
            return "rubric points must cite the question's source units"
    else:
        if gq.numeric is None:
            return "numeric question without a numeric spec"
        try:
            numeric.validate_spec(gq.numeric.solver, {k: tuple(v) for k, v in gq.numeric.params.items()}, gq.stem, rng)
        except (numeric.SolverRejected, numeric.SolverError) as e:
            return f"numeric spec rejected: {e}"
        if not 0 < gq.numeric.tolerance <= 0.5:
            return "tolerance must be in (0, 0.5]"
    return None


def signature(concept_names: list[str], unit_ids: list[int], answer: str) -> str:
    """sha1(sorted concept names, sorted source unit ids, normalized answer) (SPEC §10.1 step 4)."""
    doc = json.dumps([sorted(concept_names), sorted(unit_ids), answer], ensure_ascii=False)
    return hashlib.sha1(doc.encode()).hexdigest()


def normalized_answer(gq: GeneratedQuestion, options: list[dict]) -> str:
    if gq.type == "mcq":
        return _norm(next(o["text"] for o in options if o["correct"]))
    if gq.type == "msq":
        return "|".join(sorted(_norm(o["text"]) for o in options if o["correct"]))
    if gq.type == "short":
        return "|".join(sorted(_norm(r.point) for r in gq.rubric or []))
    return _norm(gq.numeric.solver)


# --- Build: model calls only ----------------------------------------------------------------------------------------

def parse_letter(answer: str) -> int | None:
    m = re.match(r"^\W*([A-Za-z])\b", answer.strip())
    if not m:
        return None
    i = ord(m.group(1).upper()) - ord("A")
    return i if 0 <= i < MCQ_OPTIONS else None


def parse_letters(answer: str) -> set[int] | None:
    """Every option letter in an answer such as "A, C" or "A and C". None when a token is not an option letter."""
    tokens = [t for t in re.split(r"[\s,;/&+]+|\bAND\b", answer.strip().upper()) if t]
    out: set[int] = set()
    for t in tokens:
        t = t.strip("().:[]")
        if len(t) != 1 or not "A" <= t <= chr(64 + MCQ_OPTIONS):
            return None
        out.add(ord(t) - ord("A"))
    return out or None


def correct_set(options: list[dict]) -> set[int]:
    return {i for i, o in enumerate(options) if o["correct"]}


ANSWER_FORMAT = {"mcq": "single", "msq": "multiple", "numeric": "number", "short": "text"}


def parse_number(answer: str) -> float | None:
    m = _NUMBER.search(answer.replace(" ", ""))
    try:
        return float(m.group(0).replace(",", "")) if m else None
    except ValueError:
        return None


def _passages(units: dict[int, str], labels: dict[int, str] | None = None) -> str:
    """Numbered passages; with `labels` each starts with a "Source:" line naming its file and page (question writing)."""
    return "\n\n".join(f"[U{i}] Source: {labels[i]}\n{t}" if labels and i in labels else f"[U{i}] {t}"
                       for i, t in units.items())


def build_candidate(models: Models, settings: Settings, ctx: Context, difficulty: str, attempt: int,
                    job_id: int | None = None) -> tuple[Candidate | None, str | None]:
    """Generate and blind-verify one question. Returns (candidate, None) or (None, why it was dropped before
    verification). Infrastructure failures (LLMError) propagate so a job retries; invalid model output is a failed try."""
    variant = ctx.variant + attempt
    check_type_supported(settings, ctx.qtype)
    try:
        gen = models.complete("gen", "gen_question", {
            "qtype": ctx.qtype, "difficulty": difficulty, "rules": TYPE_RULES[ctx.qtype], "concept": ctx.concept,
            "definition": ctx.definition, "passages": _passages(ctx.units, ctx.labels), "variant": str(variant),
            "avoid": "\n".join(f"- {s}" for s in ctx.avoid) or "(none)"}, GeneratedQuestion, seed=variant, job_id=job_id)
    except InvalidOutput:
        return None, "generator output invalid"
    gq: GeneratedQuestion = gen.output
    rng = _rng(ctx.concept_id, ctx.qtype, gq.stem)
    if (why := structural_check(gq, ctx.qtype, set(ctx.units), rng)):
        return None, why
    options: list[dict] = []
    if ctx.qtype in CHOICE_TYPES:
        options = [{"text": o.text.strip(), "correct": o.correct, "misconception": (o.misconception or "").strip() or None}
                   for o in gq.options or []]
        rng.shuffle(options)                                # generators favour a fixed position for the key
    cand = Candidate(ctx, difficulty, gq, options, gen.run_id, gen.model_id)
    cand.signature = signature([ctx.concept], list(gq.source_unit_ids), normalized_answer(gq, options))

    shown_stem, params, truth = gq.stem, None, None
    if ctx.qtype == "numeric":
        try:
            params = numeric.draw_params({k: tuple(v) for k, v in gq.numeric.params.items()}, rng) or {}
            shown_stem = numeric.render_stem(gq.stem, params)
            truth = numeric.run_solver(gq.numeric.solver, params)
        except (numeric.SolverRejected, numeric.SolverError) as e:
            return None, f"numeric spec rejected: {e}"
    texts = {u: ctx.units[u] for u in gq.source_unit_ids}
    try:
        blind = models.complete("verify", "blind_answer", {
            "format": ANSWER_FORMAT[ctx.qtype], "question": shown_stem,
            "options": "\n".join(f"{chr(65 + i)}. {o['text']}" for i, o in enumerate(options)) or "(none)",
            "passages": _passages(texts)}, BlindAnswer, fresh=True, job_id=job_id)
    except InvalidOutput:
        return None, "verifier output invalid"
    cand.verifier_run_id, cand.verifier_model_id = blind.run_id, blind.model_id
    b: BlindAnswer = blind.output
    cand.details = {"answerable": b.answerable, "blind_answer": b.answer[:500], "type": ctx.qtype}
    if not b.answerable:
        cand.reason = "verifier could not answer from the cited passages"
    elif ctx.qtype == "mcq":
        got = parse_letter(b.answer)
        want = next(i for i, o in enumerate(options) if o["correct"])
        cand.passed = got == want
        cand.details.update(verifier_choice=got, key_choice=want)
        cand.reason = None if cand.passed else "verifier's option differs from the key"
    elif ctx.qtype == "msq":
        got_set = parse_letters(b.answer)
        want_set = correct_set(options)
        cand.passed = got_set == want_set
        cand.details.update(verifier_choices=sorted(got_set) if got_set else None, key_choices=sorted(want_set))
        cand.reason = None if cand.passed else "verifier's options differ from the key"
    elif ctx.qtype == "numeric":
        got_n = parse_number(b.answer)
        cand.passed = got_n is not None and numeric.within_tolerance(got_n, truth, gq.numeric.tolerance)
        cand.details.update(verifier_value=got_n, solver_value=truth, params=params)
        cand.reason = None if cand.passed else "verifier's number differs from the solver"
    else:
        rubric = gq.rubric or []
        try:
            marks = models.complete("verify", "mark_keypoints", {
                "question": gq.stem, "points": "\n".join(f"{i + 1}. {r.point}" for i, r in enumerate(rubric)),
                "answer": b.answer}, KeyPointMarks, fresh=True, job_id=job_id)
        except InvalidOutput:
            return None, "verifier marking output invalid"
        hits = marks.output.hits
        if len(hits) != len(rubric):
            cand.reason = "verifier marks do not match the rubric"            # fail closed
        else:
            score = sum(hits) / len(hits)
            cand.passed = score >= SHORT_PASS
            cand.details.update(verifier_score=score, mark_run_id=marks.run_id)
            cand.reason = None if cand.passed else f"verifier's own answer scored {score:.2f} < {SHORT_PASS}"
    [vec] = models.embed([gq.stem], job_id=job_id)
    cand.stem_vec, cand.embed_model_id = vec, models.model_id("embed")
    return cand, None


# --- Store: one transaction ------------------------------------------------------------------------------------------

def _misconception(conn: psycopg.Connection, concept_id: int, description: str, run_id: int) -> int:
    row = conn.execute("SELECT id FROM misconceptions WHERE concept_id = %s AND lower(description) = lower(%s)"
                       " ORDER BY id LIMIT 1", (concept_id, description)).fetchone()
    if row:
        return row["id"]
    return conn.execute("INSERT INTO misconceptions (concept_id, description, created_by_run_id)"
                        " VALUES (%s, %s, %s) RETURNING id", (concept_id, description, run_id)).fetchone()["id"]


def store_candidate(conn: psycopg.Connection, settings: Settings, cand: Candidate) -> tuple[int, str, str | None]:
    """Write the verification row and the question. Returns (question id, status, reason). Dedup runs here, in the
    same transaction as the insert, so two fills cannot both store the same question."""
    ctx, gq = cand.ctx, cand.gq
    thr = get_threshold(conn, settings, "dedup_stem_cosine", cand.embed_model_id)
    status, reason = "verified", None
    if not cand.passed:
        status, reason = "rejected", cand.reason or "verification failed"
    else:
        if conn.execute("SELECT 1 FROM questions WHERE course_id = %s AND signature = %s"
                        " AND status IN ('pending', 'verified')", (ctx.course_id, cand.signature)).fetchone():
            status, reason = "rejected", "duplicate signature"
        else:
            near = conn.execute(
                """SELECT max(1 - (q.stem_embedding <=> %s::vector)) AS cos FROM questions q
                   JOIN question_concepts qc ON qc.question_id = q.id
                   WHERE qc.concept_id = %s AND q.status IN ('pending', 'verified') AND q.stem_embedding IS NOT NULL""",
                (vec_literal(cand.stem_vec), ctx.concept_id)).fetchone()["cos"]
            if near is not None and near >= thr["value"]:
                status, reason = "rejected", f"duplicate stem (cosine {near:.3f} >= {thr['value']:g})"
    ver = conn.execute(
        """INSERT INTO verifications (target_kind, generator_run_id, generator_model_id, generator_family,
                                      verifier_run_id, verifier_model_id, verifier_family, passed, details)
           VALUES ('question', %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id, level""",
        (cand.gen_run_id, cand.gen_model_id, settings.gen.family, cand.verifier_run_id, cand.verifier_model_id,
         settings.verify.family, cand.passed, Jsonb(cand.details))).fetchone()
    if status == "verified" and ver["level"] < int(settings.verify_min_level):
        status, reason = "rejected", f"verification level {ver['level']} < VERIFY_MIN_LEVEL {int(settings.verify_min_level)}"

    options = None
    if ctx.qtype in CHOICE_TYPES:
        options = [{"text": o["text"], "correct": o["correct"],
                    "misconception_id": None if o["correct"] else _misconception(
                        conn, ctx.concept_id, o["misconception"], cand.gen_run_id)} for o in cand.options]
    params = learner.load_params(conn, settings.learner_params_version)
    row = None
    for final_status, final_reason in ((status, reason), ("rejected", "duplicate signature")):
        try:
            with conn.transaction():
                row = conn.execute(
                    """INSERT INTO questions (course_id, taxonomy_version_id, type, stem, options, rubric, numeric_spec,
                                              explanation, difficulty_label, b, b_var, signature, stem_embedding,
                                              embedding_model_id, generator_run_id, verification_id, status, reason,
                                              dedup_threshold_id)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s, %s, %s)
                       RETURNING id""",
                    (ctx.course_id, ctx.version_id, ctx.qtype, gq.stem, Jsonb(options) if options else None,
                     Jsonb([r.model_dump() for r in gq.rubric]) if ctx.qtype == "short" else None,
                     Jsonb(gq.numeric.model_dump(mode="json")) if ctx.qtype == "numeric" else None,
                     gq.explanation, cand.difficulty, DIFFICULTY_B[cand.difficulty], params["var_b0"], cand.signature,
                     vec_literal(cand.stem_vec), cand.embed_model_id, cand.gen_run_id, ver["id"], final_status,
                     final_reason, thr["id"])).fetchone()
            status, reason = final_status, final_reason
            break
        except errors.UniqueViolation:                       # lost a race on the signature: keep it as a rejected row
            continue
    qid = row["id"]
    conn.execute("INSERT INTO question_concepts (question_id, concept_id, weight) VALUES (%s, %s, 1.0)",
                 (qid, ctx.concept_id))
    for u in dict.fromkeys(gq.source_unit_ids):
        conn.execute("INSERT INTO question_sources (question_id, unit_id, unit_origin)"
                     " SELECT %s, id, origin FROM content_units WHERE id = %s", (qid, u))
    return qid, status, reason


def generate_one(conn: psycopg.Connection, models: Models, settings: Settings, concept_id: int, qtype: str,
                 difficulty: str) -> int | None:
    """Synchronously make one servable question (same steps as the fill). Up to `bank_max_tries` tries.
    Returns the question id, or None if every try was dropped or rejected."""
    if qtype not in TYPES or difficulty not in DIFFICULTIES:
        raise BankError(f"unknown type/difficulty {qtype!r}/{difficulty!r}")
    check_type_supported(settings, qtype)
    ctx = load_context(conn, concept_id, qtype)
    if ctx is None:
        return None

    def store(cand: Candidate):
        with conn.transaction():
            return store_candidate(conn, settings, cand)
    return _try_loop(models, settings, ctx, difficulty, None, store)


def _try_loop(models: Models, settings: Settings, ctx: Context, difficulty: str, job_id: int | None, store
              ) -> int | None:
    for attempt in range(settings.bank_max_tries):
        cand, why = build_candidate(models, settings, ctx, difficulty, attempt, job_id)
        if cand is None:
            log.info("concept %s %s/%s try %d dropped: %s", ctx.concept_id, ctx.qtype, difficulty, attempt + 1, why)
            continue
        qid, status, reason = store(cand)
        if status == "verified":
            return qid
        log.info("concept %s %s/%s try %d rejected: %s", ctx.concept_id, ctx.qtype, difficulty, attempt + 1, reason)
        ctx.avoid = [cand.gq.stem, *ctx.avoid][:AVOID_STEMS]
        ctx.variant += 1
    return None


# --- fill_bank job: starter fill, background expansion, urgent refill ----------------------------------------------

STARTER_DIFFICULTY = "medium"
# A starter question takes the first of these the concept supports and the checks accept: single-correct is the
# cheapest to verify and is graded exactly; numeric only when the concept's material has equations (concept_types).
STARTER_TYPES = ("mcq", "msq", "numeric")
EXPAND_DIFFICULTIES = ("medium", "easy", "hard")
STARTER_PRIORITY = -10      # below ingestion and a quiz's own questions
EXPAND_PRIORITY = -30       # below everything else, the Topics summaries (-20) included
REFILL_PRIORITY = 5         # a student is waiting: same as a quiz's own questions (ondemand.JOB_PRIORITY)
EXPAND_WAIT_SECONDS = 20    # how long the expansion stands back when another job is runnable


def make_fill_bank(settings: Settings, models: Models) -> Handler:
    def fill_bank(ctx: JobContext) -> None:
        _fill(ctx, settings, models)
    return fill_bank


def fill_order(conn: psycopg.Connection, version_id: int) -> list[int]:
    """Concepts of the version that have evidence, the ones the rest builds on first: roots (no prerequisite) and
    prerequisites of other concepts, then the others; syllabus order inside each group."""
    rows = conn.execute(
        """SELECT c.id, c.syllabus_order,
                  NOT EXISTS (SELECT 1 FROM prerequisites p WHERE p.dst = c.id)
                      OR EXISTS (SELECT 1 FROM prerequisites p WHERE p.src = c.id) AS base
           FROM concepts c
           WHERE c.taxonomy_version_id = %s AND c.kind = 'concept' AND EXISTS (
               SELECT 1 FROM unit_concepts uc JOIN content_units u ON u.id = uc.unit_id JOIN sources s ON s.id = u.source_id
               WHERE uc.concept_id = c.id AND uc.status = 'accepted' AND u.origin IN ('source', 'derived')
                     AND u.retired_at IS NULL AND s.state = 'ready' AND s.retired_at IS NULL)""", (version_id,)).fetchall()
    return [r["id"] for r in sorted(rows, key=lambda r: (not r["base"], r["syllabus_order"], r["id"]))]


def fill_cells(conn: psycopg.Connection, settings: Settings, version_id: int, phase: str) -> list[dict]:
    """What one fill job works through, in order. A cell is {c: concept, types: tried in this order, d: difficulty,
    need: servable questions of those types and that difficulty the concept must have}.

    starter: BANK_STARTER_PER_CONCEPT medium questions of any starter type for the first BANK_STARTER_CONCEPT_CAP
    concepts of `fill_order`. expand: the concepts past the cap, then every concept x type x difficulty cell, one
    question each before a second (up to BANK_QUESTIONS_PER_CELL). BANK_FILL_MODE=dense: the first job does every cell
    and there is no expansion."""
    # ponytail: one equation scan per concept on every claim; cache per version if a map grows past a few hundred concepts
    order = fill_order(conn, version_id)
    types = {c: [t for t in concept_types(conn, c, STARTER_TYPES) if type_supported(settings, t)] for c in order}
    dense = [{"c": c, "types": [t], "d": d, "need": k} for k in range(1, settings.bank_questions_per_cell + 1)
             for d in EXPAND_DIFFICULTIES for t in STARTER_TYPES for c in order if t in types[c]]
    if settings.bank_fill_mode == "dense":
        return dense if phase == "starter" else []
    starter = [{"c": c, "types": types[c], "d": STARTER_DIFFICULTY, "need": settings.bank_starter_per_concept}
               for c in order]
    cap = settings.bank_starter_concept_cap or len(order)
    return starter[:cap] if phase == "starter" else starter[cap:] + dense


def servable_in(conn: psycopg.Connection, settings: Settings, concept_id: int, types: list[str], difficulty: str) -> int:
    return conn.execute(
        f"""SELECT count(DISTINCT q.id) AS n FROM questions q JOIN verifications v ON v.id = q.verification_id
            JOIN question_concepts qc ON qc.question_id = q.id
            WHERE qc.concept_id = %(c)s AND q.type = ANY(%(t)s) AND q.difficulty_label = %(d)s AND {servable_sql()}""",
        {"c": concept_id, "t": types, "d": difficulty, "min_level": int(settings.verify_min_level)}).fetchone()["n"]


def enqueue_refill(pool, settings: Settings, course_id: int, version_id: int, concept_id: int, qtype: str,
                   difficulty: str) -> None:
    """Queue one more verified question for a concept selection found short (SPEC §10.4). Idempotent: one active job
    per concept, type and difficulty. It uses its own connection so the job survives the request's rollback (a 422
    "nothing servable yet"), and it never fails the request."""
    try:
        with pool.connection() as conn:
            jobs.enqueue(conn, "fill_bank", course_id, f"refill_bank:{concept_id}:{qtype}:{difficulty}",
                         taxonomy_version_id=version_id, priority=REFILL_PRIORITY, max_attempts=settings.job_max_attempts,
                         payload={"phase": "refill",
                                  "cells": [{"c": concept_id, "types": [qtype], "d": difficulty, "need": None}]})
    except psycopg.Error as e:
        log.warning("refill for concept %s %s/%s not queued: %s", concept_id, qtype, difficulty, e)


def coverage(conn: psycopg.Connection, settings: Settings, course: dict) -> BankStatusOut | None:
    """How far the bank of the active version is, for the UI ("starter bank ready", "more questions being written").
    None before the first topic map. The starter is ready once its job has gone through every starter concept (one no
    question verifies for is skipped, not waited for)."""
    version_id = course["active_taxonomy_version_id"]
    if version_id is None:
        return None
    n = conn.execute(
        f"""SELECT count(*) AS concepts, count(*) FILTER (WHERE EXISTS (
                SELECT 1 FROM question_concepts qc JOIN questions q ON q.id = qc.question_id
                JOIN verifications v ON v.id = q.verification_id WHERE qc.concept_id = c.id AND {servable_sql()})) AS covered
            FROM concepts c WHERE c.taxonomy_version_id = %(v)s AND c.kind = 'concept'""",
        {"v": version_id, "min_level": int(settings.verify_min_level)}).fetchone()
    fills = conn.execute("SELECT dedupe_key, status FROM jobs WHERE kind = 'fill_bank' AND taxonomy_version_id = %s",
                         (version_id,)).fetchall()
    starter = any(j["status"] == "succeeded" and j["dedupe_key"] == f"fill_bank:version:{version_id}" for j in fills)
    return BankStatusOut(starter_ready=starter or (n["concepts"] > 0 and n["covered"] == n["concepts"]),
                         generating=any(j["status"] in ("queued", "running") for j in fills),
                         concepts=n["concepts"], covered=n["covered"])


def _fill(jc: JobContext, settings: Settings, models: Models) -> None:
    """One `fill_bank` job, by `payload.phase`: `starter` (after each activation, default), `expand` (queued by the
    starter when it ends) or `refill` (queued by selection, cells in the payload). Each claim writes at most one
    question or skips one cell, then yields so interactive work (a quiz's own questions, voice) runs first; a retry
    rechecks the current cell. The expansion also stands back while any higher-priority job is runnable. No phase
    changes the course state, except that a course still in the legacy `filling_bank` state moves to `ready`."""
    job = jc.job
    phase = job["payload"].get("phase", "starter")
    saved = job["checkpoint"] or {}
    skipped = list(saved.get("skipped_cells", []))
    made = int(saved.get("made", 0))
    with models.pool.connection() as conn:
        active = courses.get_course(conn, job["course_id"])["active_taxonomy_version_id"]
        if active != job["taxonomy_version_id"]:
            cells = []
        elif phase == "refill":
            cells = job["payload"]["cells"]
        else:
            cells = fill_cells(conn, settings, job["taxonomy_version_id"], phase)
        busy = phase == "expand" and conn.execute(
            """SELECT 1 FROM jobs WHERE id <> %s AND status IN ('queued', 'running') AND priority > %s
               AND run_after <= now() LIMIT 1""", (jc.id, job["priority"])).fetchone() is not None
    index = min(max(int(saved.get("next_cell", 0)), 0), len(cells))
    if active != job["taxonomy_version_id"]:
        log.info("fill_bank: version %s is no longer active; stopping", job["taxonomy_version_id"])
        with jc.transaction() as conn:
            jc.finish(conn)
        return

    def checkpoint() -> dict:
        return {"next_cell": index, "made": made, "skipped_cells": skipped[:200]}
    if index < len(cells) and busy:
        with jc.transaction() as conn:
            jc.yield_to_queue(conn, progress=index / len(cells), checkpoint=checkpoint())
            conn.execute("UPDATE jobs SET run_after = now() + make_interval(secs => %s::float8) WHERE id = %s",
                         (EXPAND_WAIT_SECONDS, jc.id))
        return
    if index < len(cells):
        cell = cells[index]
        need = cell["need"]                                   # None (refill): one more, whatever the bank holds
        jc.check_lease()
        with models.pool.connection() as conn:
            have = servable_in(conn, settings, cell["c"], cell["types"], cell["d"]) if need is not None else 0
        wrote = False
        if need is None or have < need:
            def store(cand: Candidate):
                with jc.transaction() as conn:
                    return store_candidate(conn, settings, cand)
            for qtype in cell["types"]:
                with models.pool.connection() as conn:
                    ctx = load_context(conn, cell["c"], qtype)
                if ctx is None:                               # no evidence left for the concept
                    break
                if _try_loop(models, settings, ctx, cell["d"], jc.id, store) is not None:
                    wrote = True
                    made += 1
                    break
            if not wrote:
                skipped.append(f"{cell['c']}/{'|'.join(cell['types'])}/{cell['d']}")
        if not wrote or need is None or have + 1 >= need:     # else the cell needs another question: same cell again
            index += 1
        if index < len(cells):
            with jc.transaction() as conn:
                jc.yield_to_queue(conn, progress=index / len(cells), checkpoint=checkpoint())
            return
    with jc.transaction() as conn:
        course = courses.get_course(conn, job["course_id"], lock=True)
        if course["state"] == "filling_bank":
            courses.transition(conn, course["id"], "ready", f"bank_filled:{job['taxonomy_version_id']}",
                               from_state="filling_bank", job_id=jc.id)
            version = conn.execute("SELECT * FROM taxonomy_versions WHERE id = %s", (job["taxonomy_version_id"],)).fetchone()
            taxonomy_migration.catch_up(conn, settings, models, course["id"], version)
        if phase == "starter" and settings.bank_fill_mode == "starter" and settings.bank_background_expansion:
            jobs.enqueue(conn, "fill_bank", course["id"], f"expand_bank:version:{job['taxonomy_version_id']}",
                         taxonomy_version_id=job["taxonomy_version_id"], payload={"phase": "expand"},
                         priority=EXPAND_PRIORITY, max_attempts=settings.job_max_attempts)
        conn.execute("UPDATE jobs SET checkpoint = %s WHERE id = %s", (Jsonb(checkpoint()), jc.id))
        jc.finish(conn)
    if skipped:
        log.warning("fill_bank (%s): %d cells got no question: %s", phase, len(skipped), skipped[:10])
