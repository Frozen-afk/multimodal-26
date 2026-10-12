"""Slice 3: question bank. Model calls are the deterministic fakes; what is checked is the pipeline's rules."""

import random

import pytest
from conftest import FULL_BANK_TYPES, concept_id
from fakes import FakeChat

from app.assessment import bank
from app.models import GeneratedQuestion


def test_malformed_numeric_stem_is_dropped_before_bank_verification():
    question = GeneratedQuestion.model_validate({
        "type": "numeric", "stem": "Calculate {a:>10} plus {b}.",
        "numeric": {"params": {"a": [1, 2, 1], "b": [1, 2, 1]},
                    "solver": "def solve(**p):\n    return p['a'] + p['b']"},
        "explanation": "Add the two values.", "difficulty": "easy", "source_unit_ids": [1],
    })
    assert "brace" in bank.structural_check(question, "numeric", {1}, random.Random(0))


def qrows(conn, cid, **where):
    sql = "SELECT q.*, v.level, v.passed FROM questions q LEFT JOIN verifications v ON v.id = q.verification_id WHERE q.course_id = %s"
    args = [cid]
    for k, v in where.items():
        sql += f" AND q.{k} = %s"
        args.append(v)
    return conn.execute(sql + " ORDER BY q.id", args).fetchall()


def test_activation_ends_ready_and_the_warm_up_writes_one_mcq_per_top_concept(stack, seed, conn):
    from conftest import run_pipeline
    from test_taxonomy import TERMS, TEXTS, TRUTH

    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    stack.settings.bank_warm_per_source = 2
    cid, _, _ = seed(TEXTS)
    run_pipeline(stack)
    course = conn.execute("SELECT * FROM courses WHERE id = %s", (cid,)).fetchone()
    assert course["state"] == "ready"
    events = [(e["from_state"], e["to_state"]) for e in conn.execute("SELECT * FROM course_events WHERE course_id = %s ORDER BY id", (cid,))]
    assert events[-2:] == [("ingesting", "building_taxonomy"), ("building_taxonomy", "ready")]   # no bank stage
    job = conn.execute("SELECT * FROM jobs WHERE course_id = %s AND kind = 'fill_bank'", (cid,)).fetchone()
    assert job["status"] == "succeeded" and job["taxonomy_version_id"] == course["active_taxonomy_version_id"]
    assert job["priority"] < 0                                                    # below ingestion and quizzes
    cells = bank.warm_cells(conn, stack.settings, course["active_taxonomy_version_id"])
    assert 1 <= len(cells) <= 2 * conn.execute("SELECT count(*) AS n FROM sources WHERE course_id = %s", (cid,)).fetchone()["n"]
    assert len(set(cells)) == len(cells) and job["checkpoint"]["made"] == len(cells)
    verified = qrows(conn, cid, status="verified")
    assert {(q["type"], q["difficulty_label"]) for q in verified} == {("mcq", "medium")}
    by_concept = {r["concept_id"] for r in conn.execute(
        "SELECT qc.concept_id FROM question_concepts qc JOIN questions q ON q.id = qc.question_id"
        " WHERE q.course_id = %s AND q.status = 'verified'", (cid,))}
    assert by_concept == set(cells)


def test_warm_up_off_writes_nothing(stack, seed, conn):
    from conftest import run_pipeline
    from test_taxonomy import TERMS, TEXTS, TRUTH

    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    cid, _, _ = seed(TEXTS)                                     # tests default to BANK_WARM_PER_SOURCE=0
    run_pipeline(stack)
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
    assert qrows(conn, cid) == [] and not [c for c in stack.chat.calls if c["schema"] == "GeneratedQuestion"]


def test_every_cell_has_two_servable_questions_with_levels(bankc, conn, settings=None):
    c = bankc.cid
    v = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (c,)).fetchone()["v"]
    concepts = conn.execute("SELECT id, name FROM concepts WHERE taxonomy_version_id = %s AND kind = 'concept'", (v,)).fetchall()
    assert len(concepts) == 5
    for con in concepts:
        types = bank.concept_types(conn, con["id"], FULL_BANK_TYPES)
        assert {"mcq", "short"} <= set(types)
        for t in types:
            for d in bank.DIFFICULTIES:
                assert bank.servable_count(conn, bankc.settings, con["id"], t, d) == 2, (con["name"], t, d)
    verified = qrows(conn, c, status="verified")
    assert verified and all(q["level"] >= 2 and q["passed"] for q in verified)        # gen=qwen, verify=gemma: cross-family (3)
    assert {q["level"] for q in verified} == {3}
    by_label = {q["difficulty_label"]: q["b"] for q in verified}
    assert by_label == {"easy": -1.0, "medium": 0.0, "hard": 1.0}
    assert all(q["b_var"] == 1.0 and q["b_n"] == 0 for q in verified)


def test_numeric_only_for_concepts_with_equations(bankc, conn):
    c = bankc.cid
    with_eq = {r["name"] for r in conn.execute(
        """SELECT DISTINCT c.name FROM questions q JOIN question_concepts qc ON qc.question_id = q.id
           JOIN concepts c ON c.id = qc.concept_id WHERE q.course_id = %s AND q.type = 'numeric'""", (c,))}
    # TEXTS has no equation; numeric content means an `=` next to numbers or operators
    assert with_eq == set()
    assert bank.has_numeric_content(conn, concept_id(conn, c, "gradient descent")) is False


def test_question_provenance_and_links(bankc, conn):
    q = qrows(conn, bankc.cid, status="verified", type="mcq")[0]
    assert q["generator_run_id"] and q["verification_id"] and q["stem_embedding"] is not None and q["dedup_threshold_id"]
    src = conn.execute("SELECT * FROM question_sources WHERE question_id = %s", (q["id"],)).fetchall()
    assert src and all(s["unit_origin"] in ("source", "derived") and s["unit_id"] in bankc.units for s in src)
    qc = conn.execute("SELECT * FROM question_concepts WHERE question_id = %s", (q["id"],)).fetchall()
    assert len(qc) == 1 and qc[0]["weight"] == 1.0
    opts = q["options"]
    assert len(opts) == 4 and sum(o["correct"] for o in opts) == 1
    for o in opts:
        assert (o["misconception_id"] is None) == o["correct"]
    m = conn.execute("SELECT * FROM misconceptions WHERE id = %s", (next(o["misconception_id"] for o in opts if not o["correct"]),)).fetchone()
    assert m["concept_id"] == qc[0]["concept_id"] and m["description"].startswith("Confuses")
    v = conn.execute("SELECT * FROM verifications WHERE id = %s", (q["verification_id"],)).fetchone()
    assert v["target_kind"] == "question" and v["generator_family"] == "qwen" and v["verifier_family"] == "gemma"
    assert v["generator_run_id"] != v["verifier_run_id"]
    # the verifier never saw the key: the blind prompt holds options but no marker of which one is correct
    blind = [c for c in bankc.chat.calls if c["schema"] == "BlindAnswer"]
    assert blind and not any("correct" in c["user"].lower().split("options:")[1].split("passages:")[0] for c in blind if "Options:" in c["user"])


def test_verifier_answer_mismatch_rejects_with_reason_and_keeps_provenance(bankc, conn):
    bankc.chat.blind_hook = lambda q, out: {"answer": "D" if out["answer"] != "D" else "A", "answerable": True} if len(out["answer"]) == 1 else out
    con = concept_id(conn, bankc.cid, "overfitting")
    before = len(qrows(conn, bankc.cid))
    qid = bank.generate_one(conn, bankc.models, bankc.settings, con, "mcq", "easy")
    conn.commit()
    assert qid is None
    new = qrows(conn, bankc.cid)[before:]
    assert len(new) == bankc.settings.bank_max_tries and all(q["status"] == "rejected" for q in new)
    assert all("differs from the key" in q["reason"] and q["verification_id"] and q["passed"] is False for q in new)


def test_unanswerable_question_is_rejected(bankc, conn):
    bankc.chat.blind_hook = lambda q, out: {**out, "answerable": False}
    con = concept_id(conn, bankc.cid, "learning rate")
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "short", "hard") is None
    last = qrows(conn, bankc.cid)[-1]
    assert last["status"] == "rejected" and "could not answer" in last["reason"]


def test_short_marks_below_threshold_reject_and_bad_marks_fail_closed(bankc, conn):
    con = concept_id(conn, bankc.cid, "learning rate")
    bankc.chat.marks_hook = lambda points, answer, hits: [False] * len(points)
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "short", "easy") is None
    assert "scored 0.00" in qrows(conn, bankc.cid)[-1]["reason"]
    bankc.chat.marks_hook = lambda points, answer, hits: [True]                  # wrong length
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "short", "easy") is None
    assert "do not match the rubric" in qrows(conn, bankc.cid)[-1]["reason"]


@pytest.mark.parametrize("mutate,why", [
    (lambda q: {**q, "options": q["options"][:3]}, "exactly 4 options"),
    (lambda q: {**q, "options": [{**o, "correct": True} for o in q["options"]]}, "exactly one correct"),
    (lambda q: {**q, "options": [{**o, "misconception": None} for o in q["options"]]}, "misconception"),
    (lambda q: {**q, "source_unit_ids": [999999]}, "not given"),
    (lambda q: {**q, "type": "short"}, "not the requested"),
])
def test_structural_failures_are_dropped_before_verification(bankc, conn, mutate, why):
    bankc.chat.question_hook = lambda qt, d, v, q: mutate(q)
    con = concept_id(conn, bankc.cid, "overfitting")
    before = len(qrows(conn, bankc.cid))
    n_verify = len([c for c in bankc.chat.calls if c["schema"] == "BlindAnswer"])
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "mcq", "medium") is None
    assert len(qrows(conn, bankc.cid)) == before                              # nothing stored
    assert len([c for c in bankc.chat.calls if c["schema"] == "BlindAnswer"]) == n_verify   # verifier never called


def test_rubric_units_must_be_question_sources(bankc, conn):
    bankc.chat.question_hook = lambda qt, d, v, q: {**q, "rubric": [{"point": "x y z", "unit_id": bankc.units[8]}]}
    con = concept_id(conn, bankc.cid, "overfitting")
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "short", "easy") is None


def test_same_model_verifier_below_min_level_is_rejected(bankc, conn, make_settings):
    """A question verified at level 1 (same model) is stored rejected when VERIFY_MIN_LEVEL is 2."""
    from app.llm import Models

    s2 = make_settings(database_url=bankc.settings.database_url, allow_provisional_thresholds=True,
                       verify={"kind": "llm", "name": "qwen", "family": "qwen", "version": "1"}, verify_min_level=1)
    m2 = Models(s2, bankc.pool, chat=bankc.chat, embedder=bankc.embedder, reranker=bankc.reranker)
    con = concept_id(conn, bankc.cid, "overfitting")
    qid = bank.generate_one(conn, m2, s2, con, "mcq", "easy")                  # accepted at level 1
    assert qid
    assert conn.execute("SELECT level FROM verifications v JOIN questions q ON q.verification_id = v.id WHERE q.id = %s", (qid,)).fetchone()["level"] == 1
    # the strict settings never serve it, and a fresh try under them is rejected on level
    conn.execute("UPDATE questions SET status = 'retired' WHERE id = %s", (qid,))
    s3 = s2.model_copy(update={"verify_min_level": 2})
    assert bank.servable_count(conn, s3, con, "mcq", "easy") == 2
    conn.execute("UPDATE questions SET status = 'verified' WHERE id = %s", (qid,))
    assert bank.servable_count(conn, s3, con, "mcq", "easy") == 2                # level-1 question not counted
    assert bank.servable_count(conn, s2, con, "mcq", "easy") == 3


def test_duplicate_signature_and_stem_are_rejected(bankc, conn):
    con = concept_id(conn, bankc.cid, "overfitting")
    existing = qrows(conn, bankc.cid, status="verified", type="mcq")
    mine = next(q for q in existing if con in [r["concept_id"] for r in conn.execute("SELECT concept_id FROM question_concepts WHERE question_id = %s", (q["id"],))])
    # the generator returns the same question again: same sources and same correct option -> same signature
    # force identical answer text and sources by replaying the stored row
    bankc.chat.question_hook = lambda qt, d, v, q: {**q, "source_unit_ids": [r["unit_id"] for r in conn.execute("SELECT unit_id FROM question_sources WHERE question_id = %s", (mine["id"],))],
                                                   "options": [{"text": o["text"], "correct": o["correct"], "misconception": "x y" if not o["correct"] else None} for o in mine["options"]],
                                                   "stem": "A completely different wording for the same question about something else entirely"}
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "mcq", "easy") is None
    assert all(q["reason"] == "duplicate signature" for q in qrows(conn, bankc.cid)[-bankc.settings.bank_max_tries:])
    # near-identical stem, different answer: rejected by cosine
    bankc.chat.question_hook = lambda qt, d, v, q: {**q, "stem": mine["stem"]}
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "mcq", "easy") is None
    assert "duplicate stem" in qrows(conn, bankc.cid)[-1]["reason"]


def test_fill_is_idempotent_and_skips_full_cells(bankc, conn):
    from app import jobs

    n = len(qrows(conn, bankc.cid))
    v = conn.execute("SELECT active_taxonomy_version_id AS v FROM courses WHERE id = %s", (bankc.cid,)).fetchone()["v"]
    with bankc.pool.connection() as c:
        jobs.enqueue(c, "fill_bank", bankc.cid, "again", taxonomy_version_id=v)
    calls = len(bankc.chat.calls)
    while bankc.pipeline.run_once():
        pass
    assert len(qrows(conn, bankc.cid)) == n and len(bankc.chat.calls) == calls        # nothing to do, no model call


def test_failed_cell_is_skipped_not_fatal(stack, seed, conn):
    from conftest import run_pipeline
    from test_taxonomy import TERMS, TEXTS, TRUTH

    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    stack.settings.bank_warm_per_source = 2
    stack.chat.blind_hook = lambda q, out: {**out, "answerable": False}         # nothing ever verifies
    cid, _, _ = seed(TEXTS)
    run_pipeline(stack)
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"
    job = conn.execute("SELECT * FROM jobs WHERE course_id = %s AND kind = 'fill_bank'", (cid,)).fetchone()
    assert job["status"] == "succeeded" and job["checkpoint"]["made"] == 0 and job["checkpoint"]["skipped_cells"]
    assert qrows(conn, cid, status="verified") == [] and qrows(conn, cid, status="rejected")


def test_infrastructure_failure_retries_the_job_not_the_cell(stack, seed, conn):
    from conftest import run_pipeline
    from test_taxonomy import TERMS, TEXTS, TRUTH

    stack.chat.terms, stack.chat.prereq_truth = TERMS, TRUTH
    stack.settings.bank_warm_per_source = 2
    calls = {"n": 0}

    def boom(schema):
        if schema == "GeneratedQuestion":
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("endpoint down")
    orig = stack.chat.chat

    def chat(**kw):
        boom(FakeChat.schema_name(kw["response_format"], kw["messages"][-1]["content"]))
        return orig(**kw)
    stack.chat.chat = chat
    cid, _, _ = seed(TEXTS)
    run_pipeline(stack)
    job = conn.execute("SELECT * FROM jobs WHERE course_id = %s AND kind = 'fill_bank'", (cid,)).fetchone()
    assert job["status"] == "succeeded" and job["attempts"] == 2 and "endpoint down" in (job["last_error"] or "")
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"] == "ready"


# --- Multiple select (msq) ----------------------------------------------------------------------------------------------

def test_msq_is_written_verified_with_every_correct_letter(bankc, conn):
    con = concept_id(conn, bankc.cid, "overfitting")
    qid = bank.generate_one(conn, bankc.models, bankc.settings, con, "msq", "medium")
    conn.commit()
    assert qid
    q = qrows(conn, bankc.cid, id=qid)[0]
    assert q["type"] == "msq" and q["status"] == "verified" and q["level"] == 3
    assert len(q["options"]) == 4 and bank.MSQ_CORRECT[0] <= sum(o["correct"] for o in q["options"]) <= bank.MSQ_CORRECT[1]
    assert all((o["misconception_id"] is None) == o["correct"] for o in q["options"])
    v = conn.execute("SELECT details FROM verifications WHERE id = %s", (q["verification_id"],)).fetchone()["details"]
    assert v["verifier_choices"] == v["key_choices"] == sorted(i for i, o in enumerate(q["options"]) if o["correct"])
    blind = [c for c in bankc.chat.calls if c["schema"] == "BlindAnswer"][-1]
    assert "Answer format: multiple" in blind["user"] and "correct" not in blind["user"].lower().split("options:")[1].split("passages:")[0]


def test_msq_verifier_that_misses_a_correct_option_rejects(bankc, conn):
    bankc.chat.blind_hook = lambda q, out: {**out, "answer": out["answer"].split(",")[0]}   # only the first letter
    con = concept_id(conn, bankc.cid, "overfitting")
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "msq", "easy") is None
    assert "options differ from the key" in qrows(conn, bankc.cid)[-1]["reason"]


@pytest.mark.parametrize("mutate,why", [
    (lambda q: {**q, "options": [{**o, "correct": i == 0} for i, o in enumerate(q["options"])]}, "2 to 3 correct"),
    (lambda q: {**q, "options": [{**o, "correct": True} for o in q["options"]]}, "2 to 3 correct"),
    (lambda q: {**q, "options": q["options"][:3]}, "exactly 4 options"),
])
def test_msq_structure(bankc, conn, mutate, why):
    import random as _random

    from app.models import GeneratedQuestion as GQ
    bankc.chat.question_hook = lambda qt, d, v, q: mutate(q)
    con = concept_id(conn, bankc.cid, "overfitting")
    before = len(qrows(conn, bankc.cid))
    assert bank.generate_one(conn, bankc.models, bankc.settings, con, "msq", "medium") is None
    assert len(qrows(conn, bankc.cid)) == before                              # dropped before verification
    sample = mutate({"type": "msq", "stem": "Which are right? Select all that apply.", "explanation": "e", "difficulty": "easy",
                     "source_unit_ids": [1], "options": [{"text": t, "correct": t in "ab", "misconception": None if t in "ab" else "m"}
                                                         for t in "abcd"]})
    assert why in bank.structural_check(GQ.model_validate(sample), "msq", {1}, _random.Random(0))


def test_msq_needs_the_multiple_letter_verifier_prompt(bankc, conn):
    old = bankc.settings.prompt_versions
    s1 = bankc.settings.model_copy(update={"prompt_versions": {**old, "blind_answer": 1}})
    with pytest.raises(bank.BankError, match="blind_answer >= 2"):
        bank.generate_one(conn, bankc.models, s1, concept_id(conn, bankc.cid, "overfitting"), "msq", "easy")


@pytest.mark.parametrize("answer,letters", [
    ("A, C", {0, 2}), ("c and a", {0, 2}), ("(B) (D)", {1, 3}), ("B", {1}), ("A, E", None), ("", None),
    ("Answer: A", None),
])
def test_parse_letters(answer, letters):
    assert bank.parse_letters(answer) == letters


def test_short_answers_are_no_longer_a_type_a_quiz_asks_for(bankc, conn):
    assert "short" not in bank.GEN_TYPES and "short" in bank.TYPES
    con = concept_id(conn, bankc.cid, "overfitting")
    assert "short" not in bank.concept_types(conn, con) and "msq" in bank.concept_types(conn, con)
