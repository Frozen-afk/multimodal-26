"""SPEC §7.1, §8.1: query categories, the answer policy per category, provenance and verification of enriched blocks,
the strict fallback when classification fails, generic exact-term evidence, LaTeX through JSON, storage and the API,
answer structure, and the strict path that stays available. Course figures: test_figures.py."""

import json
import re
import sys

import pytest
from conftest import ROOT, concept_id, new_student, pad, run_pipeline

from app import grounding, retrieval
from app.llm import _json_text
from app.retrieval import norm

Q = "What is gradient descent?"
FAR = "How do transformers use attention?"        # names no concept of the course and shares no word with it
EQUATION = "$$\\theta \\leftarrow \\theta - \\eta \\nabla L$$"


def chat(api, bankc, message, **kw):
    r = api.post("/chat", json={"course_id": bankc.cid, "message": message, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def search(stack, q, **kw):
    with stack.pool.connection() as c:
        return retrieval.search(c, stack.models, stack.settings, q, stack.cid, **kw)


def answer_row(conn, ans):
    return conn.execute("SELECT * FROM answers WHERE id = %s", (ans["answer_id"],)).fetchone()


def passive_events(conn, sid):
    return conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s AND kind = 'passive'", (sid,)).fetchone()["n"]


def test_supported_question_is_answered_from_the_course(api, bankc, conn):
    ans = chat(api, bankc, Q)
    assert ans["category"] == "course_supported" and not ans["refused"]
    assert [c["kind"] for c in ans["claims"]] == ["source"] and ans["citations"] and ans["verification_level"] >= 2
    assert answer_row(conn, ans)["category"] == "course_supported"
    r = conn.execute("SELECT r.* FROM retrievals r JOIN answers a ON a.retrieval_id = r.id WHERE a.id = %s", (ans["answer_id"],)).fetchone()
    assert r["category"] == "course_supported" and r["sufficient"] and r["evidence"]["coverage"] == "full"
    assert r["evidence"]["concept_ids"] == [concept_id(conn, bankc.cid, "gradient descent")] and r["evidence"]["strong_unit_ids"]
    assert [c["schema"] for c in bankc.chat.calls if c["schema"] in ("QueryClass", "SufficiencyCheck")] == ["QueryClass"]


def test_mentioned_question_keeps_course_claims_and_enrichment_apart(api, bankc, conn):
    sid = new_student(conn)
    bankc.chat.class_hook = lambda q, out: {**out, "coverage": "brief"}
    bankc.chat.answer_hook = lambda q, p, c: [
        {**c[0], "section": "  Definition "}, {"text": EQUATION, "citation_ids": [next(iter(p))], "kind": "outside", "section": "Derivation"}]
    ans = chat(api, bankc, Q, student_id=sid)
    assert ans["category"] == "course_mentioned" and ans["outside_knowledge_enabled"]
    src, extra = ans["claims"]
    assert (src["kind"], src["section"]) == ("source", "Definition") and src["citation_ids"]
    assert (extra["kind"], extra["section"], extra["text"], extra["citation_ids"]) == ("outside", "Derivation", EQUATION, [])
    cited = conn.execute("SELECT claim_idx FROM claim_citations WHERE answer_id = %s", (ans["answer_id"],)).fetchall()
    assert {c["claim_idx"] for c in cited} == {0}                              # an enriched block never gets a course citation
    stored = conn.execute("SELECT section, disposition FROM answer_claims WHERE answer_id = %s ORDER BY idx", (ans["answer_id"],)).fetchall()
    assert [(s["section"], s["disposition"]) for s in stored] == [("Definition", "source"), ("Derivation", "outside")]
    # learner state comes from the cited course units only
    tagged = {r["concept_id"] for r in conn.execute(
        "SELECT concept_id FROM unit_concepts WHERE unit_id = ANY(%s) AND status = 'accepted'", ([c["unit_id"] for c in ans["citations"]],))}
    seen = {r["concept_id"] for r in conn.execute("SELECT concept_id FROM learner_events WHERE student_id = %s AND kind = 'passive'", (sid,))}
    assert seen == tagged and seen
    # ... and the next question's history carries the course claim, not the enrichment
    bankc.chat.answer_hook = None
    chat(api, bankc, "What is the learning rate?", student_id=sid)
    prompt = [c for c in bankc.chat.calls if c["schema"] == "DraftAnswer"][-1]["user"]
    assert "minimises a loss function" in prompt and "leftarrow" not in prompt


def test_related_question_is_answered_as_outside_the_material(api, bankc, conn):
    sid = new_student(conn)
    bankc.chat.class_hook = lambda q, out: {"coverage": "none", "related": True}
    ans = chat(api, bankc, FAR, student_id=sid)
    assert ans["category"] == "course_related" and not ans["refused"] and ans["claims"]
    assert all(c["kind"] == "outside" and c["citation_ids"] == [] for c in ans["claims"])
    assert ans["citations"] == [] and ans["diagrams"] == [] and ans["micro_check"] is None and ans["verification_level"] == 0
    assert conn.execute("SELECT count(*) AS n FROM claim_citations WHERE answer_id = %s", (ans["answer_id"],)).fetchone()["n"] == 0
    assert passive_events(conn, sid) == 0
    assert "(none)" in [c for c in bankc.chat.calls if c["schema"] == "DraftAnswer"][-1]["user"]      # no course passage reaches the generator
    # a generator that cites anyway is not believed
    bankc.chat.answer_hook = lambda q, p, c: [{"text": "Invented.", "citation_ids": [bankc.units[2]], "kind": "source"}]
    again = chat(api, bankc, FAR + " Again?", student_id=sid)
    assert [c["kind"] for c in again["claims"]] == ["outside"] and again["citations"] == []


def test_off_topic_question_is_refused(api, bankc, conn):
    sid = new_student(conn)
    ans = chat(api, bankc, "Who won the 1966 FIFA World Cup?", student_id=sid)
    assert ans["category"] == "off_topic" and ans["refused"] and ans["refusal_reason"] == "insufficient_evidence"
    assert ans["claims"] == [] and ans["nearest"] == [] and ans["micro_check"] is None and passive_events(conn, sid) == 0
    assert not [c for c in bankc.chat.calls if c["schema"] == "DraftAnswer"]                           # nothing was generated
    assert answer_row(conn, ans)["category"] == "off_topic"


def test_exact_term_evidence_survives_a_low_reranker_score(bankc, conn):
    gd = concept_id(conn, bankc.cid, "gradient descent")
    alias = conn.execute("SELECT aliases FROM concepts WHERE id = %s", (gd,)).fetchone()["aliases"]
    assert "GD" in alias
    bankc.reranker.score = lambda q, texts: [0.0] * len(texts)                 # the cross-encoder likes nothing
    bankc.chat.class_hook = lambda q, out: {"coverage": "none", "related": False}   # and the verifier sees no coverage
    strict = search(bankc, "Tell me about GD")
    assert not strict.sufficient and strict.category is None                   # strict path: refused on the score alone
    r = search(bankc, "Tell me about GD", enrich=True)
    assert r.category == "course_mentioned" and r.sufficient                   # the course names the term: brief, not none
    assert bankc.units[2] in r.strong and bankc.units[8] in r.strong           # canonical name and alias, two pages
    assert set(r.strong) <= r.unit_ids
    rows = {x["unit_id"]: x for x in conn.execute("SELECT * FROM retrieval_results WHERE retrieval_id = %s", (r.id,))}
    assert all(rows[u]["final_rank"] is not None and rows[u]["rerank_score"] == 0.0 for u in r.strong)
    # without a named term a low score still means no course evidence
    none = search(bankc, FAR, enrich=True)
    assert none.category == "off_topic" and not none.sufficient and none.strong == []


def test_contradicted_block_is_dropped_and_unsupported_becomes_enrichment(api, bankc, conn):
    bankc.chat.answer_hook = lambda q, p, c: [c[0], {**c[0], "text": "Second."}, {**c[0], "text": "Third."}]
    bankc.chat.verdict_hook = lambda claims, v: [v[0], {"idx": 1, "verdict": "contradicted", "supporting_unit_ids": []},
                                                 {"idx": 2, "verdict": "unsupported", "supporting_unit_ids": []}]
    ans = chat(api, bankc, Q)
    assert [(c["kind"], c["text"]) for c in ans["claims"]][1:] == [("outside", "Third.")] and len(ans["claims"]) == 2
    stored = conn.execute("SELECT disposition FROM answer_claims WHERE answer_id = %s ORDER BY idx", (ans["answer_id"],)).fetchall()
    assert [s["disposition"] for s in stored] == ["source", "dropped", "outside"]


def test_answer_without_a_supported_block_is_not_presented_as_course_material(api, bankc, conn):
    sid = new_student(conn)
    bankc.chat.verdict_hook = lambda claims, v: [{**x, "verdict": "unsupported", "supporting_unit_ids": []} for x in v]
    ans = chat(api, bankc, Q, student_id=sid)
    assert ans["category"] == "course_related" and not ans["refused"] and ans["citations"] == [] and ans["diagrams"] == []
    assert {c["kind"] for c in ans["claims"]} == {"outside"} and passive_events(conn, sid) == 0
    assert answer_row(conn, ans)["category"] == "course_related"
    # nothing at all to show is still a refusal
    bankc.chat.answer_hook = lambda q, p, c: []
    assert chat(api, bankc, Q + " Once more?", student_id=sid)["refusal_reason"] == "no_supported_claims"


def test_strict_chat_stays_available(api, bankc, conn):
    bankc.settings.tutor_enrichment = False
    ans = chat(api, bankc, Q)
    assert ans["category"] is None and not ans["outside_knowledge_enabled"] and [c["kind"] for c in ans["claims"]] == ["source"]
    bankc.chat.class_hook = lambda q, out: {"coverage": "none", "related": True}       # must not even be asked
    off = chat(api, bankc, FAR)
    assert off["refused"] and off["category"] is None and off["refusal_reason"] == "insufficient_evidence"
    assert not [c for c in bankc.chat.calls if c["schema"] == "QueryClass"]
    assert answer_row(conn, ans)["category"] is None


# --- LaTeX: backslashes survive model output -> JSON parsing -> database -> API (frontend half: answerView.test.tsx) ---

# What a model writes when it does not double its backslashes. `\n`, `\t`, `\f`, `\b`, `\r` are valid JSON escapes, so
# without care `\nabla` parses as a line break + "abla". The first `\n` is a real line break in ordinary text.
RAW_LATEX = (r'{"claims": [{"section": "S", "text": "Line one.\nNext: $\nabla L \neq 0$, $\nu$, $\theta$, $\rho$ and '
             r'$$\frac{\alpha}{2} \times \beta$$\tend", "citation_ids": [], "kind": "outside"}]}')
LATEX = "Line one.\nNext: $\\nabla L \\neq 0$, $\\nu$, $\\theta$, $\\rho$ and $$\\frac{\\alpha}{2} \\times \\beta$$\tend"


def test_json_text_keeps_latex_and_leaves_ordinary_text_alone():
    def parsed(raw):
        return json.loads(_json_text(raw))["a"]
    assert parsed(r'{"a": "$\nabla f \neq \nu$"}') == "$\\nabla f \\neq \\nu$"
    assert parsed(r'{"a": "$\\nabla f \\neq \\nu$"}') == "$\\nabla f \\neq \\nu$"            # already correct: unchanged
    assert parsed(r'{"a": "$$\na = b\n$$"}') == "$$\na = b\n$$"                                 # a line break inside math stays one
    assert parsed(r'{"a": "one\nabla two\ttheta \neq"}') == "one\nabla two\ttheta \neq"         # outside math: nothing is touched
    assert parsed(r'{"a": "costs $5 and\nnot $6", "b": "$\nu$"}') == "costs $5 and\nnot $6"    # prices are not math
    assert parsed(r'{"a": "Costs $5 today.\nu: $\nu \to \tau$ and $6\ne $7"}') == "Costs $5 today.\nu: $\\nu \\to \\tau$ and $6\ne $7"
    assert parsed(r'{"a": "\alpha \sum \underline{x}"}') == "\\alpha \\sum \\underline{x}"      # invalid escapes are doubled anywhere
    valid = '{"a": "x\\\\y \\" \\n \\u00e9"}'
    assert _json_text(valid) == valid


@pytest.mark.parametrize("raw", [RAW_LATEX, RAW_LATEX.replace("\\", "\\\\").replace("\\\\nNext", "\\nNext").replace("\\\\tend", "\\tend")],
                         ids=["single backslashes", "doubled backslashes"])
def test_latex_survives_parsing_storage_and_the_api(api, bankc, conn, raw):
    bankc.chat.raw_hook = lambda name: raw if name == "DraftAnswer" else None
    r = api.post("/chat", json={"course_id": bankc.cid, "message": Q})
    assert r.json()["claims"][0]["text"] == LATEX
    assert json.dumps(LATEX)[1:-1] in r.text                                                   # the wire form is plain JSON escaping
    aid = r.json()["answer_id"]
    assert conn.execute("SELECT text FROM answer_claims WHERE answer_id = %s", (aid,)).fetchone()["text"] == LATEX
    run = conn.execute("SELECT m.output FROM answers a JOIN model_runs m ON m.id = a.generator_run_id WHERE a.id = %s", (aid,)).fetchone()
    assert run["output"]["claims"][0]["text"] == LATEX


# --- enriched-claim verification ---------------------------------------------------------------------------------

def outside(text, section="Extra"):
    return {"text": text, "citation_ids": [], "kind": "outside", "section": section}


def claim_rows(conn, ans):
    return conn.execute("SELECT * FROM answer_claims WHERE answer_id = %s ORDER BY idx", (ans["answer_id"],)).fetchall()


def test_only_verified_enrichment_is_shown(api, bankc, conn):
    bankc.chat.answer_hook = lambda q, p, c: [c[0], outside("Fine."), outside("Unsure."), outside("Wrong."), outside("No verdict."),
                                              outside("Two verdicts.")]
    bankc.chat.fact_hook = lambda claims, v: [v[0], {"idx": 1, "verdict": "unsupported"}, {"idx": 2, "verdict": "contradicted"},
                                              v[4], v[4], {"idx": 9, "verdict": "supported"}]
    ans = chat(api, bankc, Q)
    assert [(c["kind"], c["text"]) for c in ans["claims"]] == [("source", ans["claims"][0]["text"]), ("outside", "Fine.")]
    kept = ans["claims"][1]
    assert kept["citation_ids"] == [] and kept["verification_level"] == 3 and ans["category"] == "course_supported"
    rows = claim_rows(conn, ans)
    assert [(r["disposition"], r["enrichment_verdict"]) for r in rows] == [
        ("source", None), ("outside", "supported"), ("dropped", "unsupported"), ("dropped", "contradicted"),
        ("dropped", "unsupported"), ("dropped", "unsupported")]                 # missing and duplicated verdicts fail closed
    [vid] = {r["enrichment_verification_id"] for r in rows[1:]}
    v = conn.execute("SELECT * FROM verifications WHERE id = %s", (vid,)).fetchone()
    a = answer_row(conn, ans)
    assert v["target_kind"] == "enriched_claims" and v["level"] == 3 and not v["passed"] and vid != a["verification_id"]
    assert v["generator_run_id"] == a["generator_run_id"] and v["verifier_run_id"] not in (
        a["generator_run_id"], conn.execute("SELECT verifier_run_id AS r FROM verifications WHERE id = %s", (a["verification_id"],)).fetchone()["r"])
    assert v["details"]["verdicts"] == [{"idx": i, "verdict": r["enrichment_verdict"]} for i, r in enumerate(rows) if i]
    # one separate call, and it saw the general-knowledge claims only
    [call] = [c for c in bankc.chat.calls if c["schema"] == "FactVerdicts"]
    assert "Claim idx 0: Fine." in call["user"] and "Claim idx 4: Two verdicts." in call["user"] and ans["claims"][0]["text"] not in call["user"].split("Statements:")[1]
    assert conn.execute("SELECT count(*) AS n FROM claim_citations WHERE answer_id = %s AND claim_idx > 0", (ans["answer_id"],)).fetchone()["n"] == 0


@pytest.mark.parametrize("reply", ["not json", '{"verdicts": [{"idx": 0, "verdict": "probably"}]}', TimeoutError("verifier timed out")],
                         ids=["invalid json", "invalid verdict", "timeout"])
def test_unusable_enrichment_check_drops_the_enrichment_and_keeps_the_course_answer(api, bankc, conn, reply):
    def raw(name):
        if name == "FactVerdicts":
            if isinstance(reply, Exception):
                raise reply
            return reply
    bankc.chat.raw_hook = raw
    bankc.chat.answer_hook = lambda q, p, c: [c[0], outside("Extra fact.")]
    ans = chat(api, bankc, Q)
    assert [c["kind"] for c in ans["claims"]] == ["source"] and ans["category"] == "course_supported" and ans["citations"]
    row = claim_rows(conn, ans)[1]
    assert (row["disposition"], row["enrichment_verdict"], row["enrichment_verification_id"]) == ("dropped", "unsupported", None)
    # a question the course does not cover has nothing left to show: refused, never answered unchecked
    bankc.chat.class_hook = lambda q, out: {"coverage": "none", "related": True}
    bankc.chat.answer_hook = None
    off = chat(api, bankc, FAR)
    assert off["refused"] and off["refusal_reason"] == "no_supported_claims" and off["claims"] == []


def test_enrichment_that_repeats_a_course_claim_is_not_shown_twice(api, bankc, conn):
    bankc.chat.answer_hook = lambda q, p, c: [c[0], outside("  " + c[0]["text"].upper()), outside("New."), outside("new."),
                                              outside("$x^2$"), outside("$x_2$")]
    ans = chat(api, bankc, Q)
    assert [c["text"] for c in ans["claims"]][1:] == ["New.", "$x^2$", "$x_2$"]            # formulas differ by punctuation: both kept
    assert [r["enrichment_verdict"] for r in claim_rows(conn, ans)] == [None, None, "supported", None, "supported", "supported"]   # repeats are not even checked


def test_enrichment_has_no_learner_or_assessment_effect(api, bankc, conn):
    sys.path.insert(0, str(ROOT / "eval"))
    import rag_eval

    def state():
        tables = ("questions", "question_sources", "question_concepts", "misconceptions", "assessments", "attempts",
                  "learner_events", "student_concepts", "content_units", "unit_concepts")
        return {t: conn.execute(f"SELECT count(*) AS n, max(id) AS m FROM {t}" if t in ("questions", "attempts", "learner_events", "content_units")
                                else f"SELECT count(*) AS n FROM {t}").fetchone() for t in tables}
    sid = new_student(conn)
    before = state()
    bankc.chat.class_hook = lambda q, out: {"coverage": "none", "related": True}
    ans = chat(api, bankc, FAR, student_id=sid)                                # verified general knowledge, nothing from the course
    assert ans["category"] == "course_related" and ans["claims"] and ans["claims"][0]["verification_level"] == 3
    conn.commit()
    assert state() == before and ans["micro_check"] is None
    text = ans["claims"][0]["text"]
    for table, col in (("questions", "stem"), ("questions", "explanation"), ("content_units", "text"), ("misconceptions", "description")):
        assert conn.execute(f"SELECT count(*) AS n FROM {table} WHERE {col} LIKE %s", (f"%{text}%",)).fetchone()["n"] == 0
    # an answer with both kinds: exposure and the micro-check come from the cited course units only
    bankc.chat.class_hook = None
    bankc.chat.answer_hook = lambda q, p, c: [c[0], outside("Verified extra about overfitting and the learning rate.")]
    both = chat(api, bankc, Q, student_id=sid)
    assert [c["kind"] for c in both["claims"]] == ["source", "outside"]
    cited = {r["concept_id"] for r in conn.execute(
        "SELECT concept_id FROM unit_concepts WHERE unit_id = ANY(%s) AND status = 'accepted'", ([c["unit_id"] for c in both["citations"]],))}
    seen = {r["concept_id"] for r in conn.execute("SELECT concept_id FROM learner_events WHERE student_id = %s", (sid,))}
    assert seen == cited and {concept_id(conn, bankc.cid, n) for n in ("overfitting", "learning rate")}.isdisjoint(seen)
    asked = {r["concept_id"] for r in conn.execute(
        "SELECT qc.concept_id FROM attempts a JOIN question_concepts qc ON qc.question_id = a.question_id WHERE a.student_id = %s", (sid,))}
    assert asked <= cited                                                      # the micro-check is on a cited course concept
    assert conn.execute("SELECT count(*) AS n FROM questions").fetchone()["n"] == before["questions"]["n"]     # no question was generated from it
    # the bank, built before any chat, and the strict evaluation path never classify or enrich
    bankc.chat.calls.clear()
    bankc.chat.answer_hook = None
    rec = rag_eval.run_question(bankc.pool, bankc.models, bankc.settings, bankc.cid,
                                {"id": "q", "type": "definition", "question": Q, "gold": []}, "full", {}, False)
    assert rec["n_claims"] == 1 and not {"QueryClass", "FactVerdicts"} & {c["schema"] for c in bankc.chat.calls}
    last = conn.execute("SELECT a.category, r.category AS rc, r.evidence FROM answers a JOIN retrievals r ON r.id = a.retrieval_id"
                        " ORDER BY a.id DESC LIMIT 1").fetchone()
    assert (last["category"], last["rc"], last["evidence"]) == (None, None, None)


def test_bank_and_taxonomy_are_built_without_classification_or_enrichment(bankc):
    assert bankc.settings.tutor_enrichment
    assert not {"QueryClass", "FactVerdicts"} & {c["schema"] for c in bankc.chat.calls}


# --- fail-safe classification ------------------------------------------------------------------------------------

@pytest.mark.parametrize("reply", ["I think this is about the course.", '{"coverage": "partly", "related": true}',
                                   '{"category": "course_related"}', TimeoutError("classifier timed out")],
                         ids=["invalid json", "unknown class", "wrong shape", "timeout"])
def test_failed_classification_falls_back_to_strict_course_only(api, bankc, conn, reply):
    def raw(name):
        if name == "QueryClass":
            if isinstance(reply, Exception):
                raise reply
            return reply
    bankc.chat.raw_hook = raw
    bankc.chat.answer_hook = lambda q, p, c: [*c, outside("General knowledge that strict mode never shows.")]
    sid = new_student(conn)
    ans = chat(api, bankc, Q, student_id=sid)
    assert ans["category"] is None and not ans["outside_knowledge_enabled"] and not ans["refused"]
    assert [c["kind"] for c in ans["claims"]] == ["source"] and ans["citations"]
    schemas = [c["schema"] for c in bankc.chat.calls]
    assert "SufficiencyCheck" in schemas and "FactVerdicts" not in schemas          # the strict check ran, nothing was enriched
    assert [c for c in bankc.chat.calls if c["schema"] == "DraftAnswer"][-1]["user"].count("Question:") == 1
    r = conn.execute("SELECT r.* FROM retrievals r JOIN answers a ON a.retrieval_id = r.id WHERE a.id = %s", (ans["answer_id"],)).fetchone()
    assert r["category"] is None and r["sufficient"] and r["evidence"]["classification"] == "failed"
    assert claim_rows(conn, ans)[-1]["disposition"] == "dropped"
    # a question the course does not cover is refused: never course_related, never answered from general knowledge
    far = chat(api, bankc, FAR, student_id=sid)
    assert far["refused"] and far["category"] is None and far["refusal_reason"] == "insufficient_evidence" and far["claims"] == []
    # exact-term protection is part of enrichment: the strict fallback protects nothing
    bankc.reranker.score = lambda q, texts: [0.0] * len(texts)
    low = search(bankc, "Tell me about GD", enrich=True)
    assert low.category is None and low.strong == [] and not low.sufficient


# --- generic exact-term protection --------------------------------------------------------------------------------

@pytest.fixture
def extra(bankc, seed, conn):
    """Material the taxonomy knows nothing about (no entry in TERMS), plus look-alikes that must never be evidence:
    a retired unit, a unit of a source that is not ready, and a unit of another course."""
    _, sid, units = seed([
        pad("Simulated-Annealing accepts a worse state with a probability that falls as the temperature drops."),
        "Backtracking\n" + pad("The method undoes the last choice when a partial solution cannot be completed."),
        pad("Particle swarm methods move many candidate points through the space at once."),
        *("Overview\n" + pad(f"Routine notes, part {w}.") for w in ("one", "two", "three", "four"))], bankc.cid)
    _, unready, _ = seed([pad("Ant colony optimisation lays pheromone trails on good paths.")], bankc.cid)
    seed([pad("Simulated annealing and ant colony optimisation and particle swarm, in another course."), "Backtracking\n" + pad("Other course.")])
    run_pipeline(bankc)
    conn.execute("UPDATE content_units SET retired_at = now() WHERE id = %s", (units[2],))
    conn.execute("UPDATE sources SET state = 'failed' WHERE id = %s", (unready,))
    conn.execute("UPDATE sources SET filename = 'Search_Methods-2.PDF' WHERE id = %s", (sid,))
    conn.commit()
    bankc.reranker.score = lambda q, texts: [0.0] * len(texts)                       # the cross-encoder likes nothing
    bankc.chat.class_hook = lambda q, out: {"coverage": "none", "related": False}    # and the verifier sees no coverage
    bankc.extra, bankc.extra_sid = units, sid
    return bankc


def test_exact_phrase_heading_and_title_are_protected_without_a_taxonomy_entry(extra, conn):
    u = extra.extra
    names = {norm(n) for r in conn.execute("SELECT name, aliases FROM concepts") for n in [r["name"], *r["aliases"]]}
    assert not names & {"simulated annealing", "backtracking"}                       # the taxonomy never extracted these
    for query, unit, term in (("what is SIMULATED   annealing?", u[0], "simulated annealing"),       # FTS phrase: case, hyphen, spacing
                              ('Explain "Simulated Annealing" please', u[0], "simulated annealing"),  # quoted phrase
                              ("Explain back-tracking? No: Backtracking!", u[1], "backtracking")):    # heading line
        r = search(extra, query, enrich=True)
        assert r.strong == [unit] and (r.category, r.sufficient) == ("course_mentioned", True), query
        ev = conn.execute("SELECT evidence FROM retrievals WHERE id = %s", (r.id,)).fetchone()["evidence"]
        assert ev["exact_terms"] == [term] and ev["concept_ids"] == [] and ev["coverage"] == "none"
        assert not search(extra, query).sufficient                                    # strict path: unchanged, refused
    title = search(extra, "What does Search Methods 2 cover?", enrich=True)
    in_source = {r["id"] for r in conn.execute("SELECT id FROM content_units WHERE source_id = %s", (extra.extra_sid,))}
    assert len(title.strong) == retrieval.STRONG_KEEP and set(title.strong) <= in_source and title.category == "course_mentioned"
    # a heading the course repeats on many units is generic, and one word of a phrase is not the phrase
    assert search(extra, "Show me an overview", enrich=True).strong == []
    assert search(extra, "Is annealing simulated?", enrich=True).strong == []
    assert search(extra, "What is the annealing schedule?", enrich=True).category == "off_topic"


def test_exact_term_evidence_prevents_an_incorrect_refusal(api, extra, conn):
    sentence = "Simulated-Annealing accepts a worse state with a probability that falls as the temperature drops."
    extra.chat.answer_hook = lambda q, p, c: [{"text": sentence, "citation_ids": [extra.extra[0]], "kind": "source"}]
    ans = chat(api, extra, "What is simulated annealing?")
    assert not ans["refused"] and ans["category"] == "course_mentioned"
    assert [c["unit_id"] for c in ans["citations"]] == [extra.extra[0]] and ans["claims"][0]["kind"] == "source"
    extra.settings.tutor_enrichment = False                                           # without the protection: refused
    assert chat(api, extra, "What is simulated annealing?")["refusal_reason"] == "insufficient_evidence"


def test_retired_unready_and_other_course_units_are_never_protected(extra, conn):
    for query in ("What is particle swarm?", "Explain ant colony optimisation"):       # retired unit; source not ready
        r = search(extra, query, enrich=True)
        assert r.strong == [] and r.category == "off_topic" and not r.sufficient, query
    other = {r["id"] for r in conn.execute("SELECT id FROM content_units WHERE course_id <> %s", (extra.cid,))}
    for query in ("what is simulated annealing?", "Explain backtracking", "What does Search Methods 2 cover?"):
        r = search(extra, query, enrich=True)
        candidates = {x["unit_id"] for x in conn.execute("SELECT unit_id FROM retrieval_results WHERE retrieval_id = %s", (r.id,))}
        assert r.strong and not (candidates | set(r.strong)) & (other | {extra.extra[2]})
    # a source scope is an access filter too: evidence outside it is not found
    scoped = search(extra, "what is simulated annealing?", scope={"source_ids": [extra.sid]}, enrich=True)
    assert scoped.strong == [] and scoped.category == "off_topic"
    # once the only matching unit is retired the question is refused again
    conn.execute("UPDATE content_units SET retired_at = now() WHERE id = %s", (extra.extra[0],))
    conn.commit()
    gone = search(extra, "what is simulated annealing?", enrich=True)
    assert gone.strong == [] and gone.category == "off_topic"


# --- answer structure ---------------------------------------------------------------------------------------------

def test_tutor_prompt_asks_for_depth_that_follows_the_question(bankc):
    assert bankc.settings.prompt_versions["tutor_answer"] == 2
    system = bankc.models.registry.prompts["tutor_answer"][1].split("===USER===")[0]
    for rule in ("Depth follows the question", "no required number of blocks, sections or bullet points", "No filler",
                 "Use a section only when it helps", "Never restate, paraphrase or summarise in an \"outside\" block",
                 "The explanation must be complete"):
        assert rule in system, rule
    assert not re.search(r"\b(at least|at most|exactly|minimum|maximum)\b[^.\n]*\b(\d+|two|three|four|five)\b[^.\n]*\b(blocks?|sections?|bullets?|points?|sentences?|words?)\b", system, re.I)
    assert not any(k in "".join(grounding.POLICY.values()).lower() for k in ("at least", "sections", "bullet"))


def test_answers_keep_the_generators_structure_without_padding(api, bankc, conn):
    one = chat(api, bankc, Q)                                                         # a direct question: one block, no heading
    assert [(c["kind"], c["section"]) for c in one["claims"]] == [("source", "")]
    assert [r["idx"] for r in claim_rows(conn, one)] == [0]                            # nothing was added or stored beside it
    bankc.chat.answer_hook = lambda q, p, c: [{**c[0], "section": "Definition"}, outside("Step one.", "Derivation"),
                                              outside("Step two.", "Derivation"), {**c[0], "section": "Example"}]
    deep = chat(api, bankc, Q + " Derive it.")
    assert [(c["kind"], c["section"], c["text"] == one["claims"][0]["text"]) for c in deep["claims"]] == [
        ("source", "Definition", True), ("outside", "Derivation", False), ("outside", "Derivation", False), ("source", "Example", True)]
