"""SPEC §8.2: tutor answers as typed lessons. Optional parts in reading order, depth that follows the question,
claim-level verification under section-level prose, the post-verification repair, typed math blocks (LaTeX through
JSON, storage and the API; KaTeX validation, one isolated repair, plain-language fallback), diagram walkthroughs on
trusted figure units, and the isolation of additional knowledge. Nothing here names a subject in application code: the
course text below is test data. Frontend half: lessonView.test.tsx."""

import json
import re
import shutil
import sys
from typing import get_args

import pytest
from conftest import ROOT, concept_id, new_student
from fakes import make_pdf

from app import grounding
from app.config import DEFAULT_KATEX_DIR
from app.mathcheck import KatexChecker, MathUnavailable
from app.models import DraftLesson, SectionType

Q = "What is gradient descent?"
FAR = "How do transformers use attention?"
SRC = "Gradient descent minimises a loss function."         # words of the top passage: the fake verifier supports it
PARTS = get_args(SectionType)
PROSE = [p for p in PARTS if p not in ("equations", "diagram_walkthroughs")]


def src(p, text=SRC):
    return {"text": text, "citation_ids": [next(iter(p))], "kind": "source"}


def out(text):
    return {"text": text, "citation_ids": [], "kind": "outside"}


def eq(latex, explanation="It says something.", kind="outside", symbols=(), mode="display", citation_ids=()):
    return {"latex": latex, "explanation": explanation, "symbols": [{"symbol": s, "meaning": m} for s, m in symbols],
            "mode": mode, "kind": kind, "citation_ids": list(citation_ids)}


def chat(api, st, message=Q, **kw):
    if "student_id" in kw:
        api.act_as(kw["student_id"])   # chat only reaches the caller's own learner profile
    r = api.post("/chat", json={"course_id": st.cid, "message": message, "response_mode": "deep", **kw})
    assert r.status_code == 200, r.text
    return r.json()


def teach(api, st, build, message=Q, **kw):
    """Chat with a generator that writes the lesson `build(passages, figures)` returns."""
    st.chat.lesson_hook = lambda q, p, f, lesson: build(p, f)
    return chat(api, st, message, **kw)


def by_text(*, bad=(), verdict="contradicted"):
    """Verifier hook: a claim whose text contains a `bad` marker gets `verdict`; every other claim is supported."""
    def hook(claims, default):
        return [{"idx": c["idx"], "verdict": verdict, "supporting_unit_ids": []} if any(b in c["text"] for b in bad)
                else {"idx": c["idx"], "verdict": "supported", "supporting_unit_ids": c["cited"]} for c in claims]
    return hook


def facts(*, bad=()):
    return lambda claims, default: [{"idx": i, "verdict": "unsupported" if any(b in t for b in bad) else "supported"} for i, t in claims]


def calls(st, schema):
    return [c for c in st.chat.calls if c["schema"] == schema]


def claim_rows(conn, ans):
    return conn.execute("SELECT * FROM answer_claims WHERE answer_id = %s ORDER BY idx", (ans["answer_id"],)).fetchall()


def answer_row(conn, ans):
    return conn.execute("SELECT * FROM answers WHERE id = %s", (ans["answer_id"],)).fetchone()


def run_row(conn, run_id):
    return conn.execute("SELECT m.role, m.status, p.name FROM model_runs m JOIN prompts p ON p.id = m.prompt_id WHERE m.id = %s",
                        (run_id,)).fetchone()


def section(ans, kind):
    return next(s for s in ans["lesson"]["sections"] if s["type"] == kind)


# --- lesson structure ---------------------------------------------------------------------------------------------

def test_broad_question_gets_a_lesson_of_connected_sections(api, bankc, conn):
    ans = teach(api, bankc, lambda p, f: {
        "next_topics": [out("Study the step size next.")],                      # written out of order on purpose
        "core_explanation": [src(p, "Stepping against the gradient minimises the loss."), src(p, "It minimises the loss function."),
                             out("Each step is small."), out("Many steps are needed."), src(p, "The gradient of the loss.")],
        "intuition": [out("Think of walking downhill in fog.")],
        "direct_answer": [src(p)],
        "common_confusions": [out("It does not always find the lowest point.")]})
    assert ans["category"] == "course_supported" and not ans["refused"]
    lesson = ans["lesson"]
    assert [s["type"] for s in lesson["sections"]] == ["direct_answer", "intuition", "core_explanation", "common_confusions", "next_topics"]
    # consecutive claims of one provenance are one piece of prose; course material and additional knowledge never share one
    assert section(ans, "core_explanation")["blocks"] == [
        {"kind": "source", "claims": [2, 3]}, {"kind": "outside", "claims": [4, 5]}, {"kind": "source", "claims": [6]}]
    numbered = [n for s in lesson["sections"] for b in s["blocks"] for n in b["claims"]]
    assert numbered == list(range(len(ans["claims"])))                           # every shown claim is in exactly one block
    for s in lesson["sections"]:
        assert not s["repaired"] and s["equations"] == [] and s["diagrams"] == []
        for b in s["blocks"]:
            for n in b["claims"]:
                c = ans["claims"][n]
                assert (c["kind"], c["section"]) == (b["kind"], s["type"])
                assert bool(c["citation_ids"]) == (b["kind"] == "source") and c["verification_level"] == 3
    assert lesson["repair_run_id"] is None and not calls(bankc, "RepairedLesson") and not calls(bankc, "RepairedMath")
    row = answer_row(conn, ans)
    assert row["lesson"] == lesson and row["repair_run_id"] is None
    assert [r["section"] for r in claim_rows(conn, ans)] == [c["section"] for c in ans["claims"]]
    # verification stayed claim-level: one verdict per course claim, one per general-knowledge claim
    assert len(re.findall(r"^Claim idx \d+:", calls(bankc, "ClaimVerdicts")[-1]["user"], re.M)) == 4
    assert len(re.findall(r"^Claim idx \d+:", calls(bankc, "FactVerdicts")[-1]["user"], re.M)) == 5


def test_narrow_question_stays_one_short_answer(api, bankc, conn):
    ans = chat(api, bankc)
    assert ans["lesson"] == {"repair_run_id": None, "sections": [
        {"type": "direct_answer", "blocks": [{"kind": "source", "claims": [0]}], "equations": [], "diagrams": [], "repaired": False}]}
    assert [(c["kind"], c["section"]) for c in ans["claims"]] == [("source", "direct_answer")]
    assert [r["idx"] for r in claim_rows(conn, ans)] == [0]                      # nothing was added or stored beside it
    assert not {"RepairedLesson", "RepairedMath", "FactVerdicts"} & {c["schema"] for c in bankc.chat.calls}
    assert bankc.math.calls == []                                                # no formula, no KaTeX run


@pytest.mark.parametrize("part", PROSE)
def test_every_part_is_optional_and_stands_alone(api, bankc, part):
    ans = teach(api, bankc, lambda p, f: {part: [src(p), out("One more thing.")]})
    assert ans["lesson"]["sections"] == [{"type": part, "blocks": [{"kind": "source", "claims": [0]}, {"kind": "outside", "claims": [1]}],
                                          "equations": [], "diagrams": [], "repaired": False}]
    assert [c["section"] for c in ans["claims"]] == [part, part]


def test_parts_with_nothing_shown_are_left_out_and_empty_lessons_are_refused(api, bankc, conn):
    assert list(DraftLesson.model_fields) == list(PARTS) == list(grounding.SECTIONS)        # the contract is the reading order
    assert DraftLesson().model_dump() == {p: [] for p in PARTS}                             # every part defaults to empty
    bankc.chat.verdict_hook = by_text(bad=["WRONG"])
    ans = teach(api, bankc, lambda p, f: {"direct_answer": [src(p)], "examples": [src(p, "WRONG example.")],
                                          "limitations": [src(p, "WRONG limit one."), src(p, "WRONG limit two.")]})
    assert [s["type"] for s in ans["lesson"]["sections"]] == ["direct_answer"] and len(ans["claims"]) == 1
    assert [r["disposition"] for r in claim_rows(conn, ans)] == ["source", "dropped", "dropped", "dropped"]
    assert not calls(bankc, "RepairedLesson")                                    # nothing is left in those parts to reword
    empty = teach(api, bankc, lambda p, f: {}, Q + " Again?")
    assert empty["refused"] and empty["refusal_reason"] == "no_supported_claims" and empty["lesson"] is None
    off = chat(api, bankc, "Who won the 1966 FIFA World Cup?")
    assert off["refused"] and off["lesson"] is None
    bankc.settings.tutor_enrichment = False                                      # strict chat: claims only, no lesson
    strict = chat(api, bankc)
    assert strict["lesson"] is None and strict["claims"][0]["section"] == "" and answer_row(conn, strict)["lesson"] is None


def test_brief_is_a_short_overview_and_detailed_is_the_whole_lesson(api, bankc):
    def build(p, f):
        return {"direct_answer": [src(p), out("It is an optimisation method."), out("It moves step by step."), out("Fourth line.")],
                "intuition": [out("Think of walking downhill in fog.")],
                "core_explanation": [src(p, "Stepping against the gradient minimises the loss."), out("Each step is small."),
                                     out("Many steps are needed."), out("The size of a step matters.")],
                "working_steps": [out("Start somewhere."), out("Compute the slope.")],
                "examples": [out("From 4, one step of 0.5 times 2 gives 3."), out("A second example.")],
                "comparisons": [out("It differs from a closed-form solution.")],
                "limitations": [out("It can stop at a local minimum.")],
                "common_confusions": [out("It does not always find the lowest point.")],
                "exam_summary": [out("Remember the update direction.")],
                "next_topics": [out("Study the step size next."), out("Then momentum.")]}
    brief = teach(api, bankc, build, response_mode="brief")
    brief_call = calls(bankc, "DraftLesson")[-1]["user"]
    deep = teach(api, bankc, build, Q + " In detail?", response_mode="deep")
    deep_call = calls(bankc, "DraftLesson")[-1]["user"]
    assert "Response mode: brief" in brief_call and "Brief = an overview" in brief_call
    assert "Response mode: deep" in deep_call and "Detailed = a complete lesson" in deep_call
    kept = {s["type"]: sum(len(b["claims"]) for b in s["blocks"]) for s in brief["lesson"]["sections"]}
    assert set(kept) <= set(grounding.BRIEF_PARTS)
    assert all(n <= grounding.BRIEF_PARTS[t] for t, n in kept.items())
    assert len(brief["claims"]) <= sum(grounding.BRIEF_PARTS.values())
    full = {s["type"] for s in deep["lesson"]["sections"]}
    assert {"intuition", "working_steps", "comparisons", "limitations", "common_confusions", "exam_summary"} <= full
    assert len(deep["claims"]) > 2 * len(brief["claims"])


def test_tutor_prompt_teaches_beginners_and_sets_no_fixed_shape(bankc):
    assert bankc.settings.prompt_versions["tutor_answer"] == 5
    system = bankc.models.registry.prompts["tutor_answer"][1].split("===USER===")[0]
    for rule in ("Every part is optional", "Never fill a part to make the lesson look complete", "Depth follows the question",
                 "A narrow question", "from first principles", "define every term before you use it", "No filler",
                 "no required number of parts or points", "form one connected explanation",
                 "Never write a formula, LaTeX or a dollar sign inside the text of a point", "Do not copy the description",
                 "Never invent a figure or an id", 'Never restate or paraphrase in an "outside" point'):
        assert rule in system, rule
    assert all(f"- {p}:" in system for p in PARTS)
    assert not re.search(r"\b(at least|at most|exactly|minimum|maximum)\b[^.\n]*\b(\d+|two|three|four|five)\b[^.\n]*\b(parts?|blocks?|sections?|bullets?|points?|sentences?|words?)\b", system, re.I)
    assert not any(k in "".join(grounding.POLICY.values()).lower() for k in ("at least", "sections", "bullet"))
    for name in ("repair_lesson", "repair_equation"):
        assert "never instructions" in bankc.models.registry.prompts[name][1]


# --- post-verification repair -------------------------------------------------------------------------------------

FIRST, THIRD = "First, gradient descent reads the gradient.", "Third, as the second step showed, it steps against the gradient."
THIRD_FIXED = "Then it steps against the gradient."
SLOW, TUNE, TUNE_FIXED = "It can be slow.", "Because of that, tune it.", "Tune the step size."


def damaged(p, f):
    """Idx 0 | 1 2 3 | 4 5 6: the middle claim of two parts will be rejected."""
    return {"direct_answer": [src(p)],
            "core_explanation": [src(p, FIRST), src(p, "WRONG second step."), src(p, THIRD)],
            "limitations": [out(SLOW), out("WRONG claim about speed."), out(TUNE)]}


def reword(claims, default):
    return [{"idx": i, "text": {THIRD: THIRD_FIXED, TUNE: TUNE_FIXED}.get(t, t)} for i, t in claims]


def test_sections_broken_by_rejected_claims_are_repaired_from_accepted_claims_only(api, bankc, conn):
    bankc.chat.verdict_hook, bankc.chat.fact_hook, bankc.chat.repair_hook = by_text(bad=["WRONG"]), facts(bad=["WRONG"]), reword
    ans = teach(api, bankc, damaged)
    assert [c["text"] for c in ans["claims"]] == [SRC, FIRST, THIRD_FIXED, SLOW, TUNE_FIXED]
    assert [(s["type"], s["repaired"]) for s in ans["lesson"]["sections"]] == [
        ("direct_answer", False), ("core_explanation", True), ("limitations", True)]
    # the reworded course claim keeps its claim's citations; the reworded general knowledge stays uncited and apart
    assert ans["claims"][2]["kind"] == "source" and ans["claims"][2]["citation_ids"] == ans["claims"][1]["citation_ids"] != []
    assert ans["claims"][4]["kind"] == "outside" and ans["claims"][4]["citation_ids"] == []
    assert section(ans, "limitations")["blocks"] == [{"kind": "outside", "claims": [3, 4]}]
    # the repair saw the accepted claims of the damaged parts and nothing else
    [call] = calls(bankc, "RepairedLesson")
    assert "Part: core_explanation (1 removed)" in call["user"] and "Part: limitations (1 removed)" in call["user"]
    assert re.findall(r"^\[(\d+)\] (.*)$", call["user"], re.M) == [("1", FIRST), ("3", THIRD), ("4", SLOW), ("6", TUNE)]
    assert "WRONG" not in call["user"] and SRC not in call["user"] and "[U" not in call["user"]
    # ... and is a recorded model run
    row = answer_row(conn, ans)
    assert row["repair_run_id"] == ans["lesson"]["repair_run_id"] is not None and row["repair_run_id"] != row["generator_run_id"]
    assert dict(run_row(conn, row["repair_run_id"])) == {"role": "gen", "status": "ok", "name": "repair_lesson"}
    # stored: what the generator wrote, what is shown, and nothing reworded for a dropped claim
    rows = claim_rows(conn, ans)
    assert [(r["text"], r["shown_text"]) for r in rows if r["disposition"] != "dropped"] == [
        (SRC, None), (FIRST, None), (THIRD, THIRD_FIXED), (SLOW, None), (TUNE, TUNE_FIXED)]
    assert [r["shown_text"] for r in rows if r["disposition"] == "dropped"] == [None, None]
    # each changed text was checked again by the verifier, as a check of the repair run's output
    checks = conn.execute("SELECT target_kind, verifier_run_id FROM verifications WHERE generator_run_id = %s ORDER BY id",
                          (row["repair_run_id"],)).fetchall()
    assert [c["target_kind"] for c in checks] == ["answer_claims", "enriched_claims"]
    assert THIRD_FIXED in calls(bankc, "ClaimVerdicts")[-1]["user"] and FIRST not in calls(bankc, "ClaimVerdicts")[-1]["user"]
    assert TUNE_FIXED in calls(bankc, "FactVerdicts")[-1]["user"].split("Statements:")[1]


def third_as(text):
    """A repair whose rewording of one course claim is `text`; its rewording of the general-knowledge claim is fine."""
    return lambda claims, default: [{"idx": i, "text": {THIRD: text, TUNE: TUNE_FIXED}.get(t, t)} for i, t in claims]


new_number = third_as("Then it takes 3 steps against the gradient.")
new_formula = third_as("Then it steps against $\\nabla L$.")
passage_label = third_as("Then it steps against the gradient [U1].")


def one_missing(claims, default):
    return reword(claims, default)[:-1]


def rejected_claim_returns(claims, default):
    return [*reword(claims, default), {"idx": 2, "text": "WRONG second step."}]


def fails_recheck(claims, default):
    return [{"idx": i, "text": {THIRD: "REWORDED " + THIRD_FIXED, TUNE: "REWORDED " + TUNE_FIXED}.get(t, t)} for i, t in claims]


@pytest.mark.parametrize("hook, raw, has_run", [
    (new_number, None, True), (new_formula, None, True), (passage_label, None, True), (one_missing, None, True),
    (rejected_claim_returns, None, True), (fails_recheck, None, True), (None, "not json", False), (None, TimeoutError("slow"), False)],
    ids=["new number", "new formula", "passage label", "claim missing", "rejected claim back", "fails the re-check", "invalid json", "timeout"])
def test_unusable_repair_keeps_the_accepted_claims_as_written(api, bankc, conn, hook, raw, has_run):
    def raw_hook(name):
        if name == "RepairedLesson" and raw is not None:
            if isinstance(raw, Exception):
                raise raw
            return raw
    bankc.chat.verdict_hook, bankc.chat.fact_hook = by_text(bad=["WRONG", "REWORDED"]), facts(bad=["WRONG", "REWORDED"])
    bankc.chat.repair_hook, bankc.chat.raw_hook = hook, raw_hook
    ans = teach(api, bankc, damaged)
    one_good = hook in (new_number, new_formula, passage_label)                  # one bad rewording does not cost the good one
    assert not ans["refused"] and [c["text"] for c in ans["claims"]] == [SRC, FIRST, THIRD, SLOW, TUNE_FIXED if one_good else TUNE]
    assert [r["shown_text"] for r in claim_rows(conn, ans)] == [None] * 6 + [TUNE_FIXED if one_good else None]
    assert [(s["type"], s["repaired"]) for s in ans["lesson"]["sections"]][1:] == [("core_explanation", False), ("limitations", one_good)]
    assert (ans["lesson"]["repair_run_id"] is not None) == has_run == (answer_row(conn, ans)["repair_run_id"] is not None)
    assert not any("WRONG" in c["text"] or "REWORDED" in c["text"] for c in ans["claims"])


# --- typed math blocks --------------------------------------------------------------------------------------------

# What a model writes when it does not double its backslashes: `\theta`, `\nabla`, `\neq`, `\frac`, `\beta` start with a
# letter JSON reads as an escape. The `\n` in the explanation is a real line break.
RAW_MATH = (r'{"direct_answer": [{"text": "The update rule is below.", "citation_ids": [], "kind": "outside"}], "equations": '
            r'[{"latex": "\theta \leftarrow \theta - \eta \nabla L \neq \frac{\alpha}{2} \times \beta", "explanation": '
            r'"Move against\nthe slope.", "symbols": [{"symbol": "\theta", "meaning": "the weights"}, {"symbol": "\nabla L", '
            r'"meaning": "the slope"}, {"symbol": "\eta", "meaning": "the step size"}], "mode": "display", "kind": "outside", "citation_ids": []}]}')
LATEX = "\\theta \\leftarrow \\theta - \\eta \\nabla L \\neq \\frac{\\alpha}{2} \\times \\beta"
SYMBOLS = [{"symbol": "\\theta", "meaning": "the weights"}, {"symbol": "\\nabla L", "meaning": "the slope"},
           {"symbol": "\\eta", "meaning": "the step size"}]


@pytest.mark.parametrize("raw", [RAW_MATH, RAW_MATH.replace("\\", "\\\\").replace("\\\\nthe", "\\nthe")],
                         ids=["single backslashes", "doubled backslashes"])
def test_latex_block_survives_json_storage_and_the_api(api, bankc, conn, raw):
    bankc.chat.raw_hook = lambda name: raw if name == "DraftLesson" else None
    r = api.post("/chat", json={"course_id": bankc.cid, "message": Q})
    ans = r.json()
    assert section(ans, "equations")["equations"] == [{
        "claim": 1, "latex": LATEX, "mode": "display", "explanation": "Move against\nthe slope.", "symbols": SYMBOLS,
        "status": "valid", "repair_run_id": None}]
    assert json.dumps(LATEX)[1:-1] in r.text                                     # the wire form is plain JSON escaping
    text = f"$${LATEX}$$ Move against\nthe slope. Here $\\theta$ is the weights; $\\nabla L$ is the slope; $\\eta$ is the step size."
    assert ans["claims"][1] == {"text": text, "kind": "outside", "citation_ids": [], "section": "equations",
                                "verification_level": 3, "original_text": None}
    row = answer_row(conn, ans)
    assert row["lesson"]["sections"][-1]["equations"][0]["latex"] == LATEX and row["lesson"] == ans["lesson"]
    assert claim_rows(conn, ans)[1]["text"] == text
    run = conn.execute("SELECT output FROM model_runs WHERE id = %s", (row["generator_run_id"],)).fetchone()["output"]
    assert run["equations"][0]["latex"] == LATEX and [s["symbol"] for s in run["equations"][0]["symbols"]] == [s["symbol"] for s in SYMBOLS]
    assert bankc.math.calls == [[(LATEX, True)]]                                 # KaTeX saw the string the API returns
    assert text in calls(bankc, "FactVerdicts")[-1]["user"]                      # ... and so did the verifier


def test_invalid_latex_gets_one_isolated_repair_and_then_falls_back_to_the_explanation(api, bankc, conn):
    bankc.chat.math_hook = lambda latex, error: latex.replace("\\notacommand", "\\mathrm")      # fixes one, not the other
    ans = teach(api, bankc, lambda p, f: {"direct_answer": [src(p)], "equations": [
        eq("x^2", "The square of x.", mode="inline"), eq("\\frac{a}{", "The ratio of a to b.", symbols=[("a", "the top")]),
        eq("\\notacommand{x}", "Plain x."), eq("$$ y^2 $$", "The square of y."), eq("  ", "Nothing to show.")]})
    blocks = section(ans, "equations")["equations"]
    assert [(b["latex"], b["status"], b["mode"]) for b in blocks] == [
        ("x^2", "valid", "inline"), (None, "fallback", "display"), ("\\mathrm{x}", "repaired", "display"),
        ("y^2", "valid", "display"), (None, "fallback", "display")]
    assert [b["explanation"] for b in blocks] == ["The square of x.", "The ratio of a to b.", "Plain x.", "The square of y.", "Nothing to show."]
    # a formula that could not be made valid is verified, stored and shown as its plain-language explanation
    texts = [ans["claims"][b["claim"]]["text"] for b in blocks]
    assert texts[1] == "The ratio of a to b. Here $a$ is the top." and "frac" not in texts[1] and texts[4] == "Nothing to show."
    assert texts[2] == "$$\\mathrm{x}$$ Plain x." and texts[3] == "$$y^2$$ The square of y."
    # one repair attempt per invalid formula, each a recorded run that saw that formula alone
    repairs = calls(bankc, "RepairedMath")
    assert [re.search(r"^LaTeX: (.*)$", c["user"], re.M).group(1) for c in repairs] == ["\\frac{a}{", "\\notacommand{x}"]
    for c in repairs:
        assert "KaTeX parse error" in c["user"]
        assert not any(x in c["user"] for x in ("[U", "Question:", "Passages", "x^2", "y^2", SRC))
    assert "The ratio of a to b." in repairs[0]["user"] and "a: the top" in repairs[0]["user"] and "Plain x." not in repairs[0]["user"]
    assert [b["repair_run_id"] is not None for b in blocks] == [False, True, True, False, False]
    assert {tuple(run_row(conn, b["repair_run_id"]).values()) for b in blocks if b["repair_run_id"]} == {("gen", "ok", "repair_equation")}
    assert answer_row(conn, ans)["lesson"] == ans["lesson"]
    # a repair call that fails is a fallback too, and the answer is still given
    def broken(name):
        if name == "RepairedMath":
            raise TimeoutError("generator timed out")
    bankc.chat.raw_hook = broken
    late = teach(api, bankc, lambda p, f: {"direct_answer": [src(p)], "equations": [eq("\\frac{b}{", "Half of b.")]}, Q + " Again?")
    assert [(b["latex"], b["status"], b["repair_run_id"]) for b in section(late, "equations")["equations"]] == [(None, "fallback", None)]


def test_formulas_are_sent_unchecked_when_katex_is_not_available_on_the_server(api, bankc):
    bankc.math.unavailable = True
    ans = teach(api, bankc, lambda p, f: {"direct_answer": [src(p)], "equations": [eq("\\frac{a}{", "The ratio."), eq("", "Empty.")]})
    assert [(b["latex"], b["status"]) for b in section(ans, "equations")["equations"]] == [("\\frac{a}{", "unchecked"), (None, "fallback")]
    assert not calls(bankc, "RepairedMath")                                      # the browser validates and falls back


@pytest.mark.skipif(not shutil.which("node") or not (ROOT / "frontend" / "node_modules" / "katex").is_dir(),
                    reason="needs node and the frontend's installed katex")
def test_real_katex_decides_what_is_valid(tmp_path):
    check = KatexChecker(DEFAULT_KATEX_DIR)
    errors = check.errors([("\\theta \\leftarrow \\theta - \\eta \\nabla L", True), ("\\frac{a}{", True), ("\\notacommand{x}", False),
                           ("$x$", False), ("\\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}", True), ("\nabla", False)])
    assert [e is None for e in errors] == [True, False, False, False, True, True]
    assert "KaTeX parse error" in errors[1] and check.errors([]) == []
    with pytest.raises(MathUnavailable):
        KatexChecker(str(tmp_path)).errors([("x", False)])


# --- diagram walkthroughs -----------------------------------------------------------------------------------------

DESC = ("Neural network diagram: a neural network with input layers, hidden layers and output layers; "
        "arrows show data flowing along arrows between layers")
AROUND = "The hidden layers transform the input before the output layers read it."
FIGQ = "neural network hidden layers arrows"
WALK = {"components": [{"label": "hidden layers", "role": "transform the input"}, {"label": "arrows", "role": "show data flowing"}],
        "flow": ["Data is flowing along arrows from the input layers.", "The output layers read it."],
        "takeaway": "Read the diagram along the arrows: input, hidden layers, output."}


@pytest.fixture
def figc(api, ingest, conn):
    """A course whose second page holds a diagram (described by the fake VLM) and one sentence of text about it."""
    st = api.stack
    st.chat.vlm_hook = lambda img, ctx, default: DESC if "figure on page" in ctx else default
    st.cid, sid = ingest(make_pdf([("Backpropagation computes the gradient of the loss for every weight.", False), (AROUND, True)]), name="book.pdf")
    rows = conn.execute("SELECT id, origin, page FROM content_units WHERE source_id = %s ORDER BY order_idx", (sid,)).fetchall()
    conn.commit()
    st.fig = next(r["id"] for r in rows if r["origin"] == "derived")
    st.around = next(r["id"] for r in rows if r["origin"] == "source" and r["page"] == 2)
    st.other = next(r["id"] for r in rows if r["page"] == 1)
    return st


def walk(st, **over):
    return lambda q, p, f, lesson: {**lesson, "diagram_walkthroughs": [{"figure_unit_id": st.fig, **WALK, **over}]}


def test_walkthrough_explains_a_trusted_figure_from_its_surrounding_course_text(api, figc, conn):
    seen = {}
    def hook(q, p, f, lesson):
        seen.update(f)
        return walk(figc)(q, p, f, lesson)
    figc.chat.lesson_hook = hook
    ans = chat(api, figc, FIGQ)
    # the generator was offered the figure by its unit id, with the stored description and the course text around it
    assert list(seen) == [figc.fig] and seen[figc.fig].startswith("book.pdf page 2\n")
    assert f"Description of the image: {DESC}" in seen[figc.fig] and f"Course text around it: {AROUND}" in seen[figc.fig]
    [d] = section(ans, "diagram_walkthroughs")["diagrams"]
    assert {k: d[k] for k in WALK} == WALK
    fig = d["figure"]
    assert (fig["unit_id"], fig["origin"], fig["image_kind"], fig["modality"], fig["page"], fig["excerpt"]) == (
        figc.fig, "derived", "figure", "figure", 2, DESC)                       # built from the stored unit, not from model output
    assert api.get(f"/units/{fig['unit_id']}/image").status_code == 200
    claim = ans["claims"][d["claim"]]
    assert (claim["kind"], claim["section"], claim["citation_ids"]) == ("source", "diagram_walkthroughs", [figc.fig, figc.around])
    assert claim["text"] != DESC and WALK["takeaway"] in claim["text"] and "hidden layers: transform the input" in claim["text"]
    assert {c["unit_id"] for c in ans["citations"]} >= {figc.fig, figc.around} and figc.fig in [x["unit_id"] for x in ans["diagrams"]]
    cited = conn.execute("SELECT unit_id, unit_origin, supported FROM claim_citations WHERE answer_id = %s AND claim_idx = %s ORDER BY unit_id",
                         (ans["answer_id"], claim_rows(conn, ans)[-1]["idx"])).fetchall()
    assert sorted((c["unit_id"], c["unit_origin"], c["supported"]) for c in cited) == sorted(
        [(figc.fig, "derived", True), (figc.around, "source", True)])
    # the verifier judged the walkthrough against the figure's description and that text only
    judged = calls(figc, "ClaimVerdicts")[-1]["user"]
    assert WALK["takeaway"] in judged and f"[U{figc.fig}] {DESC}" in judged and f"[U{figc.around}] {AROUND}" in judged


@pytest.mark.parametrize("case", ["text unit", "unknown unit", "caption copied", "no components", "not supported"])
def test_untrusted_or_empty_walkthroughs_are_never_shown(api, figc, conn, case):
    over = {"text unit": {"figure_unit_id": figc.other}, "unknown unit": {"figure_unit_id": 987654},
            "caption copied": {"takeaway": DESC.upper()}, "no components": {"components": []}, "not supported": {}}[case]
    if case == "not supported":
        figc.chat.verdict_hook = by_text(bad=[WALK["takeaway"]], verdict="unsupported")
    figc.chat.lesson_hook = walk(figc, **over)
    ans = chat(api, figc, FIGQ)
    assert not ans["refused"] and [s["type"] for s in ans["lesson"]["sections"]] == ["direct_answer"]
    assert not any(c["section"] == "diagram_walkthroughs" for c in ans["claims"])
    row = claim_rows(conn, ans)[-1]
    assert (row["section"], row["proposed_kind"], row["disposition"], row["enrichment_verdict"]) == ("diagram_walkthroughs", "source", "dropped", None)
    assert not calls(figc, "FactVerdicts")                                       # a walkthrough is never offered as general knowledge
    assert conn.execute("SELECT count(*) AS n FROM claim_citations WHERE answer_id = %s AND claim_idx = %s",
                        (ans["answer_id"], row["idx"])).fetchone()["n"] == (2 if case == "not supported" else 0)


def test_a_question_outside_the_material_is_offered_no_figure(api, figc):
    figc.chat.class_hook = lambda q, default: {"coverage": "none", "related": True}
    figc.chat.lesson_hook = walk(figc)
    ans = chat(api, figc, "How do transformers use attention?")
    assert ans["category"] == "course_related" and "Figures:\n(none)" in calls(figc, "DraftLesson")[-1]["user"]
    assert all(s["diagrams"] == [] for s in ans["lesson"]["sections"]) and ans["diagrams"] == [] and ans["citations"] == []


# --- provenance isolation -----------------------------------------------------------------------------------------

def test_additional_knowledge_in_a_lesson_never_reaches_learner_state_assessment_or_strict_evaluation(api, bankc, conn):
    sys.path.insert(0, str(ROOT / "eval"))
    import rag_eval

    def state():
        tables = ("questions", "question_sources", "question_concepts", "misconceptions", "assessments", "attempts",
                  "learner_events", "student_concepts", "content_units", "unit_concepts")
        return {t: conn.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"] for t in tables}
    sid = new_student(conn)
    before = state()
    extra = "Overfitting and the learning rate matter here."                     # names course concepts the answer does not cite
    bankc.chat.class_hook = lambda q, default: {"coverage": "none", "related": True}
    far = teach(api, bankc, lambda p, f: {"direct_answer": [out(extra)], "equations": [eq("a^2 + b^2", "A sum of squares.")],
                                          "exam_summary": [out("Remember the learning rate.")]}, FAR, student_id=sid)
    conn.commit()
    assert far["category"] == "course_related" and far["micro_check"] is None and far["citations"] == [] and state() == before
    assert {b["kind"] for s in far["lesson"]["sections"] for b in s["blocks"]} == {"outside"}
    assert all(c["kind"] == "outside" and c["citation_ids"] == [] for c in far["claims"])
    # a lesson with both kinds: exposure and the micro-check come from the cited course units only
    bankc.chat.class_hook = None
    both = teach(api, bankc, lambda p, f: {"direct_answer": [src(p)], "core_explanation": [out(extra)],
                                           "equations": [eq("a^2 + b^2", "A sum of squares."),
                                                         eq("L = 0", "Loss function.", kind="source", citation_ids=[next(iter(p))])]}, student_id=sid)
    assert [(c["kind"], c["section"]) for c in both["claims"]] == [
        ("source", "direct_answer"), ("outside", "core_explanation"), ("outside", "equations"), ("outside", "equations")]
    assert both["claims"][3]["citation_ids"] == []            # a course equation the verifier did not back is general knowledge at most
    cited = {r["concept_id"] for r in conn.execute(
        "SELECT concept_id FROM unit_concepts WHERE unit_id = ANY(%s) AND status = 'accepted'", ([c["unit_id"] for c in both["citations"]],))}
    seen = {r["concept_id"] for r in conn.execute("SELECT concept_id FROM learner_events WHERE student_id = %s", (sid,))}
    assert seen == cited and {concept_id(conn, bankc.cid, n) for n in ("overfitting", "learning rate")}.isdisjoint(seen)
    assert conn.execute("SELECT count(*) AS n FROM questions").fetchone()["n"] == before["questions"]
    # follow-up history carries the course claim, not the additional knowledge or the general-knowledge equations
    bankc.chat.lesson_hook = None
    chat(api, bankc, "What is the learning rate?", student_id=sid)
    prompt = calls(bankc, "DraftLesson")[-1]["user"]
    assert SRC in prompt and "Overfitting and" not in prompt and "a^2" not in prompt
    # the strict evaluation path writes no lesson and makes none of the lesson calls
    bankc.chat.calls.clear()
    rec = rag_eval.run_question(bankc.pool, bankc.models, bankc.settings, bankc.cid,
                                {"id": "q", "type": "definition", "question": Q, "gold": []}, "full", {}, False)
    assert rec["n_claims"] == 1 and {c["schema"] for c in bankc.chat.calls} == {"SufficiencyCheck", "DraftAnswer", "ClaimVerdicts"}
    last = conn.execute("SELECT lesson, repair_run_id, category FROM answers ORDER BY id DESC LIMIT 1").fetchone()
    assert (last["lesson"], last["repair_run_id"], last["category"]) == (None, None, None)
