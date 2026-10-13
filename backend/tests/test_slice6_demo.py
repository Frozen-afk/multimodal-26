"""Slice 6 demo (plan.md "Verification") as an automated test: one PDF, one PPTX and one lecture video go through the
whole pipeline with the deterministic fakes. A covered question is cited at the exact location of each modality, an
off-material question is refused, a student takes the diagnostic and quizzes (a deliberate distractor lowers mastery
and shows up in the report), a Hindi answer keeps its citations, the dashboard / schedule / flashcards read the same
state, and a taxonomy review carries the learner's state into a new version. Real models are not involved."""

from datetime import UTC, datetime, timedelta

import pymupdf
import pytest
from app import learner
from conftest import concept_id, pad, run_pipeline
from fakes import make_pdf, make_pptx, make_video
from test_assessment_api import body_for

GD = pad("Gradient descent updates the weights using the learning rate on every step of training the network.")
OVER = pad("Overfitting means the model memorises noise in the training data so new data is predicted badly.")
BACKPROP = pad("Backpropagation applies the chain rule to compute gradients layer by layer through the network.")
SPOKEN = ["Dropout", "randomly", "silences", "hidden", "units", "while", "training", "and", "this", "regularises", "big", "networks", "because", "the", "units", "cannot", "rely", "on", "each", "other", "so", "every", "unit", "must", "learn", "something", "useful", "on", "its", "own"]
TERMS = [{"name": n, "definition": f"{n.capitalize()} is a course concept.", "forms": [n]}
         for n in ("gradient descent", "overfitting", "backpropagation", "dropout")]
VIDEO = {"duration": 120, "cuts": [60],
         "words": [[2 + i * 0.5, 2.5 + i * 0.5, w] for i, w in enumerate(SPOKEN)]}


def upload(api, data, name):
    r = api.up(data, name)
    assert r.status_code == 201, r.text
    return r.json()["source"]["id"]


def ask(api, cid, q, sid=None):
    r = api.post("/chat", json={"course_id": cid, "message": q, "student_id": sid})
    assert r.status_code == 200, r.text
    return r.json()



def ready_assessment(api, body):
    """A verified question is served now or after the durable refill, never generated in the request."""
    before = len([x for x in api.stack.chat.calls if x["schema"] == "GeneratedQuestion"])
    result = api.post("/assessments", json=body)
    assert len([x for x in api.stack.chat.calls if x["schema"] == "GeneratedQuestion"]) == before
    if result.status_code == 422:
        assert "questions are being written" in result.text, result.text
        run_pipeline(api.stack)
        before = len([x for x in api.stack.chat.calls if x["schema"] == "GeneratedQuestion"])
        result = api.post("/assessments", json=body)
        assert len([x for x in api.stack.chat.calls if x["schema"] == "GeneratedQuestion"]) == before
    assert result.status_code == 201, result.text
    return result.json()

def test_end_to_end_demo(api, conn):
    st, cid = api.stack, api.cid
    st.chat.terms = TERMS
    st.chat.vlm_hook = lambda img, ctx, default: ("Dropout diagram" if "lecture video" in ctx else default)
    ids = {n: upload(api, d, n) for n, d in (("book.pdf", make_pdf([(GD, False), (OVER, False)])),
                                             ("deck.pptx", make_pptx([["Intro slide"], ["[dense] " + BACKPROP]])),
                                             ("lecture.mp4", make_video(VIDEO)))}
    run_pipeline(st)
    course = api.get(f"/courses/{cid}").json()
    assert course["state"] == "ready" and [s["state"] for s in course["sources"]] == ["ready"] * 3

    # --- grounded chat: exact locations in each modality, off-material refused -------------------------------------
    pdf = ask(api, cid, "What is gradient descent?")
    c = pdf["citations"][0]
    assert (c["source_kind"], c["page"], c["origin"]) == ("pdf", 1, "source") and c["bbox"]
    with pymupdf.open(stream=api.get(f"/sources/{c['source_id']}/file").content) as doc:
        assert "Gradient descent" in doc[0].get_text()
    slide = ask(api, cid, "What is backpropagation?")["citations"][0]
    assert (slide["source_kind"], slide["page"], slide["source_id"]) == ("pptx", 2, ids["deck.pptx"])
    with pymupdf.open(stream=api.get(f"/sources/{slide['source_id']}/file").content) as doc:
        assert "Backpropagation" in doc[1].get_text()
    vid = ask(api, cid, "What is dropout?")["citations"][0]
    assert vid["source_kind"] == "video" and abs(vid["t_start"] - 2) <= 15
    assert api.get(f"/sources/{vid['source_id']}/file", headers={"Range": "bytes=0-3"}).status_code == 206
    off = ask(api, cid, "Who won the 1966 FIFA World Cup?")
    assert off["refused"] and off["claims"] == []

    # --- a student: diagnostic, quiz with a deliberate distractor, report, no repeats ----------------------------------
    sid = api.act_as(name="Asha")
    api.patch(f"/students/{sid}", json={"goals": "pass", "language": "hi",
                                        "exam_date": (datetime.now(UTC) + timedelta(days=14)).date().isoformat()})
    topics = [x["id"] for x in api.get(f"/courses/{cid}/taxonomy").json()["concepts"] if x["kind"] == "topic"]
    assert api.post(f"/students/{sid}/intake", json={"course_id": cid, "self_ratings": {topics[0]: 4}}).status_code == 200
    diag = ready_assessment(api, {"student_id": sid, "course_id": cid, "kind": "diagnostic", "n": 10})
    q = diag["questions"][0]
    while q:
        g = api.post(f"/attempts/{q['attempt_id']}", json=body_for(conn, q["attempt_id"], True)).json()
        q = g["next_question"]
    gd = concept_id(conn, cid, "gradient descent")
    before = learner.mastery(learner.load_states(conn, sid, [gd])[gd], learner.load_params(conn, 1))
    quiz = ready_assessment(api, {"student_id": sid, "course_id": cid, "kind": "quiz", "n": 1,
                                          "scope": {"concept_ids": [gd]}, "types": ["mcq"]})
    q = quiz["questions"][0]
    assert q["verification_level"] >= 2
    wrong = next(i for i, o in enumerate(conn.execute("SELECT options FROM questions WHERE id = %s", (q["question_id"],)).fetchone()["options"])
                 if not o["correct"])
    g = api.post(f"/attempts/{q['attempt_id']}", json={"choice": wrong}).json()
    assert g["score"] == 0.0 and g["misconception"]
    after = learner.mastery(learner.load_states(conn, sid, [gd])[gd], learner.load_params(conn, 1))
    assert after < before                                                    # the distractor lowered mastery
    rep = api.get(f"/assessments/{quiz['id']}/report").json()
    assert [m["description"] for m in rep["misconceptions"]] == [g["misconception"]]
    second = ready_assessment(api, {"student_id": sid, "course_id": cid, "kind": "quiz", "n": 3})
    seen = {r["question_id"] for r in conn.execute("SELECT question_id FROM attempts WHERE assessment_id = %s", (quiz["id"],))}
    assert not seen & {x["question_id"] for x in second["questions"]}        # a second quiz repeats no question
    assert learner.replay_mismatches(conn, sid) == []

    # --- Hindi: translated after grounding, citations unchanged --------------------------------------------------------
    hi = ask(api, cid, "What is gradient descent?", sid)
    en = ask(api, cid, "What is gradient descent?")
    assert hi["translated_to"] == "hi" and hi["citations"] == en["citations"]
    assert [x["citation_ids"] for x in hi["claims"]] == [x["citation_ids"] for x in en["claims"]]

    # --- dashboard, schedule, flashcards ------------------------------------------------------------------------------
    d = api.get(f"/students/{sid}/dashboard", params={"course_id": cid}).json()
    concepts = {x["name"]: x for t in d["topics"] for x in t["concepts"]}
    assert concepts["gradient descent"]["practiced"] and d["exam_plan"]["days_left"] in (13, 14)
    assert {r["kind"] for r in d["recent_reports"]} >= {"quiz"} and len(d["schedule"]) == 4
    cards = api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "limit": 50}).json()
    assert cards and all(c["verification_level"] >= 2 and c["citations"] for c in cards)

    # --- taxonomy review: rename, activate, the student's state follows -----------------------------------------------
    names = {x["name"]: x["id"] for x in api.get(f"/courses/{cid}/taxonomy").json()["concepts"]}
    r = api.post(f"/courses/{cid}/taxonomy/review", json={"reviewer": "Dr Rao", "edits": [
        {"op": "rename", "concept_id": names["gradient descent"], "name": "gradient descent (GD)"}]})
    assert r.status_code == 201 and r.json()["status"] == "candidate"
    assert api.post(f"/courses/{cid}/taxonomy/2/activate").status_code == 200
    run_pipeline(st)
    assert api.get(f"/courses/{cid}").json()["active_taxonomy_version"] == 2
    d2 = api.get(f"/students/{sid}/dashboard", params={"course_id": cid}).json()
    c2 = {x["name"]: x for t in d2["topics"] for x in t["concepts"]}["gradient descent (GD)"]
    assert c2["mastery"] == pytest.approx(concepts["gradient descent"]["mastery"], abs=1e-3) and c2["practiced"]   # time passes between the two views
    assert d2["taxonomy_version"] == 2 and learner.replay_mismatches(conn, sid) == []
    assert ask(api, cid, "What is gradient descent?")["citations"][0]["page"] == 1     # chat is unchanged by the new version
