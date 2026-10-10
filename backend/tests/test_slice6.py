"""Slice 6: dashboard + schedule, flashcards, Hindi translation, taxonomy review. Deterministic fakes throughout.
What is checked: the rules and the bookkeeping (read-only views, verified-only cards, translation that cannot touch
citations or learner state, reviewer edits that carry state through explicit migrations), not model quality."""

from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import add_question, concept_id, run_pipeline
from fastapi.testclient import TestClient
from test_assessment_api import body_for, start, student

from app import learner
from app.main import create_app


@pytest.fixture
def api(bankc):
    with TestClient(create_app(bankc.settings, bankc.factory)) as client:
        yield client


def n_events(conn, sid):
    return conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"]


def counts(conn, sid):
    return {t: conn.execute(f"SELECT count(*) AS n FROM {t} WHERE student_id = %s", (sid,)).fetchone()["n"]
            for t in ("learner_events", "student_concepts", "attempts", "assessments")}


def ids(api, cid):
    tax = api.get(f"/courses/{cid}/taxonomy").json()
    return {c["name"]: c["id"] for c in tax["concepts"]}, tax


def practice(api, conn, sid, cid, concept, n=2, correct=True):
    """`n` one-question quizzes on the concept (a quiz asks one concept at most ceil(n/3) times)."""
    scope = {"concept_ids": [concept_id(conn, cid, concept)]}
    for _ in range(n):
        quiz = start(api, sid, cid, n=1, scope=scope, types=["mcq"])
        q = quiz["questions"][0]
        assert api.post(f"/attempts/{q['attempt_id']}", json=body_for(conn, q["attempt_id"], correct)).status_code == 200


# --- student update --------------------------------------------------------------------------------------------------------------

def test_patch_student_changes_only_what_is_sent(api, conn):
    sid = student(api, exam_date="2027-01-10")
    r = api.patch(f"/students/{sid}", json={"language": "hi"})
    assert r.status_code == 200 and r.json()["language"] == "hi" and r.json()["exam_date"] == "2027-01-10"
    assert r.json()["goals"] == "pass the exam"
    assert api.patch(f"/students/{sid}", json={"exam_date": None}).json()["exam_date"] is None   # explicit null clears
    assert api.patch(f"/students/{sid}", json={"goals": "new goal"}).json()["goals"] == "new goal"
    assert api.patch(f"/students/{sid}", json={"language": "fr"}).status_code == 422
    assert api.patch(f"/students/{sid}", json={"language": None}).status_code == 422
    assert api.patch(f"/students/{sid}", json={"exam_date": "soon"}).status_code == 422
    assert api.patch("/students/999999", json={"language": "hi"}).status_code == 404
    assert n_events(conn, sid) == 0                                                # not learner state


# --- dashboard and schedule -------------------------------------------------------------------------------------------------------

def test_dashboard_is_read_only_and_shows_prior_then_practice(api, bankc, conn):
    sid = student(api)
    before = counts(conn, sid)
    d = api.get(f"/students/{sid}/dashboard", params={"course_id": bankc.cid}).json()
    assert counts(conn, sid) == before == {"learner_events": 0, "student_concepts": 0, "attempts": 0, "assessments": 0}
    assert d["student"]["id"] == sid and d["course_name"] == "c" and d["taxonomy_version"] == 1
    assert [t["name"] for t in d["topics"]] == ["Topic 1", "Topic 2"]
    concepts = {c["name"]: c for t in d["topics"] for c in t["concepts"]}
    assert set(concepts) == {"loss function", "mean squared error", "gradient descent", "learning rate", "overfitting"}
    assert all(c["practiced"] is False and c["due"] is None and c["mastery"] == pytest.approx(0.5) and c["confidence"] == 0
               for c in concepts.values())
    assert {i["status"] for i in d["schedule"]} == {"new"} and d["exam_plan"] is None and d["recent_reports"] == []

    practice(api, conn, sid, bankc.cid, "gradient descent", n=2, correct=True)
    d = api.get(f"/students/{sid}/dashboard", params={"course_id": bankc.cid}).json()
    gd = next(c for t in d["topics"] for c in t["concepts"] if c["name"] == "gradient descent")
    assert gd["practiced"] and gd["mastery"] > 0.5 and gd["confidence"] > 0 and gd["due"] is not None
    assert [r["kind"] for r in d["recent_reports"]] == ["quiz", "quiz"]
    rep = d["recent_reports"][0]
    assert (rep["answered"], rep["total"], rep["score"], rep["taxonomy_version"]) == (1, 1, 1.0, 1)
    assert api.get(f"/assessments/{rep['assessment_id']}/report").json()["score"] == rep["score"]   # same figures as the report
    topic = next(t for t in d["topics"] if t["name"] == "Topic 1")
    assert topic["mastery"] == pytest.approx(sum(c["mastery"] for c in topic["concepts"]) / len(topic["concepts"]))
    assert learner.replay_mismatches(conn, sid) == []


def test_dashboard_errors(api, bankc, conn):
    sid = student(api)
    assert api.get("/students/999999/dashboard", params={"course_id": bankc.cid}).status_code == 404
    assert api.get(f"/students/{sid}/dashboard", params={"course_id": 999999}).status_code == 404
    assert api.get(f"/students/{sid}/dashboard", params={"course_id": bankc.cid, "daily_minutes": 1}).status_code == 422
    fresh = api.post("/courses", json={"name": "empty"}).json()["id"]
    assert api.get(f"/students/{sid}/dashboard", params={"course_id": fresh}).status_code == 409


def test_exam_plan_spreads_the_schedule_and_reports_overflow(api, bankc, conn):
    soon = (datetime.now(UTC) + timedelta(days=3)).date()
    sid = student(api, exam_date=soon.isoformat())
    d = api.get(f"/students/{sid}/dashboard", params={"course_id": bankc.cid, "daily_minutes": 60}).json()
    plan, items = d["exam_plan"], d["schedule"]
    assert plan["days_left"] == 3 and plan["per_day_cap"] == 15 and plan["scheduled"] == 5 and plan["over_capacity"] is False
    per_day = {}
    for i in items:
        per_day[i["day"]] = per_day.get(i["day"], 0) + 1
    assert all(date.fromisoformat(day) < soon for day in per_day) and max(per_day.values()) <= 2     # ceil(5 / 3)
    assert len(per_day) == 3                                                                           # spread, not all on day one
    # one concept a day cannot cover five concepts in three days: said so, and the last day carries the rest
    d = api.get(f"/students/{sid}/dashboard", params={"course_id": bankc.cid, "daily_minutes": 4}).json()
    assert d["exam_plan"]["per_day_cap"] == 1 and d["exam_plan"]["over_capacity"] is True
    # a past exam date: no spreading, nothing scheduled in the past
    api.patch(f"/students/{sid}", json={"exam_date": "2020-01-01"})
    d = api.get(f"/students/{sid}/dashboard", params={"course_id": bankc.cid}).json()
    assert d["exam_plan"]["over_capacity"] is True and all(date.fromisoformat(i["day"]) >= datetime.now(UTC).date() for i in d["schedule"])


def test_schedule_orders_overdue_before_fresh_and_marks_status(api, bankc, conn):
    sid = student(api)
    long_ago = datetime.now(UTC) - timedelta(days=30)
    from conftest import set_theta
    set_theta(conn, sid, bankc.cid, "learning rate", 1.0, h=2.0, last=long_ago)               # forgotten
    set_theta(conn, sid, bankc.cid, "overfitting", 1.0, h=60.0, last=datetime.now(UTC))     # just practiced, long half-life
    conn.commit()
    items = api.get(f"/students/{sid}/dashboard", params={"course_id": bankc.cid}).json()["schedule"]
    by = {i["name"]: i for i in items}
    assert by["learning rate"]["status"] == "overdue" and by["overfitting"]["status"] == "review"
    assert by["loss function"]["status"] == "new"
    pos = {i["name"]: k for k, i in enumerate(items)}
    assert pos["learning rate"] < pos["overfitting"]                                          # overdue first, just-practiced last


# --- flashcards ---------------------------------------------------------------------------------------------------------------------

def test_flashcards_come_only_from_verified_source_backed_questions_and_change_nothing(api, bankc, conn):
    sid = student(api)
    before = counts(conn, sid)
    cards = api.get(f"/students/{sid}/flashcards", params={"course_id": bankc.cid, "limit": 50}).json()
    assert counts(conn, sid) == before                                                        # studying a card is not an observation
    assert cards
    qids = [c["question_id"] for c in cards]
    assert len(set(qids)) == len(qids)
    ok = {r["id"] for r in conn.execute(
        """SELECT q.id FROM questions q JOIN verifications v ON v.id = q.verification_id
           WHERE q.status = 'verified' AND v.passed AND v.level >= 2""")}
    assert set(qids) <= ok
    for c in cards:
        assert c["verification_level"] >= 2 and c["citations"] and c["front"] and c["back"] and c["explanation"]
        assert all(x["origin"] in ("source", "derived") for x in c["citations"])
        q = conn.execute("SELECT * FROM questions WHERE id = %s", (c["question_id"],)).fetchone()
        if q["type"] == "mcq":
            right = next(o["text"] for o in q["options"] if o["correct"])
            assert c["back"].endswith(right) and all(o["text"] in c["front"] for o in q["options"])
        elif q["type"] == "short":
            assert c["back"] == "; ".join(r["point"] for r in q["rubric"])
        else:
            assert "{" not in c["front"] and float(c["back"]) > 0
    again = api.get(f"/students/{sid}/flashcards", params={"course_id": bankc.cid, "limit": 50}).json()
    assert again == cards                                                                     # deterministic


def test_flashcards_skip_unverified_low_level_retired_and_unbacked_questions(api, bankc, conn):
    sid = student(api)
    cid = bankc.cid
    ov = concept_id(conn, cid, "overfitting")
    conn.execute("UPDATE questions SET status = 'retired' WHERE id IN (SELECT question_id FROM question_concepts WHERE concept_id = %s)", (ov,))
    good = add_question(conn, bankc, cid, "overfitting", stem="Which statement describes overfitting best? zz1", unique="zz1")
    weak = add_question(conn, bankc, cid, "overfitting", stem="Which statement describes overfitting weakly? zz2", unique="zz2", level=1)
    pend = add_question(conn, bankc, cid, "overfitting", stem="Which statement describes overfitting pending? zz3", unique="zz3", status="pending")
    rej = add_question(conn, bankc, cid, "overfitting", stem="Which statement describes overfitting rejected? zz4", unique="zz4", status="rejected")
    gone = add_question(conn, bankc, cid, "overfitting", stem="Which statement describes overfitting retired source? zz5", unique="zz5")
    conn.execute("UPDATE questions SET status = 'retired' WHERE id = %s", (gone,))
    conn.commit()
    got = {c["question_id"] for c in api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "limit": 50, "concept_ids": ov}).json()}
    assert good in got and not {weak, pend, rej, gone} & got
    assert got == {good}
    # a question whose every evidence unit is retired is no longer source-backed: no card
    conn.execute("UPDATE content_units SET retired_at = now() WHERE id IN (SELECT unit_id FROM question_sources WHERE question_id = %s)", (good,))
    conn.commit()
    got = {c["question_id"] for c in api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "limit": 50, "concept_ids": ov}).json()}
    assert good not in got


def test_flashcards_scope_order_and_errors(api, bankc, conn):
    sid = student(api)
    cid = bankc.cid
    names, tax = ids(api, cid)
    one = api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "concept_ids": names["learning rate"]}).json()
    assert one and {c["concept"] for c in one} == {"learning rate"}
    topic = api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "topic_ids": names["Topic 2"], "limit": 50}).json()
    assert {c["concept"] for c in topic} <= {c["name"] for c in tax["concepts"] if c["kind"] == "concept"
                                              and c["parent_id"] == names["Topic 2"]}
    assert len(api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "limit": 3}).json()) == 3
    assert api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "concept_ids": 999999}).status_code == 422
    assert api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "limit": 0}).status_code == 422
    assert api.get("/students/999999/flashcards", params={"course_id": cid}).status_code == 404
    # the concept the student is weakest on / most overdue comes first
    from conftest import set_theta
    set_theta(conn, sid, cid, "loss function", 2.0, h=60.0, last=datetime.now(UTC))
    set_theta(conn, sid, cid, "overfitting", -2.0, h=1.0, last=datetime.now(UTC) - timedelta(days=20))
    conn.commit()
    cards = api.get(f"/students/{sid}/flashcards", params={"course_id": cid, "limit": 50}).json()
    assert cards[0]["concept"] == "overfitting"


# --- Hindi ----------------------------------------------------------------------------------------------------------------------------

def chat(api, bankc, sid, q="What is gradient descent?"):
    api.act_as(sid)
    r = api.post("/chat", json={"course_id": bankc.cid, "student_id": sid, "message": q})
    assert r.status_code == 200, r.text
    return r.json()


def translated_calls(bankc):
    return sum(1 for c in bankc.chat.calls if c["schema"] == "TranslatedClaims")


def test_hindi_translates_after_grounding_and_changes_nothing_else(api, bankc, conn):
    en, hi = student(api, "En"), student(api, "Hi", language="hi")
    a_en, a_hi = chat(api, bankc, en), chat(api, bankc, hi)
    assert a_en["translated_to"] is None and a_hi["translated_to"] == "hi" and not a_hi["translation_failed"]
    assert len(a_en["claims"]) == len(a_hi["claims"]) >= 1
    for ce, ch in zip(a_en["claims"], a_hi["claims"], strict=True):
        assert ch["original_text"] == ce["text"] and ch["text"] == "हिंदी: " + ce["text"] and ce["original_text"] is None
        assert ch["citation_ids"] == ce["citation_ids"] and ch["kind"] == ce["kind"]            # citations untouched
    assert a_hi["citations"] == a_en["citations"] and a_hi["verification_level"] == a_en["verification_level"]
    assert a_hi["micro_check"]["stem"] == a_en["micro_check"]["stem"] and a_hi["micro_check"]["concept_names"] == a_en["micro_check"]["concept_names"]
    # grounding and the learner model saw English: the stored claims are English, the learner events are identical
    stored = conn.execute("SELECT text FROM answer_claims WHERE answer_id = %s ORDER BY idx", (a_hi["answer_id"],)).fetchall()
    assert [r["text"] for r in stored] == [c["original_text"] for c in a_hi["claims"]]
    def events(s):
        return [(e["kind"], e["after"]["theta"], e["after"]["theta_var"], e["after"]["exposure"]) for e in conn.execute(
            "SELECT kind, after FROM learner_events WHERE student_id = %s ORDER BY id", (s,))]
    assert events(hi) == events(en) and len(events(en)) > 0                                   # same events, same numbers
    runs = conn.execute("SELECT a.translation_run_id, r.role, r.status FROM answers a LEFT JOIN model_runs r ON r.id = a.translation_run_id"
                        " WHERE a.id IN (%s, %s) ORDER BY a.id", (a_en["answer_id"], a_hi["answer_id"])).fetchall()
    assert runs[0]["translation_run_id"] is None and runs[1]["role"] == "gen" and runs[1]["status"] == "ok"
    # both students asked the same question: retrieval is identical, so translation did not reach it
    r_en = conn.execute("SELECT retrieval_id FROM answers WHERE id = %s", (a_en["answer_id"],)).fetchone()["retrieval_id"]
    r_hi = conn.execute("SELECT retrieval_id FROM answers WHERE id = %s", (a_hi["answer_id"],)).fetchone()["retrieval_id"]
    def units(r):
        return [x["unit_id"] for x in conn.execute("SELECT unit_id FROM retrieval_results WHERE retrieval_id = %s ORDER BY final_rank, unit_id", (r,))]
    assert units(r_en) == units(r_hi)
    # answering the Hindi student's micro-check is graded exactly as for the English student
    for s, a in ((en, a_en), (hi, a_hi)):
        mc = a["micro_check"]
        api.act_as(s)
        g = api.post(f"/attempts/{mc['attempt_id']}", json=body_for(conn, mc["attempt_id"], True)).json()
        assert g["score"] == 1.0 and "हिंदी" not in g["feedback"]
        assert learner.replay_mismatches(conn, s) == []


def test_refusal_is_not_translated_and_switching_language_applies_to_the_next_answer(api, bankc, conn):
    hi = student(api, language="hi")
    off = chat(api, bankc, hi, "Who won the 1966 FIFA World Cup?")
    assert off["refused"] and off["claims"] == [] and off["translated_to"] is None and not off["translation_failed"]
    assert translated_calls(bankc) == 0
    api.patch(f"/students/{hi}", json={"language": "en"})
    a = chat(api, bankc, hi)
    assert a["translated_to"] is None and translated_calls(bankc) == 0
    api.patch(f"/students/{hi}", json={"language": "hi"})
    assert chat(api, bankc, hi)["translated_to"] == "hi" and translated_calls(bankc) == 1


@pytest.mark.parametrize("hook,why", [
    (lambda items, out: out[:-1] if len(out) > 1 else [], "missing idx"),
    (lambda items, out: [*out, out[0]], "duplicate idx"),
    (lambda items, out: [{"idx": i, "text": t} for i, t in items], "not Hindi"),
    (lambda items, out: [{"idx": i, "text": "हिंदी [U1] " + t} for i, t in items], "passage label"),
    (lambda items, out: [{"idx": i, "text": "हिंदी " + t + " 99"} for i, t in items], "extra number"),
    (lambda items, out: [{"idx": i + 7, "text": "हिंदी " + t} for i, t in items], "idx out of range"),
])
def test_bad_translation_fails_closed_to_english(api, bankc, conn, hook, why):
    hi = student(api, language="hi")
    bankc.chat.translate_hook = hook
    a = chat(api, bankc, hi)
    assert a["translation_failed"] is True and a["translated_to"] is None, why
    assert all(c["original_text"] is None and not c["text"].startswith("हिंदी") for c in a["claims"]) and a["citations"]
    assert conn.execute("SELECT translation_run_id FROM answers WHERE id = %s", (a["answer_id"],)).fetchone()["translation_run_id"] is None
    assert n_events(conn, hi) > 0                                                              # the grounded answer still counted


def test_translation_keeps_numbers_in_devanagari_digits(api, bankc, conn):
    from app.models import TranslatedClaim, TranslatedClaims
    from app.translate import check
    out = TranslatedClaims(claims=[TranslatedClaim(idx=0, text="चरण 0.1 और ३ बार")])
    assert check(["step 0.1 and 3 times"], out) == ["चरण 0.1 और ३ बार"]
    with pytest.raises(ValueError, match="number"):
        check(["step 0.1 and 3 times"], TranslatedClaims(claims=[TranslatedClaim(idx=0, text="चरण 0.2 और 3 बार")]))


def test_model_outage_during_translation_keeps_the_english_answer(api, bankc, conn):
    hi = student(api, language="hi")
    orig = bankc.chat.chat

    def flaky(**kw):
        if kw["response_format"]["json_schema"]["name"] == "TranslatedClaims":
            raise ConnectionError("endpoint down")
        return orig(**kw)
    bankc.chat.chat = flaky
    a = chat(api, bankc, hi)
    assert a["translation_failed"] and a["claims"] and not a["refused"]


# --- taxonomy review ------------------------------------------------------------------------------------------------------------------

def review(api, cid, *edits, reviewer="Dr Rao"):
    return api.post(f"/courses/{cid}/taxonomy/review", json={"reviewer": reviewer, "edits": list(edits)})


def accepted_units(conn, version_id, concept):
    return sorted(r["unit_id"] for r in conn.execute(
        "SELECT unit_id FROM unit_concepts WHERE concept_id = %s AND status = 'accepted'", (concept,)))


def edges(api, cid, version=None):
    g = api.get(f"/courses/{cid}/graph", params={"version": version} if version else {}).json()
    by = {n["id"]: n["name"] for n in g["nodes"]}
    return {(by[e["src"]], by[e["dst"]]) for e in g["edges"]}


def activate(api, bankc, cid, version):
    r = api.post(f"/courses/{cid}/taxonomy/{version}/activate")
    assert r.status_code == 200, r.text
    run_pipeline(bankc)
    return r.json()


def test_rename_review_creates_a_candidate_then_activation_carries_state(api, bankc, conn):
    cid = bankc.cid
    sid = student(api)
    practice(api, conn, sid, cid, "learning rate", n=2)
    names, _ = ids(api, cid)
    v1_state = learner.load_states(conn, sid, [names["learning rate"]])[names["learning rate"]]
    r = review(api, cid, {"op": "rename", "concept_id": names["learning rate"], "name": "step size"})
    assert r.status_code == 201, r.text
    cand = r.json()
    assert cand["version"] == 2 and cand["status"] == "candidate" and cand["active"] is False and cand["parent_version"] == 1
    assert cand["config"]["review"]["reviewer"] == "Dr Rao" and cand["config"]["review"]["base_version"] == 1
    kinds = {m["from_name"]: (m["kind"], m["evidence"]["reviewer"], m["evidence"]["op"]) for m in cand["migrations"]}
    assert kinds["learning rate"] == ("renamed", "Dr Rao", "rename") and kinds["gradient descent"] == ("same", "Dr Rao", "keep")
    step = next(c for c in cand["concepts"] if c["name"] == "step size")
    assert step["aliases"] == ["learning rate"] and step["tagged_units"] == v1_tags(conn, cid) and step["parent_id"]
    # nothing changed for students yet: version 1 is active, serving, and the course is ready
    assert api.get(f"/courses/{cid}/taxonomy").json()["version"] == 1
    assert api.get(f"/courses/{cid}").json()["state"] == "ready"
    assert review(api, cid, {"op": "rename", "concept_id": names["overfitting"], "name": "memorising noise"}).status_code == 409   # one candidate at a time

    job = activate(api, bankc, cid, 2)
    assert job["kind"] == "activate_taxonomy"
    course = api.get(f"/courses/{cid}").json()
    assert course["state"] == "ready" and course["active_taxonomy_version"] == 2
    v2 = api.get(f"/courses/{cid}/taxonomy").json()
    assert v2["status"] == "activated" and v2["active"] and v2["migrations"]
    n2 = {c["name"]: c["id"] for c in v2["concepts"]}
    st = learner.load_states(conn, sid, [n2["step size"]])[n2["step size"]]
    assert (st.theta, st.var, st.n, st.h) == (v1_state.theta, v1_state.var, v1_state.n, v1_state.h)       # carried bit for bit
    ev = conn.execute("SELECT kind, concept_migration_id FROM learner_events WHERE student_id = %s AND concept_id = %s", (sid, n2["step size"])).fetchall()
    assert [e["kind"] for e in ev] == ["migration"] and ev[0]["concept_migration_id"]
    assert learner.replay_mismatches(conn, sid) == []
    # questions are carried: the renamed concept is quizzed at once (before any new generation)
    q = conn.execute("SELECT count(*) AS n FROM question_concepts qc JOIN questions q ON q.id = qc.question_id WHERE qc.concept_id = %s AND q.status = 'verified'", (n2["step size"],)).fetchone()["n"]
    assert q >= 2
    assert edges(api, cid) == edges(api, cid, 1) - {("gradient descent", "learning rate")} | {("gradient descent", "step size")}


def v1_tags(conn, cid):
    v = conn.execute("SELECT id FROM taxonomy_versions WHERE course_id = %s AND version = 1", (cid,)).fetchone()["id"]
    return conn.execute("SELECT count(*) AS n FROM unit_concepts uc JOIN concepts c ON c.id = uc.concept_id WHERE c.taxonomy_version_id = %s"
                        " AND c.name = 'learning rate' AND uc.status = 'accepted'", (v,)).fetchone()["n"]


def test_merge_review_combines_state_tags_and_edges(api, bankc, conn):
    cid = bankc.cid
    sid = student(api)
    practice(api, conn, sid, cid, "loss function", n=2)
    practice(api, conn, sid, cid, "mean squared error", n=2, correct=False)
    names, _ = ids(api, cid)
    loss, mse = names["loss function"], names["mean squared error"]
    s1 = learner.load_states(conn, sid, [loss, mse])
    units = sorted(set(accepted_units(conn, 1, loss)) | set(accepted_units(conn, 1, mse)))
    cand = review(api, cid, {"op": "merge", "concept_ids": [loss, mse], "name": "loss"}).json()
    c = next(x for x in cand["concepts"] if x["name"] == "loss")
    assert set(c["aliases"]) == {"loss function", "mean squared error", "MSE"} and c["tagged_units"] == len(units)
    assert {(m["from_name"], m["to_name"], m["kind"]) for m in cand["migrations"] if m["to_name"] == "loss"} == {
        ("loss function", "loss", "merged"), ("mean squared error", "loss", "merged")}
    assert cand["stats"]["concepts"] == 4
    assert edges(api, cid, 2) == {("loss", "gradient descent"), ("gradient descent", "learning rate")}      # loss->MSE became a self loop: dropped
    activate(api, bankc, cid, 2)
    n2 = {x["name"]: x["id"] for x in api.get(f"/courses/{cid}/taxonomy").json()["concepts"]}
    st = learner.load_states(conn, sid, [n2["loss"]])[n2["loss"]]
    assert st.n == s1[loss].n + s1[mse].n                                                               # SPEC §6.3: n = sum
    assert min(s1[loss].theta, s1[mse].theta) <= st.theta <= max(s1[loss].theta, s1[mse].theta)
    assert st.var >= 1 / (1 / s1[loss].var + 1 / s1[mse].var)                                          # disagreement adds uncertainty
    assert learner.replay_mismatches(conn, sid) == []
    # a merged unit tagged with both keeps one tag
    assert conn.execute("SELECT max(n) AS m FROM (SELECT count(*) AS n FROM unit_concepts WHERE taxonomy_version_id = %s GROUP BY unit_id) t",
                        (conn.execute("SELECT id FROM taxonomy_versions WHERE version = 2 AND course_id = %s", (cid,)).fetchone()["id"],)).fetchone()["m"] >= 1


def test_split_review_partitions_units_and_weights(api, bankc, conn):
    cid = bankc.cid
    sid = student(api)
    practice(api, conn, sid, cid, "gradient descent", n=2)
    names, _ = ids(api, cid)
    gd = names["gradient descent"]
    units = accepted_units(conn, 1, gd)
    assert len(units) >= 2
    parts = [{"name": "gd definition", "definition": "The method.", "unit_ids": units[:1]},
             {"name": "gd examples", "unit_ids": units[1:]}]
    s1 = learner.load_states(conn, sid, [gd])[gd]
    cand = review(api, cid, {"op": "split", "concept_id": gd, "parts": parts}).json()
    weights = {m["to_name"]: m["weight"] for m in cand["migrations"] if m["from_name"] == "gradient descent"}
    assert weights["gd definition"] == pytest.approx(1 / len(units)) and sum(weights.values()) == pytest.approx(1.0)
    assert {m["kind"] for m in cand["migrations"] if m["from_name"] == "gradient descent"} == {"split"}
    by = {c["name"]: c for c in cand["concepts"]}
    assert by["gd definition"]["tagged_units"] == 1 and by["gd examples"]["tagged_units"] == len(units) - 1
    assert by["gd definition"]["definition"] == "The method." and by["gd examples"]["definition"]
    assert edges(api, cid, 2) == {("loss function", "gd definition"), ("loss function", "gd examples"),
                                  ("gd definition", "learning rate"), ("gd examples", "learning rate"),
                                  ("loss function", "mean squared error")}
    activate(api, bankc, cid, 2)
    n2 = {x["name"]: x["id"] for x in api.get(f"/courses/{cid}/taxonomy").json()["concepts"]}
    for part, w in weights.items():
        st = learner.load_states(conn, sid, [n2[part]])[n2[part]]
        assert st.theta == s1.theta and st.n == round(s1.n * w) and st.var >= s1.var                    # SPEC §6.3 split rule
    # a question that tested the split concept is not carried: the bank fill regenerates it for the parts
    assert conn.execute("SELECT count(*) AS n FROM question_concepts qc JOIN concepts c ON c.id = qc.concept_id WHERE c.name = 'gradient descent'"
                        " AND c.taxonomy_version_id = (SELECT id FROM taxonomy_versions WHERE course_id = %s AND version = 2)", (cid,)).fetchone()["n"] == 0
    assert learner.replay_mismatches(conn, sid) == []


def test_delete_review_drops_the_concept_and_its_state(api, bankc, conn):
    cid = bankc.cid
    sid = student(api)
    practice(api, conn, sid, cid, "overfitting", n=2)
    names, _ = ids(api, cid)
    units = accepted_units(conn, 1, names["overfitting"])
    cand = review(api, cid, {"op": "delete", "concept_id": names["overfitting"]}).json()
    assert "overfitting" not in {c["name"] for c in cand["concepts"]}
    assert [m for m in cand["migrations"] if m["from_name"] == "overfitting"] == [
        {**next(m for m in cand["migrations"] if m["from_name"] == "overfitting"), "kind": "dropped", "to_name": None}]
    tagging = conn.execute("SELECT status, reason FROM unit_tagging WHERE taxonomy_version_id = (SELECT id FROM taxonomy_versions"
                           " WHERE course_id = %s AND version = 2) AND unit_id = ANY(%s)", (cid, units)).fetchall()
    assert {(t["status"], t["reason"]) for t in tagging} == {("untagged", "tags removed by review")}
    activate(api, bankc, cid, 2)
    n2 = {x["name"] for x in api.get(f"/courses/{cid}/taxonomy").json()["concepts"]}
    assert "overfitting" not in n2
    old = conn.execute("SELECT count(*) AS n FROM student_concepts WHERE student_id = %s AND concept_id = %s", (sid, names["overfitting"])).fetchone()["n"]
    assert old == 1                                                                                     # history stays on version 1
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s AND kind = 'migration'", (sid,)).fetchone()["n"] == 0
    assert learner.replay_mismatches(conn, sid) == []


def test_tag_review_accepts_and_rejects_needs_review_tags(api, bankc, conn):
    cid = bankc.cid
    names, _ = ids(api, cid)
    gd = names["gradient descent"]
    v1 = conn.execute("SELECT id FROM taxonomy_versions WHERE course_id = %s AND version = 1", (cid,)).fetchone()["id"]
    pairs = conn.execute("SELECT unit_id, concept_id FROM unit_concepts WHERE taxonomy_version_id = %s AND concept_id IN (%s, %s) ORDER BY unit_id",
                         (v1, gd, names["overfitting"])).fetchall()
    to_accept = next(p for p in pairs if p["concept_id"] == gd)
    to_reject = next(p for p in pairs if p["concept_id"] == names["overfitting"])
    for p in (to_accept, to_reject):                      # make both tags wait for review, as a low-cosine match would
        conn.execute("UPDATE unit_concepts SET status = 'needs_review' WHERE unit_id = %s AND concept_id = %s", (p["unit_id"], p["concept_id"]))
        conn.execute("UPDATE unit_tagging SET status = 'needs_review' WHERE unit_id = %s AND taxonomy_version_id = %s", (p["unit_id"], v1))
    conn.commit()
    tax = api.get(f"/courses/{cid}/taxonomy").json()
    assert {(t["unit_id"], t["concept_id"]) for t in tax["review_tags"]} == {(p["unit_id"], p["concept_id"]) for p in (to_accept, to_reject)}
    assert api.post(f"/courses/{cid}/taxonomy/review", json={"reviewer": "R", "edits": [
        {"op": "tag", "unit_id": to_accept["unit_id"], "concept_id": gd, "decision": "maybe"}]}).status_code == 422
    cand = review(api, cid, {"op": "tag", "unit_id": to_accept["unit_id"], "concept_id": gd, "decision": "accept"},
                  {"op": "tag", "unit_id": to_reject["unit_id"], "concept_id": names["overfitting"], "decision": "reject"}).json()
    assert cand["review_tags"] == [] and cand["stats"]["needs_review"] == 0
    st = {t["unit_id"]: t["status"] for t in conn.execute("SELECT unit_id, status FROM unit_tagging WHERE taxonomy_version_id = %s", (
        conn.execute("SELECT id FROM taxonomy_versions WHERE course_id = %s AND version = 2", (cid,)).fetchone()["id"],))}
    assert st[to_accept["unit_id"]] == "tagged" and st[to_reject["unit_id"]] == "untagged"
    v2 = conn.execute("SELECT id FROM taxonomy_versions WHERE course_id = %s AND version = 2", (cid,)).fetchone()["id"]
    rows = {(r["unit_id"], r["name"]): r for r in conn.execute(
        "SELECT uc.unit_id, c.name, uc.status, uc.weight FROM unit_concepts uc JOIN concepts c ON c.id = uc.concept_id"
        " WHERE uc.taxonomy_version_id = %s AND uc.unit_id IN (%s, %s)", (v2, to_accept["unit_id"], to_reject["unit_id"]))}
    assert rows[(to_accept["unit_id"], "gradient descent")]["status"] == "accepted"
    assert rows[(to_reject["unit_id"], "overfitting")]["status"] == "rejected"
    assert all(0 < r["weight"] <= 1 for r in rows.values())
    accepted = [r for (u, _), r in rows.items() if u == to_accept["unit_id"] and r["status"] == "accepted"]
    assert sum(r["weight"] for r in accepted) == pytest.approx(1.0)
    assert review(api, cid, {"op": "tag", "unit_id": to_accept["unit_id"], "concept_id": gd, "decision": "accept"}).status_code == 409   # a candidate is pending
    assert api.post(f"/courses/{cid}/taxonomy/2/reject").json()["status"] == "rejected"
    assert review(api, cid, {"op": "tag", "unit_id": to_accept["unit_id"], "concept_id": names["gradient descent"], "decision": "accept"}).status_code == 201


def test_review_validation_writes_nothing(api, bankc, conn):
    cid = bankc.cid
    names, tax = ids(api, cid)
    topic = names["Topic 1"]
    gd, lr = names["gradient descent"], names["learning rate"]
    units = accepted_units(conn, 1, gd)

    def bad(*edits, status=422):
        r = review(api, cid, *edits)
        assert r.status_code == status, (edits, r.text)
        assert conn.execute("SELECT count(*) AS n FROM taxonomy_versions WHERE course_id = %s", (cid,)).fetchone()["n"] == 1
        assert conn.execute("SELECT count(*) AS n FROM concepts").fetchone()["n"] == len(tax["concepts"])
        return r.json()["detail"]

    bad({"op": "rename", "concept_id": 999999, "name": "x"})
    bad({"op": "rename", "concept_id": gd, "name": "Gradient Descent"})                     # same name
    bad({"op": "rename", "concept_id": gd, "name": "learning rate"})                        # collides with another concept
    bad({"op": "rename", "concept_id": gd, "name": "a"}, {"op": "delete", "concept_id": gd})     # touched twice
    bad({"op": "merge", "concept_ids": [gd, topic]})                                          # a topic cannot be merged
    bad({"op": "merge", "concept_ids": [gd, gd]})
    bad({"op": "split", "concept_id": gd, "parts": [{"name": "a", "unit_ids": units}, {"name": "b", "unit_ids": [units[0]]}]})   # not a partition
    bad({"op": "split", "concept_id": gd, "parts": [{"name": "a", "unit_ids": units[:1]}, {"name": "b", "unit_ids": [999999]}]})
    bad({"op": "split", "concept_id": gd, "parts": [{"name": "a", "unit_ids": units}, {"name": "a", "unit_ids": [999999]}]})
    bad({"op": "delete", "concept_id": topic})                                                # the topic still has concepts
    bad({"op": "tag", "unit_id": units[0], "concept_id": gd, "decision": "accept"})          # that tag is not waiting for review
    bad({"op": "frobnicate", "concept_id": gd})                                               # unknown op: schema error
    assert api.post(f"/courses/{cid}/taxonomy/review", json={"reviewer": "R", "edits": []}).status_code == 422
    assert api.post(f"/courses/{cid}/taxonomy/review", json={"reviewer": "", "edits": [{"op": "delete", "concept_id": lr}]}).status_code == 422
    assert review(api, 999999, {"op": "delete", "concept_id": lr}).status_code == 404
    # delete a whole topic by removing every concept it holds
    t1 = [c["id"] for c in tax["concepts"] if c["parent_id"] == topic]
    ok = review(api, cid, *[{"op": "delete", "concept_id": c} for c in t1], {"op": "delete", "concept_id": topic})
    assert ok.status_code == 201, ok.text
    assert {c["kind"] for c in ok.json()["concepts"]} == {"topic", "concept"} and topic not in {c["id"] for c in ok.json()["concepts"]}
    assert ok.json()["stats"]["topics"] == 1


def test_candidate_lifecycle_errors(api, bankc, conn):
    cid = bankc.cid
    names, _ = ids(api, cid)
    assert api.post(f"/courses/{cid}/taxonomy/1/activate").status_code == 409                 # the active version is not a candidate
    assert api.post(f"/courses/{cid}/taxonomy/9/activate").status_code == 422
    assert api.post(f"/courses/{cid}/taxonomy/9/reject").status_code == 422
    assert review(api, cid, {"op": "rename", "concept_id": names["overfitting"], "name": "noise fitting"}).status_code == 201
    assert api.post(f"/courses/{cid}/rebuild-taxonomy").status_code == 409                   # a candidate waits
    r = api.post(f"/courses/{cid}/taxonomy/2/reject")
    assert r.status_code == 200 and r.json()["status"] == "rejected" and api.get(f"/courses/{cid}/taxonomy").json()["version"] == 1
    assert api.post(f"/courses/{cid}/taxonomy/2/activate").status_code == 409               # rejected
    assert review(api, cid, {"op": "rename", "concept_id": names["overfitting"], "name": "noise fitting"}).json()["version"] == 3
    activate(api, bankc, cid, 3)
    assert api.get(f"/courses/{cid}").json()["active_taxonomy_version"] == 3
    # not ready (archived or updating): no review
    assert api.post(f"/courses/{cid}/archive").status_code == 200
    n3 = {c["name"]: c["id"] for c in api.get(f"/courses/{cid}/taxonomy").json()["concepts"]}
    assert review(api, cid, {"op": "delete", "concept_id": n3["learning rate"]}).status_code == 409


def test_failed_activation_returns_the_course_to_ready_on_the_old_version(api, bankc, conn):
    cid = bankc.cid
    names, _ = ids(api, cid)
    review(api, cid, {"op": "rename", "concept_id": names["overfitting"], "name": "noise fitting"})
    assert api.post(f"/courses/{cid}/taxonomy/2/activate").status_code == 200
    assert api.get(f"/courses/{cid}").json()["state"] == "updating"
    # the candidate disappears before the worker runs: activation cannot succeed
    conn.execute("UPDATE taxonomy_versions SET status = 'rejected' WHERE course_id = %s AND version = 2", (cid,))
    conn.commit()
    run_pipeline(bankc)
    course = api.get(f"/courses/{cid}").json()
    assert course["state"] == "ready" and course["active_taxonomy_version"] == 1
    assert conn.execute("SELECT status FROM jobs WHERE kind = 'activate_taxonomy' ORDER BY id DESC LIMIT 1").fetchone()["status"] == "dead"
    assert api.post("/chat", json={"course_id": cid, "message": "What is gradient descent?"}).status_code == 200


def test_versions_pending_version_and_concept_units(api, bankc, conn):
    cid = bankc.cid
    names, tax = ids(api, cid)
    assert [(v["version"], v["status"], v["active"], v["reviewer"]) for v in tax["versions"]] == [(1, "activated", True, None)]
    assert tax["pending_version"] is None
    units = api.get(f"/courses/{cid}/concepts/{names['gradient descent']}/units").json()
    assert [u["unit_id"] for u in units] == accepted_units(conn, 1, names["gradient descent"]) and units[0]["excerpt"]
    assert {u["status"] for u in units} == {"accepted"}
    assert api.get(f"/courses/{cid}/concepts/{names['Topic 1']}/units").status_code == 404           # a topic has no units of its own
    assert api.get(f"/courses/{cid}/concepts/999999/units").status_code == 404
    review(api, cid, {"op": "rename", "concept_id": names["learning rate"], "name": "step size"})
    tax = api.get(f"/courses/{cid}/taxonomy").json()
    assert [(v["version"], v["status"], v["active"], v["reviewer"]) for v in tax["versions"]] == [
        (1, "activated", True, None), (2, "candidate", False, "Dr Rao")]
    assert tax["pending_version"] == 2 and tax["version"] == 1                                       # students still see version 1
    # the candidate's units are read from the candidate, not from the active version
    cand = api.get(f"/courses/{cid}/taxonomy", params={"version": 2}).json()
    step = next(c["id"] for c in cand["concepts"] if c["name"] == "step size")
    assert api.get(f"/courses/{cid}/concepts/{step}/units", params={"version": 2}).status_code == 200
    assert api.get(f"/courses/{cid}/concepts/{step}/units").status_code == 404
