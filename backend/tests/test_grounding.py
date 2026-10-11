
import pytest
from app import grounding, retrieval, tutor
from app.llm import Models
from app.main import create_app
from app.models import VerificationLevel
from conftest import CORPUS
from fastapi.testclient import TestClient

Q = "What is gradient descent?"


@pytest.fixture
def course(stack, ingest):
    cid, _ = ingest(CORPUS)
    return cid


def ask(stack, cid, q=Q, settings=None, models=None):
    s = settings or stack.settings
    with stack.pool.connection() as c:
        found = retrieval.search(c, models or stack.models, s, q, cid)
        return grounding.answer(c, models or stack.models, s, q, found), found


def verifier_calls(stack):
    return [c for c in stack.chat.calls if c["schema"] == "ClaimVerdicts"]


def rows(conn, sql, *a):
    return conn.execute(sql, a).fetchall()


def two_claims(top_unit, bogus):
    def hook(q, passages, claims):
        return [{"text": "Gradient descent minimises a loss function.", "citation_ids": [top_unit(passages)], "kind": "source"},
                *bogus]
    return hook


def first(passages):
    return next(iter(passages))


def test_supported_claim_is_cited_and_persisted(stack, course, conn):
    ans, _ = ask(stack, course)
    assert not ans.refused and ans.verification_level == VerificationLevel.CROSS_FAMILY
    assert [c.kind for c in ans.claims] == ["source"] and ans.claims[0].citation_ids == [ans.citations[0].unit_id]
    a = conn.execute("SELECT * FROM answers WHERE id = %s", (ans.answer_id,)).fetchone()
    v = conn.execute("SELECT * FROM verifications WHERE id = %s", (a["verification_id"],)).fetchone()
    assert v["level"] == 3 and v["generator_run_id"] != v["verifier_run_id"] and v["passed"]
    cl = rows(conn, "SELECT * FROM answer_claims WHERE answer_id = %s", ans.answer_id)
    assert [(c["disposition"], c["verdict"]) for c in cl] == [("source", "supported")]
    cc = rows(conn, "SELECT * FROM claim_citations WHERE answer_id = %s", ans.answer_id)
    assert [(c["unit_id"], c["supported"], c["unit_origin"]) for c in cc] == [(ans.citations[0].unit_id, True, "source")]


def test_verifier_runs_are_fresh_not_replayed(stack, course):
    ask(stack, course)
    n = len(verifier_calls(stack))
    ask(stack, course)
    assert len(verifier_calls(stack)) == n + 1


def test_citation_outside_retrieved_set_is_stripped(stack, course, conn):
    stack.chat.answer_hook = lambda q, p, c: [{"text": c[0]["text"], "citation_ids": [c[0]["citation_ids"][0], 987654],
                                               "kind": "source"}]
    ans, _ = ask(stack, course)
    assert ans.claims[0].citation_ids == [ans.citations[0].unit_id]
    assert 987654 not in [r["unit_id"] for r in rows(conn, "SELECT unit_id FROM claim_citations")]
    assert "987654" not in verifier_calls(stack)[-1]["user"]


def test_claim_with_only_invalid_citations_is_unsupported_without_verifier_call(stack, course, conn):
    stack.chat.answer_hook = lambda q, p, c: [{"text": "Gradient descent was invented in 1847.", "citation_ids": [987654],
                                               "kind": "source"}]
    ans, _ = ask(stack, course)
    assert ans.refused and ans.refusal_reason == "no_supported_claims" and verifier_calls(stack) == []
    cl = rows(conn, "SELECT * FROM answer_claims WHERE answer_id = %s", ans.answer_id)
    assert [(c["verdict"], c["disposition"]) for c in cl] == [("unsupported", "dropped")]
    assert ans.nearest                                                    # refusal still offers the nearest material


def test_unsupported_claim_is_dropped_when_outside_knowledge_is_off(stack, course, conn):
    stack.chat.answer_hook = lambda q, p, c: [
        *c, {"text": "Gradient descent was invented in 1847.", "citation_ids": [first(p)], "kind": "source"},
        {"text": "Gradients are covered in calculus courses.", "citation_ids": [], "kind": "outside"}]
    ans, _ = ask(stack, course)
    assert [c.text for c in ans.claims] == [c.text for c in ans.claims if c.kind == "source"] and len(ans.claims) == 1
    cl = {c["idx"]: c for c in rows(conn, "SELECT * FROM answer_claims WHERE answer_id = %s", ans.answer_id)}
    assert [(cl[i]["disposition"], cl[i]["verdict"]) for i in (0, 1, 2)] == [
        ("source", "supported"), ("dropped", "unsupported"), ("dropped", None)]
    assert not ans.outside_knowledge_enabled


def test_outside_knowledge_when_enabled_is_separate_and_uncited(stack, course, conn):
    s = stack.settings.model_copy(update={"allow_outside_knowledge": True})
    stack.chat.answer_hook = lambda q, p, c: [
        *c, {"text": "Gradient descent was invented in 1847.", "citation_ids": [first(p)], "kind": "source"},
        {"text": "Gradients are covered in calculus courses.", "citation_ids": [], "kind": "outside"}]
    ans, _ = ask(stack, course, settings=s)
    assert [c.kind for c in ans.claims] == ["source", "outside", "outside"] and ans.outside_knowledge_enabled
    assert all(c.citation_ids == [] for c in ans.claims if c.kind == "outside")
    cc = rows(conn, "SELECT claim_idx FROM claim_citations WHERE answer_id = %s", ans.answer_id)
    assert {c["claim_idx"] for c in cc} == {0}                            # only the supported source claim is cited
    assert len(ans.citations) == 1
    # an answer made only of outside claims is still a refusal
    stack.chat.answer_hook = lambda q, p, c: [{"text": "Calculus is useful.", "citation_ids": [], "kind": "outside"}]
    assert ask(stack, course, "Define gradient descent.", settings=s)[0].refusal_reason == "no_supported_claims"


@pytest.mark.parametrize("name, hook", [
    ("missing verdict", lambda claims, v: []),
    ("duplicated verdict", lambda claims, v: v + v),
    ("conflicting duplicates", lambda claims, v: [*v, {**v[0], "verdict": "unsupported", "supporting_unit_ids": []}]),
    ("wrong index", lambda claims, v: [{**x, "idx": x["idx"] + 5} for x in v]),
    ("support outside the claim's citations", lambda claims, v: [{**x, "supporting_unit_ids": [987654]} for x in v]),
    ("supported without support", lambda claims, v: [{**x, "supporting_unit_ids": []} for x in v]),
])
def test_bad_verdicts_fail_closed(stack, course, hook, name):
    stack.chat.verdict_hook = hook
    ans, _ = ask(stack, course)
    assert ans.refused and ans.refusal_reason == "no_supported_claims" and ans.claims == [], name


def test_invalid_verifier_output_fails_closed(stack, course, conn):
    stack.chat.raw_hook = lambda name: "garbage" if name == "ClaimVerdicts" else None
    ans, _ = ask(stack, course)
    assert ans.refused and ans.refusal_reason == "no_supported_claims"
    statuses = [r["status"] for r in rows(conn, "SELECT status FROM model_runs WHERE role = 'verify' ORDER BY id")]
    assert statuses.count("invalid_output") == 2                          # one retry, then fail closed
    assert rows(conn, "SELECT id FROM verifications") == []


def test_partial_and_contradicted_are_not_shown(stack, course):
    for label in ("partial", "contradicted"):
        stack.chat.verdict_hook = lambda claims, v, label=label: [{**x, "verdict": label, "supporting_unit_ids": []} for x in v]
        assert ask(stack, course)[0].refused


def test_verification_level_below_minimum_refuses(stack, course, make_settings, conn):
    same = {"kind": "llm", "name": "qwen", "family": "qwen", "version": "1"}
    weak = make_settings(database_url=stack.settings.database_url, data_dir=stack.settings.data_dir,
                         allow_provisional_thresholds=True, verify=same, verify_min_level=1,
                         parser=stack.settings.parser.model_dump())
    models = Models(weak, stack.pool, chat=stack.chat, embedder=stack.embedder, reranker=stack.reranker)
    strict = weak.model_copy(update={"verify_min_level": VerificationLevel.CROSS_MODEL})
    ans, _ = ask(stack, course, settings=strict, models=models)
    assert ans.refused and ans.verification_level == VerificationLevel.SELF
    cl = rows(conn, "SELECT disposition FROM answer_claims WHERE answer_id = %s", ans.answer_id)
    assert {c["disposition"] for c in cl} == {"dropped"}
    ok, _ = ask(stack, course, settings=weak, models=models)              # allowed when the minimum is level 1
    assert not ok.refused and ok.verification_level == VerificationLevel.SELF


def test_claims_are_verified_in_batches_with_one_verification_each(stack, course, conn):
    s = stack.settings.model_copy(update={"claim_verify_batch_size": 2})
    stack.chat.answer_hook = lambda q, p, c: [
        {"text": "Gradient descent minimises a loss function.", "citation_ids": [first(p)], "kind": "source"}] * 5
    before = len(verifier_calls(stack))
    ans, _ = ask(stack, course, settings=s)
    assert len(verifier_calls(stack)) - before == 3 and len(ans.claims) == 5 and len(ans.citations) == 1
    assert len(rows(conn, "SELECT id FROM verifications")) == 3
    # each verifier call saw only its own claims' passages
    assert verifier_calls(stack)[-1]["user"].count("Claim idx") == 1


def test_generated_units_cannot_be_cited(stack, course, conn):
    with pytest.raises(Exception, match="claim_citations"):
        conn.execute("""INSERT INTO claim_citations (answer_id, claim_idx, unit_id, unit_origin, supported)
                        VALUES (1, 0, 1, 'generated', false)""")


# --- chat route: state rules, history, student ---------------------------------------------------

@pytest.fixture
def client(stack):
    with TestClient(create_app(stack.settings, stack.factory)) as c:
        c.stack = stack
        yield c


def test_chat_state_rules_and_validation(client, ingest, conn):
    cid = client.post("/courses", json={"name": "c"}).json()["id"]
    chat = lambda **kw: client.post("/chat", json={"course_id": cid, "message": "What is entropy?", **kw})  # noqa: E731
    assert chat().status_code == 409                                     # created
    ingest(CORPUS, cid)
    assert chat().status_code == 200                                     # serving (ingested, taxonomy active)
    assert chat(student_id=4242).status_code == 404
    assert client.post("/chat", json={"course_id": cid, "message": ""}).status_code == 422
    assert client.post("/chat", json={"course_id": 9999, "message": "hi"}).status_code == 404
    assert chat(scope={"source_ids": [999]}).status_code == 422
    assert chat(scope={"nonsense": 1}).status_code == 422
    busy = client.post("/courses", json={"name": "b"}).json()["id"]
    conn.execute("INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (%s, 'created', 'ingesting', 't')",
                 (busy,))
    conn.commit()
    assert client.post(f"/courses/{busy}/archive").status_code == 409    # ingesting cannot be archived
    assert client.post("/chat", json={"course_id": busy, "message": "hi"}).status_code == 409
    done = client.post("/courses", json={"name": "d"}).json()["id"]
    assert client.post(f"/courses/{done}/archive").json()["state"] == "archived"
    assert client.post("/chat", json={"course_id": done, "message": "hi"}).status_code == 409


def test_chat_persists_messages_and_uses_one_demo_student(client, ingest, conn):
    cid, _ = ingest(CORPUS)
    for q in (Q, "Who won the 1966 FIFA World Cup?"):
        assert client.post("/chat", json={"course_id": cid, "message": q}).status_code == 200
    assert [r["role"] for r in rows(conn, "SELECT role FROM chat_messages ORDER BY id")] == ["user", "assistant"] * 2
    assert len(rows(conn, "SELECT id FROM students")) == 1


def test_history_carries_source_claims_only(client, ingest):
    cid, _ = ingest(CORPUS)
    s = client.stack
    s.settings.allow_outside_knowledge = True
    try:
        s.chat.answer_hook = lambda q, p, c: [*c, {"text": "OUTSIDE-SENTINEL fact.", "citation_ids": [], "kind": "outside"}]
        first_ans = client.post("/chat", json={"course_id": cid, "message": Q}).json()
        assert any(c["kind"] == "outside" for c in first_ans["claims"])
        s.chat.answer_hook = None
        client.post("/chat", json={"course_id": cid, "message": "What is the learning rate?"})
    finally:
        s.settings.allow_outside_knowledge = False
    prompt = [c for c in s.chat.calls if c["schema"] == "DraftLesson"][-1]["user"]
    assert "user: What is gradient descent?" in prompt and "minimises a loss function" in prompt
    assert "OUTSIDE-SENTINEL" not in prompt


def test_conversation_is_saved_with_its_scope_and_can_be_cleared(client, ingest):
    cid, sid = ingest(CORPUS)
    scoped = client.post("/chat", json={"course_id": cid, "message": Q, "response_mode": "deep",
                                        "scope": {"source_ids": [sid]}}).json()
    plain = client.post("/chat", json={"course_id": cid, "message": "What is the learning rate?"}).json()
    turns = client.get(f"/courses/{cid}/chat").json()
    assert [t["question"] for t in turns] == [Q, "What is the learning rate?"]
    assert turns[0]["response_mode"] == "deep" and [s["id"] for s in turns[0]["sources"]] == [sid]
    assert turns[0]["sources"][0]["filename"] and turns[1]["sources"] == [] and turns[1]["response_mode"] == "brief"
    assert turns[0]["answer"]["answer_id"] == scoped["answer_id"] and turns[1]["answer"] == plain   # shown as it was sent
    assert client.delete(f"/courses/{cid}/chat").status_code == 204
    assert client.get(f"/courses/{cid}/chat").json() == []
    client.post("/chat", json={"course_id": cid, "message": "What is a loss function?"})
    prompt = [c for c in client.stack.chat.calls if c["schema"] == "DraftLesson"][-1]["user"]
    assert "user: What is gradient descent?" not in prompt                  # a cleared conversation is not history
    assert [t["question"] for t in client.get(f"/courses/{cid}/chat").json()] == ["What is a loss function?"]
    assert client.get("/courses/9999/chat").status_code == 404


def test_a_question_is_shown_while_it_is_answered_and_a_failure_is_kept(client, ingest, conn):
    cid, _ = ingest(CORPUS)
    sid = conn.execute("SELECT id FROM students").fetchone()["id"]
    assert client.post("/chat", json={"course_id": cid, "message": Q, "scope": {"source_ids": [999]}}).status_code == 422
    for minutes in (1, tutor.PENDING_MINUTES + 1):                            # in flight, and left by a stopped server
        conn.execute("""INSERT INTO chat_messages (student_id, course_id, role, text, response_mode, created_at)
                        VALUES (%s, %s, 'user', %s, 'brief', now() - make_interval(mins => %s))""",
                     (sid, cid, f"asked {minutes} min ago", minutes))
    conn.commit()
    turns = client.get(f"/courses/{cid}/chat").json()
    assert [(t["status"], t["answer"]) for t in turns] == [("failed", None), ("pending", None), ("failed", None)]
    assert "source" in turns[0]["error"] and turns[2]["error"] == tutor.ANSWER_INTERRUPTED and turns[1]["error"] is None


def test_answers_saved_before_whole_answers_were_kept_are_rebuilt(client, ingest, conn):
    cid, _ = ingest(CORPUS)
    first = client.post("/chat", json={"course_id": cid, "message": Q}).json()
    second = client.post("/chat", json={"course_id": cid, "message": "What is the speed of light in a vacuum?"}).json()
    # as 0015 found them: answers not linked to their questions and not saved whole
    conn.execute("UPDATE chat_messages SET question_id = NULL, answer = NULL WHERE role = 'assistant'")
    conn.commit()
    turns = client.get(f"/courses/{cid}/chat").json()
    assert [t["status"] for t in turns] == ["answered", "answered"]
    for saved, sent in zip(turns, (first, second), strict=True):
        a = saved["answer"]
        assert a["answer_id"] == sent["answer_id"] and a["refused"] == sent["refused"]
        assert [(c["text"], c["kind"], c["citation_ids"]) for c in a["claims"]] == \
            [(c["text"], c["kind"], sorted(c["citation_ids"])) for c in sent["claims"]]
        assert {c["unit_id"] for c in a["citations"]} == {c["unit_id"] for c in sent["citations"]}
        assert [c["unit_id"] for c in a["nearest"]] == [c["unit_id"] for c in sent["nearest"]]
        assert a["lesson"] == sent["lesson"]
    assert conn.execute("SELECT count(*) AS n FROM chat_messages WHERE answer IS NULL AND role = 'assistant'").fetchone()["n"] == 0


def test_an_account_cannot_start_duplicate_concurrent_answers(client, ingest, conn):
    from app.main import CHAT_LOCK_NAMESPACE

    cid, _ = ingest(CORPUS)
    user_id = client.test_user_id
    conn.execute("SELECT pg_advisory_lock(%s, %s)", (CHAT_LOCK_NAMESPACE, user_id))
    try:
        result = client.post("/chat", json={"course_id": cid, "message": Q})
        assert result.status_code == 429 and result.headers["retry-after"] == "5"
        assert "already being prepared" in result.json()["detail"]
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s, %s)", (CHAT_LOCK_NAMESPACE, user_id))
    conn.commit()
    assert client.post("/chat", json={"course_id": cid, "message": Q}).status_code == 200
    # A successful request released its session lock before returning the pooled connection.
    assert conn.execute("SELECT pg_try_advisory_lock(%s, %s) AS held", (CHAT_LOCK_NAMESPACE, user_id)).fetchone()["held"]
    conn.execute("SELECT pg_advisory_unlock(%s, %s)", (CHAT_LOCK_NAMESPACE, user_id))
