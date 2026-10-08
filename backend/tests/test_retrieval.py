import pymupdf
import pytest
from conftest import CORPUS

from app import retrieval


def search(stack, course_id, q, **kw):
    with stack.pool.connection() as c:
        return retrieval.search(c, stack.models, stack.settings, q, course_id, **kw)


def pdf_with(text: str) -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 300), text)
    return doc.tobytes()


def test_finds_the_right_page_and_persists_every_candidate(stack, ingest, conn):
    cid, _ = ingest(CORPUS)
    r = search(stack, cid, "What is gradient descent?")
    assert r.sufficient and r.units[0].rerank_score is not None
    top = conn.execute("SELECT page FROM content_units WHERE id = %s", (r.units[0].unit_id,)).fetchone()
    assert top["page"] == 4
    rows = conn.execute("SELECT * FROM retrieval_results WHERE retrieval_id = %s", (r.id,)).fetchall()
    assert len(rows) >= len(r.units) and all(x["via"] == "direct" and x["graph_path"] is None for x in rows)
    ranked = sorted((x for x in rows if x["final_rank"]), key=lambda x: x["final_rank"])
    assert [x["unit_id"] for x in ranked] == [u.unit_id for u in r.units]
    assert all(x["rrf"] > 0 and x["rerank_score"] is not None for x in rows)
    rec = conn.execute("SELECT * FROM retrievals WHERE id = %s", (r.id,)).fetchone()
    assert rec["mode"] == "full" and rec["reranker_model_id"] and rec["sufficiency_threshold_id"] and rec["sufficient"]
    th = conn.execute("SELECT * FROM thresholds WHERE id = %s", (rec["sufficiency_threshold_id"],)).fetchone()
    assert th["method"] == "provisional" and th["model_id"] == rec["reranker_model_id"]
    assert conn.execute("SELECT count(*) AS n FROM model_runs WHERE id = %s", (rec["sufficiency_run_id"],)).fetchone()["n"] == 1


def test_courses_are_isolated(stack, ingest):
    a, _ = ingest(pdf_with("Zebra crossing rules apply to pedestrians and drivers in city A."))
    b, _ = ingest(pdf_with("Zebra crossing rules apply to pedestrians and drivers in city B."))
    ra, rb = search(stack, a, "zebra crossing rules"), search(stack, b, "zebra crossing rules")
    with stack.pool.connection() as c:
        owner = lambda r: {c.execute("SELECT course_id FROM content_units WHERE id = %s", (u.unit_id,)).fetchone()["course_id"]  # noqa: E731
                           for u in r.units}
        assert owner(ra) == {a} and owner(rb) == {b}
    other = search(stack, a, "gradient descent learning rate")
    assert not other.sufficient and all("Zebra" in t for t in other.texts.values())   # nothing from course B leaks in


def test_ineligible_units_are_never_returned(stack, ingest, conn):
    cid, sid = ingest(pdf_with("Quokkas are small marsupials found on Rottnest Island."))
    _, sid2 = ingest(pdf_with("Quokka sanctuaries protect marsupials."), cid)
    assert len(search(stack, cid, "quokka marsupials").units) == 2
    # retired unit
    conn.execute("UPDATE content_units SET retired_at = now() WHERE source_id = %s", (sid2,))
    # generated unit with the same words
    run = conn.execute("""INSERT INTO model_runs (model_id, role, prompt_id, input_sha256, status)
                          SELECT m.id, 'gen', p.id, 'x', 'ok' FROM model_configs m, prompts p
                          WHERE m.name = 'qwen' AND p.name = 'answer' LIMIT 1 RETURNING id""").fetchone()["id"]
    emb = "[" + ",".join(["0.03"] * 1024) + "]"
    conn.execute("""INSERT INTO content_units (course_id, origin, modality, text, content_sha256, model_run_id, embedding,
                                               embedding_model_id)
                    VALUES (%s, 'generated', 'note', 'quokka marsupials summary note', 'x', %s, %s::vector,
                            (SELECT id FROM model_configs WHERE name = 'bge-m3'))""", (cid, run, emb))
    conn.commit()
    r = search(stack, cid, "quokka marsupials")
    assert [u.origin for u in r.units] == ["source"] and len(r.units) == 1
    # a source that is not ready contributes nothing
    conn.execute("UPDATE sources SET state = 'processing' WHERE id = %s", (sid,))
    conn.commit()
    r2 = search(stack, cid, "quokka marsupials")
    assert r2.units == [] and not r2.sufficient


def test_scope_by_source_and_validation(stack, ingest):
    cid, _ = ingest(pdf_with("Axolotls regenerate limbs and live in Lake Xochimilco."))
    _, s2 = ingest(pdf_with("Axolotls are studied for regeneration research."), cid)
    r = search(stack, cid, "axolotls regenerate", scope={"source_ids": [s2]})
    with stack.pool.connection() as c:
        assert {c.execute("SELECT source_id FROM content_units WHERE id = %s", (u.unit_id,)).fetchone()["source_id"]
                for u in r.units} == {s2}
    _, other_src = ingest(pdf_with("Something else entirely about volcanoes."))
    with pytest.raises(retrieval.RetrievalError, match="not in this course"):
        search(stack, cid, "axolotls", scope={"source_ids": [other_src]})
    with pytest.raises(retrieval.RetrievalError, match="unsupported scope"):
        search(stack, cid, "axolotls", scope={"chapter": [1]})
    with pytest.raises(retrieval.RetrievalError, match="not in the active taxonomy"):   # the test course has no concepts
        search(stack, cid, "axolotls", scope={"concept_ids": [1]})
    with pytest.raises(retrieval.RetrievalError, match="list of integers"):
        search(stack, cid, "axolotls", scope={"source_ids": ["1"]})


def test_modes(stack, ingest, conn):
    cid, _ = ingest(CORPUS)
    for mode in ("vector", "hybrid"):
        r = search(stack, cid, "entropy of a set of labels", mode=mode)
        assert r.units and all(u.rerank_score is None for u in r.units) and r.top_rerank_score is None
        rec = conn.execute("SELECT reranker_model_id, sufficiency_threshold_id FROM retrievals WHERE id = %s", (r.id,)).fetchone()
        assert rec["reranker_model_id"] is None and rec["sufficiency_threshold_id"] is None
    with pytest.raises(retrieval.RetrievalError, match="unknown mode"):
        search(stack, cid, "x", mode="bm25")


def test_sufficiency_needs_score_and_verifier(stack, ingest):
    cid, _ = ingest(CORPUS)
    stack.chat.sufficient_hook = lambda q, ok: False            # verifier says no although the score is high
    r = search(stack, cid, "What is entropy?")
    assert not r.sufficient and r.top_rerank_score >= 0.35 and r.sufficiency_run_id
    stack.chat.sufficient_hook = None
    calls = len(stack.chat.calls)
    off = search(stack, cid, "Who won the 1966 FIFA World Cup?")
    assert not off.sufficient and off.top_rerank_score < 0.35
    assert len(stack.chat.calls) == calls                        # score below the bar: the verifier is not even asked


def test_empty_course_is_insufficient_without_llm_calls(stack, conn):
    cid = conn.execute("INSERT INTO courses (name) VALUES ('empty') RETURNING id").fetchone()["id"]
    conn.commit()
    r = search(stack, cid, "anything")
    assert r.units == [] and not r.sufficient and stack.chat.calls == []


def test_threshold_rules(stack, ingest, conn, make_settings):
    cid, _ = ingest(CORPUS)
    strict = stack.settings.model_copy(update={"allow_provisional_thresholds": False})
    with stack.pool.connection() as c, pytest.raises(retrieval.ThresholdMissing):
        retrieval.search(c, stack.models, strict, "What is entropy?", cid)
    rid = conn.execute("SELECT id FROM model_configs WHERE name = 'bge-rr'").fetchone()["id"]
    conn.execute("""INSERT INTO thresholds (name, model_id, value, method, objective, calibration_sha, n_samples, distribution)
                    VALUES ('sufficiency', %s, 1.5, 'calibrated', 'refusal_f1', 'abc', 10, '{}')""", (rid,))
    conn.commit()
    with stack.pool.connection() as c:
        r = retrieval.search(c, stack.models, strict, "What is entropy?", cid)   # calibrated row: allowed and stricter
    assert not r.sufficient and r.top_rerank_score == 1.0
