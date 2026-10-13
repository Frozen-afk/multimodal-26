"""Slice 4: figures from PDFs and slide decks. A diagram with no text is found through its derived AI description;
the crop is stored once; retries and failures leave exactly one consistent set of units, files and artifact rows."""

import struct
import zipfile
from pathlib import Path

import pymupdf
import pytest
from app import jobs, retrieval
from app.ingest import figures
from app.ingest.pdf import Block, Picture, parse_document
from fakes import DIAGRAM, make_pdf, make_pptx

DESC = ("Neural network diagram: a neural network with input layers, hidden layers and output layers; "
        "arrows show data flowing along arrows between layers")
TEXT = "Backpropagation computes the gradient of the loss with respect to every weight in the model."


def drain(worker, limit=40):
    for _ in range(limit):
        if not worker.run_once():
            return


def units(conn, sid, **where):
    sql = "SELECT * FROM content_units WHERE source_id = %s" + "".join(f" AND {k} = %s" for k in where) + " ORDER BY order_idx"
    return conn.execute(sql, (sid, *where.values())).fetchall()


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def data_dir(api) -> Path:
    return Path(api.stack.settings.data_dir)


@pytest.fixture
def diagram_vlm(api):
    api.stack.chat.vlm_hook = lambda img, ctx, default: DESC if "figure on page" in ctx else default
    return api


def upload_ok(api, data, name):
    r = api.up(data, name)
    assert r.status_code == 201, r.text
    return r.json()["source"]["id"], r.json()["job"]["id"]


# --- detection and planning (no database) ---------------------------------------------------------------------

def test_pymupdf_finds_vector_diagram_and_ignores_table_rules(tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(make_pdf([(TEXT, True), (TEXT, False)]))
    doc = parse_document(p, "pymupdf")
    assert [(f.page, [round(x) for x in f.bbox]) for f in doc.pictures] == [(1, [122, 430, 503, 590])]


def test_hidden_or_empty_figure_does_not_break_visible_pdf_content(tmp_path):
    # A crop outside a small slide page previously reached MuPDF's PNG writer as a zero-height pixmap.
    pictures = [Picture(1, (54, 326, 332, 498)), Picture(1, (10, 10, 10, 20)),
                Picture(1, (200, 100, 500, 400))]
    plans = figures.plan_figures([], pictures, [(300, 200)], slides=False)
    assert len(plans) == 1 and plans[0].bbox == (200, 100, 300, 200)
    path = tmp_path / "small-slide.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=300, height=200)
        doc.save(path)
    with figures.Renderer(path) as renderer:
        assert all(v > 0 for v in png_size(renderer.png(plans[0])))
        with pytest.raises(ValueError, match="no visible area"):
            renderer.png(figures.FigurePlan(1, (54, 326, 332, 498), "invalid", "figure", "test"))


def test_slide_render_skipped_when_text_covers_most_of_the_page():
    size = (720.0, 405.0)
    dense = [Block(1, "text", "x", (0, 0, 720, 340))]          # 84% of the page
    sparse = [Block(2, "text", "x", (40, 40, 400, 100))]
    assert figures.text_ratio(dense, size) > 0.8 and figures.text_ratio(sparse, size) < 0.2
    plans = figures.plan_figures(dense + sparse, [Picture(2, (100, 150, 300, 300))], [size, size], slides=True)
    assert [(p.key, p.kind, p.bbox) for p in plans] == [
        ("p2:f0", "figure", (100, 150, 300, 300)), ("p2:slide", "slide", (0.0, 0.0, 720.0, 405.0))]
    pdf_plans = figures.plan_figures(dense + sparse, [Picture(2, (100, 150, 300, 300))], [size, size], slides=False)
    assert [p.key for p in pdf_plans] == ["p2:f0"]             # a plain PDF gets no full-page renders


# --- PDF figures ----------------------------------------------------------------------------------------------

def test_pdf_figure_becomes_a_derived_unit_with_image_and_provenance(diagram_vlm, conn):
    api = diagram_vlm
    sid, jid = upload_ok(api, make_pdf([(TEXT, False), ("Appendix notes about nothing in particular.", True)]), "book.pdf")
    drain(api.stack.worker)
    [fig] = units(conn, sid, origin="derived")
    assert (fig["modality"], fig["page"], fig["ingest_key"], fig["text"]) == ("figure", 2, "p2:f0", DESC)
    assert [round(x) for x in fig["bbox"]] == [122, 430, 503, 590]
    assert fig["t_start"] is None and fig["extraction_run_id"] is None and fig["embedding"] is not None
    run = conn.execute("SELECT m.role, p.name, m.status FROM model_runs m JOIN prompts p ON p.id = m.prompt_id WHERE m.id = %s",
                       (fig["model_run_id"],)).fetchone()
    assert dict(run) == {"role": "vlm", "name": "describe_figure", "status": "ok"}
    art = conn.execute("SELECT * FROM source_artifacts WHERE unit_id = %s", (fig["id"],)).fetchone()
    data = (data_dir(api) / art["path"]).read_bytes()
    assert art["kind"] == "figure" and art["bytes"] == len(data) and len(data) > 100
    # cropped at 150 dpi: 381 x 160 pt -> about 794 x 333 px, and it is the image the VLM saw
    w, h = png_size(data)
    assert abs(w - 381 * 150 / 72) <= 2 and abs(h - 160 * 150 / 72) <= 2
    assert api.stack.chat.images == [data]
    assert api.get(f"/units/{fig['id']}/image", params={"course_id": api.cid}).content == data
    assert api.get(f"/units/{fig['id']}/image", params={"course_id": api.cid + 1}).status_code == 404
    text_unit = units(conn, sid, origin="source")[0]
    assert api.get(f"/units/{text_unit['id']}/image").status_code == 404
    # the figure sits in reading order after the text that starts above it, and order_idx is gap free
    assert [u["order_idx"] for u in units(conn, sid)] == list(range(len(units(conn, sid))))
    assert jobs.get_job(conn, jid)["status"] == "succeeded"


def test_diagram_only_query_retrieves_the_derived_figure_unit(diagram_vlm, conn, ingest):
    api = diagram_vlm
    cid, sid = ingest(make_pdf([(TEXT, False), ("Appendix notes about nothing in particular.", True)]), name="book.pdf")
    [fig] = units(conn, sid, origin="derived")
    conn.commit()
    with api.stack.pool.connection() as c:
        found = retrieval.search(c, api.stack.models, api.stack.settings, "neural network hidden layers arrows", cid)
    assert found.units[0].unit_id == fig["id"] and found.units[0].origin == "derived" and found.sufficient
    ans = api.post("/chat", json={"course_id": cid, "message": "neural network hidden layers arrows"}).json()
    assert not ans["refused"]
    cit = ans["citations"][0]
    assert (cit["unit_id"], cit["origin"], cit["modality"], cit["page"]) == (fig["id"], "derived", "figure", 2)
    assert cit["bbox"] == [float(x) for x in fig["bbox"]]
    # the cited figure is also returned as a course diagram: stored unit metadata, labelled as an AI description
    [d] = ans["diagrams"]
    assert (d["unit_id"], d["origin"], d["image_kind"], d["page"]) == (fig["id"], "derived", "figure", 2)
    assert api.get(f"/units/{d['unit_id']}/image").status_code == 200
    # the page text never mentions the diagram: a source-only index could not have found it
    assert not any("hidden layers" in u["text"] for u in units(conn, sid, origin="source"))


def test_only_ready_non_retired_units_are_retrievable(diagram_vlm, conn, ingest):
    api = diagram_vlm
    cid, sid = ingest(make_pdf([(TEXT, False), ("Appendix notes about nothing in particular.", True)]), name="book.pdf")
    [fig] = units(conn, sid, origin="derived")
    conn.commit()

    def hits() -> set[int]:
        with api.stack.pool.connection() as c:
            found = retrieval.search(c, api.stack.models, api.stack.settings, "neural network hidden layers arrows", cid,
                                     mode="rerank")
        return {u.unit_id for u in found.units}

    assert fig["id"] in hits()
    with api.stack.pool.connection() as c:
        c.execute("UPDATE content_units SET retired_at = now() WHERE id = %s", (fig["id"],))
    assert fig["id"] not in hits()                                   # retired unit
    with api.stack.pool.connection() as c:
        c.execute("UPDATE content_units SET retired_at = NULL WHERE id = %s", (fig["id"],))
        c.execute("UPDATE sources SET state = 'processing' WHERE id = %s", (sid,))
    assert hits() == set()                                           # source not ready: nothing of it is served
    with api.stack.pool.connection() as c:
        c.execute("UPDATE sources SET state = 'ready' WHERE id = %s", (sid,))
    assert fig["id"] in hits()


def test_extract_figures_off_ingests_text_only(make_settings, stack, conn, dsn, tmp_path, pool):
    from app.ingest.jobs import make_ingest_source
    from app.llm import Models
    from app.worker import Worker
    from fakes import FakeChat, FakeEmbedder, FakeReranker, fake_media
    settings = make_settings(database_url=dsn, data_dir=str(tmp_path / "d2"), extract_figures=False,
                             parser={"kind": "parser", "name": "pymupdf", "family": "pymupdf", "version": "1"})
    chat = FakeChat()
    models = Models(settings, pool, chat=chat, embedder=FakeEmbedder(), reranker=FakeReranker(), media=fake_media())
    worker = Worker(pool, settings, handlers={"ingest_source": make_ingest_source(settings, models)})
    import io

    from app import sources
    cid = conn.execute("INSERT INTO courses (name) VALUES ('c') RETURNING id").fetchone()["id"]
    conn.commit()
    up = sources.save_upload(pool, settings, cid, "b.pdf", io.BytesIO(make_pdf([(TEXT, True)])))
    drain(worker)
    assert units(conn, up.source["id"], origin="derived") == [] and chat.images == []


def test_retry_after_vlm_failure_creates_no_duplicates(diagram_vlm, conn):
    api = diagram_vlm
    pages = [(f"Page {i} is about topic {i} and explains it in enough detail to be a unit.", True) for i in range(1, 7)]
    sid, jid = upload_ok(api, make_pdf(pages), "book.pdf")
    calls = []
    real = api.stack.chat.vlm_hook

    def flaky(img, ctx, default):
        calls.append(ctx)
        if len(calls) == 4:
            raise RuntimeError("vlm crashed")
        return real(img, ctx, default)
    api.stack.chat.vlm_hook = flaky
    drain(api.stack.worker)
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"
    j = conn.execute("SELECT attempts FROM jobs WHERE id = %s", (jid,)).fetchone()
    assert j["attempts"] == 2
    rows = units(conn, sid)
    keys = [u["ingest_key"] for u in rows]
    assert len(keys) == len(set(keys)) == 12 and sum(u["origin"] == "derived" for u in rows) == 6
    arts = conn.execute("SELECT ingest_key, path FROM source_artifacts WHERE source_id = %s", (sid,)).fetchall()
    assert sorted(a["ingest_key"] for a in arts) == sorted(k for k in keys if ":f" in k)
    on_disk = sorted(p.name for p in (data_dir(api) / str(api.cid) / str(sid) / "derived" / "figure").iterdir())
    assert len(on_disk) == 6 and not any(n.endswith(".part") for n in on_disk)
    # six distinct crops -> six VLM runs that completed, the failed attempt added none twice
    assert conn.execute("SELECT count(*) AS n FROM model_runs WHERE role = 'vlm' AND status = 'ok'").fetchone()["n"] == 6


def test_rerun_of_a_ready_source_is_idempotent(diagram_vlm, conn):
    api = diagram_vlm
    sid, jid = upload_ok(api, make_pdf([(TEXT, True)]), "book.pdf")
    drain(api.stack.worker)
    before = [(u["id"], u["ingest_key"]) for u in units(conn, sid)]
    art_before = conn.execute("SELECT id, path, sha256 FROM source_artifacts WHERE source_id = %s", (sid,)).fetchall()
    n_vlm = conn.execute("SELECT count(*) AS n FROM model_runs WHERE role = 'vlm'").fetchone()["n"]
    conn.execute("UPDATE jobs SET status = 'queued', attempts = 0, finished_at = NULL, checkpoint = NULL WHERE id = %s", (jid,))
    conn.commit()
    drain(api.stack.worker)
    assert [(u["id"], u["ingest_key"]) for u in units(conn, sid)] == before
    art_after = conn.execute("SELECT id, path, sha256 FROM source_artifacts WHERE source_id = %s", (sid,)).fetchall()
    assert [dict(a) for a in art_after] == [dict(a) for a in art_before]
    assert conn.execute("SELECT count(*) AS n FROM model_runs WHERE role = 'vlm'").fetchone()["n"] == n_vlm   # reused by image hash


def test_terminal_failure_leaves_nothing_retrievable_or_on_disk_and_retry_starts_clean(diagram_vlm, conn):
    api = diagram_vlm
    pages = [(f"Page {i} is about topic {i} and explains it in enough detail to be a unit.", True) for i in range(1, 7)]
    sid, jid = upload_ok(api, make_pdf(pages), "book.pdf")
    api.stack.chat.vlm_hook = lambda *a: (_ for _ in ()).throw(RuntimeError("vlm is down"))
    with api.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 2 WHERE id = %s", (jid,))
    drain(api.stack.worker)
    src = conn.execute("SELECT state, error, pdf_path FROM sources WHERE id = %s", (sid,)).fetchone()
    assert src["state"] == "failed" and "vlm is down" in src["error"]
    assert jobs.get_job(conn, jid)["status"] == "dead"
    conn.commit()
    assert all(u["retired_at"] is not None for u in units(conn, sid))                 # nothing servable
    assert conn.execute("SELECT count(*) AS n FROM source_artifacts WHERE source_id = %s", (sid,)).fetchone()["n"] == 0
    assert not (data_dir(api) / str(api.cid) / str(sid) / "derived").exists()
    assert conn.execute("SELECT checkpoint FROM jobs WHERE id = %s", (jid,)).fetchone()["checkpoint"] is None
    # recovery: healthy VLM, manual retry -> the same rows come back, each exactly once
    api.stack.chat.vlm_hook = lambda img, ctx, default: default
    assert api.post(f"/jobs/{jid}/retry").status_code == 200
    drain(api.stack.worker)
    rows = units(conn, sid)
    assert len(rows) == 12 and all(u["retired_at"] is None for u in rows)
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"


def test_lease_lost_while_describing_writes_no_unit_or_artifact_row(diagram_vlm, conn):
    api = diagram_vlm
    sid, jid = upload_ok(api, make_pdf([(TEXT, True)]), "book.pdf")

    def expire(img, ctx, default):
        with api.stack.pool.connection() as c:
            c.execute("UPDATE jobs SET lease_expires_at = clock_timestamp() - interval '1 second' WHERE id = %s", (jid,))
        return default
    api.stack.chat.vlm_hook = expire
    assert api.stack.worker.run_once() is True
    assert units(conn, sid) == []
    assert conn.execute("SELECT count(*) AS n FROM source_artifacts WHERE source_id = %s", (sid,)).fetchone()["n"] == 0
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "processing"
    conn.commit()
    api.stack.chat.vlm_hook = None
    assert jobs.reap(api.stack.pool) == [jid]
    drain(api.stack.worker)
    assert len(units(conn, sid)) == 2 and conn.execute(
        "SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"


# --- slide decks ------------------------------------------------------------------------------------------------

def deck():
    return make_pptx([
        ["[dense] " + "Overview of the course and how gradient descent is taught here. " * 30],
        ["Network architecture", DIAGRAM],
        ["Summary", "Backpropagation computes gradients layer by layer."],
    ])


def test_pptx_is_converted_and_ingested_one_page_per_slide(api, conn):
    api.stack.chat.vlm_hook = lambda img, ctx, default: f"AI view of {ctx}"
    sid, _ = upload_ok(api, deck(), "lecture.pptx")
    assert conn.execute("SELECT kind, path FROM sources WHERE id = %s", (sid,)).fetchone() == {
        "kind": "pptx", "path": f"{api.cid}/{sid}/original.pptx"}
    drain(api.stack.worker)
    src = conn.execute("SELECT * FROM sources WHERE id = %s", (sid,)).fetchone()
    assert src["state"] == "ready" and src["pdf_path"] == f"{api.cid}/{sid}/converted.pdf"
    with pymupdf.open(data_dir(api) / src["pdf_path"]) as doc:
        assert doc.page_count == 3
    art = conn.execute("SELECT * FROM source_artifacts WHERE source_id = %s AND kind = 'converted_pdf'", (sid,)).fetchone()
    assert art["path"] == src["pdf_path"] and art["unit_id"] is None
    rows = {u["ingest_key"]: u for u in units(conn, sid)}
    assert {u["page"] for u in rows.values()} == {1, 2, 3}                       # a slide is a page
    assert all(0 <= u["bbox"][0] < u["bbox"][2] <= 720 and 0 <= u["bbox"][1] < u["bbox"][3] <= 405 for u in rows.values())
    assert "p1:slide" not in rows                                               # text-dense slide: no full render
    assert rows["p2:f0"]["origin"] == "derived" and rows["p2:f0"]["text"] == "AI view of a figure on slide 2"
    full = rows["p2:slide"]
    assert full["origin"] == "derived" and full["bbox"] == [0, 0, 720, 405] and "whole of slide 2" in full["text"]
    assert "p3:slide" in rows and "p3:b0" in rows and rows["p3:b0"]["origin"] == "source"
    kinds = {a["ingest_key"]: a["kind"] for a in conn.execute(
        "SELECT ingest_key, kind FROM source_artifacts WHERE source_id = %s", (sid,))}
    assert kinds["p2:slide"] == "slide" and kinds["p2:f0"] == "figure"
    w, h = png_size((data_dir(api) / conn.execute(
        "SELECT path FROM source_artifacts WHERE ingest_key = 'p2:slide'").fetchone()["path"]).read_bytes())
    assert (w, h) == (1500, 844)                                                # 720x405 pt at 150 dpi


def test_slide_table_is_a_table_unit_and_its_rules_are_not_a_figure(api, conn):
    sid, _ = upload_ok(api, make_pptx([["Model comparison", "[table] Model|Accuracy;Linear|0.81;Tree|0.77"]]), "t.pptx")
    drain(api.stack.worker)
    rows = {u["ingest_key"]: u for u in units(conn, sid)}
    assert sorted(rows) == ["p1:b0", "p1:b1", "p1:slide"]                     # text, table, full-slide description; no p1:f0
    table = rows["p1:b1"]
    assert (table["modality"], table["origin"], table["page"]) == ("table", "source", 1)
    assert "Linear" in table["text"] and "0.81" in table["text"] and table["extraction_run_id"]
    assert [round(x) for x in table["bbox"]] == [60, 120, 340, 240]


def test_slide_citation_names_the_slide_and_the_file_opens_that_page(api, conn, ingest):
    cid, _sid = ingest(deck(), name="lecture.pptx")
    ans = api.post("/chat", json={"course_id": cid, "message": "Backpropagation computes gradients layer by layer"}).json()
    assert not ans["refused"]
    cit = ans["citations"][0]
    assert (cit["source_kind"], cit["page"], cit["filename"], cit["origin"]) == ("pptx", 3, "lecture.pptx", "source")
    r = api.get(f"/sources/{cit['source_id']}/file")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    with pymupdf.open(stream=r.content) as doc:
        assert doc.page_count == 3
        assert "Backpropagation computes gradients" in doc[cit["page"] - 1].get_text()
        assert "Backpropagation" not in doc[0].get_text() + doc[1].get_text()    # no other slide has it


def test_conversion_failure_leaves_no_partial_data(api, conn):
    sid, jid = upload_ok(api, deck(), "lecture.pptx")
    api.stack.media.converter.fail = "soffice crashed"
    with api.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 2 WHERE id = %s", (jid,))
    drain(api.stack.worker)
    src = conn.execute("SELECT state, error, pdf_path FROM sources WHERE id = %s", (sid,)).fetchone()
    assert src["state"] == "failed" and "soffice crashed" in src["error"] and src["pdf_path"] is None
    assert api.stack.media.converter.calls == 2
    assert units(conn, sid) == []
    assert conn.execute("SELECT count(*) AS n FROM source_artifacts WHERE source_id = %s", (sid,)).fetchone()["n"] == 0
    left = sorted(p.name for p in (data_dir(api) / str(api.cid) / str(sid)).iterdir())
    assert left == ["original.pptx"]                                         # no converted.pdf, no .part
    assert conn.execute("SELECT state FROM courses WHERE id = %s", (api.cid,)).fetchone()["state"] == "failed"
    # the converter recovers, the dead job is retried: the deck ingests normally
    api.stack.media.converter.fail = None
    assert api.post(f"/jobs/{jid}/retry").status_code == 200
    drain(api.stack.worker)
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"


def test_converter_output_that_is_not_a_pdf_is_a_failure(api, conn):
    sid, jid = upload_ok(api, deck(), "lecture.pptx")
    api.stack.media.converter.garbage = True
    with api.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 1 WHERE id = %s", (jid,))
    drain(api.stack.worker)
    src = conn.execute("SELECT state, error, pdf_path FROM sources WHERE id = %s", (sid,)).fetchone()
    assert src["state"] == "failed" and "no readable PDF" in src["error"] and src["pdf_path"] is None
    assert not (data_dir(api) / str(api.cid) / str(sid) / "converted.pdf").exists()
    assert units(conn, sid) == []


def test_conversion_is_not_repeated_by_a_retry(api, conn):
    sid, jid = upload_ok(api, deck(), "lecture.pptx")
    calls = []

    def flaky(img, ctx, default):
        calls.append(ctx)
        if len(calls) == 2:
            raise RuntimeError("once")
        return default
    api.stack.chat.vlm_hook = flaky
    drain(api.stack.worker)
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"
    assert conn.execute("SELECT attempts FROM jobs WHERE id = %s", (jid,)).fetchone()["attempts"] == 2
    assert api.stack.media.converter.calls == 1                              # the readable converted.pdf was reused


# --- upload validation ------------------------------------------------------------------------------------------

def zip_with(entries: dict[str, bytes]) -> bytes:
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in entries.items():
            z.writestr(n, d)
    return buf.getvalue()


def no_residue(api, cid=None):
    root = data_dir(api)
    tmp = root / ".tmp"
    assert not tmp.exists() or list(tmp.iterdir()) == []
    assert api.get(f"/courses/{cid or api.cid}").json()["sources"] == []


def test_pptx_upload_validation(api, monkeypatch):
    from app import sources
    good = {"[Content_Types].xml": b"<Types/>", "ppt/presentation.xml": b"<p/>", "ppt/slides/slide1.xml": b"<s/>"}
    assert api.up(b"just text", "a.pptx").status_code == 415                               # magic bytes
    assert api.up(b"PK\x03\x04 not really a zip", "a.pptx").status_code == 422
    assert api.up(zip_with({"hello.txt": b"x"}), "a.pptx").status_code == 422              # not OOXML
    assert api.up(zip_with({**good, "../evil.xml": b"x"}), "a.pptx").status_code == 422   # path traversal
    assert api.up(zip_with({**good, "/abs.xml": b"x"}), "a.pptx").status_code == 422
    assert api.up(zip_with({**good, "ppt/vbaProject.bin": b"x"}), "a.pptx").status_code == 422   # macros
    assert api.up(zip_with({k: v for k, v in good.items() if "slides" not in k}), "a.pptx").status_code == 422
    monkeypatch.setattr(sources, "MAX_ZIP_ENTRIES", 2)
    assert api.up(zip_with(good), "a.pptx").status_code == 422
    monkeypatch.setattr(sources, "MAX_ZIP_ENTRIES", 5000)
    monkeypatch.setattr(sources, "MAX_RATIO", 2)                                            # a zip bomb, scaled down
    assert api.up(zip_with({**good, "ppt/slides/slide2.xml": b"a" * 100_000}), "a.pptx").status_code == 422
    no_residue(api)
    monkeypatch.setattr(sources, "MAX_RATIO", 200)
    r = api.up(zip_with(good), "../../etc/deck.PPTX")
    assert r.status_code == 201
    src = r.json()["source"]
    assert src["kind"] == "pptx" and src["filename"] == "deck.PPTX"                         # display name only
    sid = src["id"]
    assert (data_dir(api) / f"{api.cid}/{sid}/original.pptx").is_file()                   # generated path
    dup = api.up(zip_with(good), "other-name.pptx")
    assert dup.status_code == 200 and dup.json()["duplicate"] is True and dup.json()["source"]["id"] == sid


def test_pptx_served_only_after_conversion(api, conn):
    sid, _ = upload_ok(api, deck(), "lecture.pptx")
    assert api.get(f"/sources/{sid}/file").status_code == 404                                # never the raw pptx
    drain(api.stack.worker)
    r = api.get(f"/sources/{sid}/file", headers={"Range": "bytes=0-4"})
    assert r.status_code == 206 and r.content == b"%PDF-"


def test_extension_types_are_listed():
    from app import sources
    assert set(sources.ALLOWED) == {".pdf", ".pptx", ".mp4", ".webm", ".mkv"}
    assert sources.ALLOWED[".mp4"][2] == 2048 * sources.MB and sources.ALLOWED[".pptx"][2] == 200 * sources.MB


@pytest.mark.parametrize("failure", ["loop", "transport", "malformed"])
def test_image_description_recovery_is_bounded_and_specific(failure):
    from unittest.mock import Mock

    from app.ingest.figures import describe
    from app.llm import DegenerateOutput, InvalidOutput, LLMError

    models = Mock()
    error = {"loop": DegenerateOutput("token repeat limit reached"), "transport": LLMError("timeout"),
             "malformed": InvalidOutput("invalid JSON")}[failure]
    models.complete.side_effect = error
    with pytest.raises(type(error)):
        describe(models, 3, b"image", "a lecture frame")
    assert models.complete.call_count == (3 if failure == "loop" else 1)
    assert [c.kwargs["seed"] for c in models.complete.call_args_list] == ([0, 1, 2] if failure == "loop" else [0])


def test_image_description_recovers_after_loop_and_retains_image_and_provenance():
    from unittest.mock import Mock

    from app.ingest.figures import describe
    from app.llm import DegenerateOutput

    recovered = object()
    models = Mock()
    models.complete.side_effect = [DegenerateOutput("token repeat limit reached"), recovered]
    assert describe(models, 8, b"same image", "frame at 30s") is recovered
    assert models.complete.call_count == 2
    for call in models.complete.call_args_list:
        assert call.args[:3] == ("vlm", "describe_figure", {"context": "frame at 30s"})
        assert call.kwargs["images"] == [b"same image"] and call.kwargs["job_id"] == 8
    assert models.complete.call_args.kwargs["temperature"] == 0.2
