"""Slice 4 demo as an automated test (SPEC §14): one PDF with a diagram, one slide deck and one lecture video go through the
whole pipeline with the deterministic fakes. A diagram-only question retrieves a derived figure labelled as an AI description,
a slide citation opens the right slide, a video citation seeks within 15 s, and linked citations switch modality."""

import pymupdf
from fakes import DIAGRAM, make_pdf, make_pptx, make_video

BOOK = [("Chapter one introduces supervised learning and the training set.", False),
        ("Appendix notes about nothing in particular.", True)]
SLIDE1 = "Gradient descent updates the weights using the learning rate."
SLIDE3 = "Backpropagation applies the chain rule to compute gradients layer by layer."
DIAGRAM_DESC = "Neural network diagram with input hidden and output layers joined by arrows"
DECK = make_pptx([[SLIDE1], ["Network architecture", DIAGRAM], [SLIDE3]])
LECTURE = {"duration": 300, "cuts": [100, 210],
           "words": [[2 + i * 0.5, 2.5 + i * 0.5, w] for i, w in enumerate(SLIDE1.split())]
           + [[215 + i * 0.5, 215.5 + i * 0.5, w] for i, w in enumerate(
               ["Dropout", "randomly", "silences", "hidden", "units", "while", "training", "regularises", "big", "networks."])]}
FRAMES = {"0:50": SLIDE1, "2:35": DIAGRAM_DESC, "4:15": "An unrelated photo of a cat sleeping on a red sofa"}


def vlm(img, ctx, default):
    if "lecture video at" in ctx:
        return FRAMES[ctx.rsplit(" ", 1)[1]]
    if "on page 2" in ctx:
        return "Block diagram of a two stage pipeline: encoder box, arrow, decoder box"
    if "figure on slide" in ctx:
        return DIAGRAM_DESC
    return f"Overview picture for {ctx}"


def ask(api, cid, q):
    r = api.post("/chat", json={"course_id": cid, "message": q})
    assert r.status_code == 200, r.text
    return r.json()


def test_figure_slide_video_and_linked_citations(api, conn):
    st = api.stack
    st.chat.vlm_hook = vlm
    st.chat.terms = [{"name": "Gradient descent", "definition": "Gradient descent updates weights.", "forms": ["Gradient descent"]},
                     {"name": "Backpropagation", "definition": "Backpropagation computes gradients.", "forms": ["Backpropagation"]}]
    ids = {}
    for name, data in (("book.pdf", make_pdf(BOOK)), ("deck.pptx", DECK), ("lecture.mp4", make_video(LECTURE))):
        r = api.up(data, name)
        assert r.status_code == 201, r.text
        ids[name] = r.json()["source"]["id"]
    while st.pipeline.run_once():
        pass
    course = api.get(f"/courses/{api.cid}").json()
    assert course["state"] == "ready" and [s["state"] for s in course["sources"]] == ["ready"] * 3
    assert all(j["status"] == "succeeded" for j in conn.execute("SELECT status FROM jobs").fetchall())

    # 1. a diagram-only question retrieves the derived figure unit, labelled as an AI description (origin + modality)
    fig = ask(api, api.cid, "encoder box arrow decoder box")
    assert not fig["refused"], fig
    c = fig["citations"][0]
    assert (c["origin"], c["modality"], c["source_kind"], c["page"]) == ("derived", "figure", "pdf", 2)
    assert "encoder" in c["excerpt"] and api.get(f"/units/{c['unit_id']}/image", params={"course_id": api.cid}).status_code == 200
    with pymupdf.open(stream=api.get(f"/sources/{c['source_id']}/file").content) as doc:
        assert "encoder" not in doc[1].get_text()                     # the page text never says it

    # 2. a slide citation opens the right slide of the converted deck
    slide = ask(api, api.cid, "Backpropagation applies the chain rule to compute gradients")
    assert slide["citations"], slide
    s = slide["citations"][0]
    assert (s["source_kind"], s["page"], s["origin"]) == ("pptx", 3, "source") and s["source_id"] == ids["deck.pptx"]
    with pymupdf.open(stream=api.get(f"/sources/{s['source_id']}/file").content) as doc:
        assert "Backpropagation" in doc[s["page"] - 1].get_text()

    # 3. a video citation seeks to the segment that contains the spoken words (within 15 s)
    vid = ask(api, api.cid, "Dropout randomly silences hidden units while training regularises big networks")
    v = vid["citations"][0]
    assert (v["source_kind"], v["modality"], v["page"]) == ("video", "transcript", None)
    assert v["t_start"] <= 215 <= v["t_end"] and abs(v["t_start"] - 215) <= 15
    assert api.get(f"/sources/{v['source_id']}/file", headers={"Range": "bytes=0-3"}).status_code == 206

    # 4. linked citations switch modality: slide -> keyframe of the video -> back to the slide
    g = ask(api, api.cid, "Gradient descent updates the weights using the learning rate")
    g1 = next(x for x in g["citations"] if x["source_kind"] == "pptx")
    assert g1["page"] == 1 and len(g1["linked"]) == 1
    frame = api.get(f"/units/{g1['linked'][0]}", params={"course_id": api.cid}).json()
    assert (frame["source_kind"], frame["origin"], frame["modality"]) == ("video", "derived", "figure")
    assert frame["t_start"] == 0 and frame["t_end"] == 100 and frame["linked"] == [g1["unit_id"]]
    back = api.get(f"/units/{frame['linked'][0]}", params={"course_id": api.cid}).json()
    assert back["unit_id"] == g1["unit_id"] and back["page"] == 1

    # the unrelated keyframe stays unlinked, and a link never crosses into another course
    assert conn.execute("SELECT count(*) AS n FROM unit_links").fetchone()["n"] == 2
    assert api.get(f"/units/{frame['unit_id']}", params={"course_id": api.cid + 1}).status_code == 404
