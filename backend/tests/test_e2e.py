"""Slice 1 + 2 demo as an automated test: upload a PDF, run the whole pipeline (ingest -> taxonomy build -> activation),
ask a covered question (citation names the right page and bbox), ask an off-material question (refused), open the cited
unit and file, and read the taxonomy and the course graph."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "gold"))
import build as gold


def upload(client, course_id, path, name="intro_ml.pdf"):
    with open(path, "rb") as f:
        return client.post(f"/courses/{course_id}/sources", files={"file": (name, f, "application/pdf")})


def drain(worker):
    while worker.run_once():
        pass


def gold_terms():
    terms = [{"name": t[0], "definition": t[1].split(". ")[0].rstrip(".") + ".", "forms": [t[0]]} for t in gold.TOPICS]
    truth = [(t[6], t[0]) for t in gold.TOPICS if t[6]]
    return terms, truth


def test_upload_to_answer(stack):
    stack.chat.terms, stack.chat.prereq_truth = gold_terms()
    with TestClient(create_app(stack.settings, stack.factory)) as client:
        cid = client.post("/courses", json={"name": "ML"}).json()["id"]
        assert client.post("/chat", json={"course_id": cid, "message": "What is entropy?"}).status_code == 409

        r = upload(client, cid, stack.pdf)
        assert r.status_code == 201
        body = r.json()
        assert body["duplicate"] is False and body["source"]["state"] == "queued" and body["job"]["status"] == "queued"
        assert client.get(f"/courses/{cid}").json()["state"] == "ingesting"

        drain(stack.pipeline)
        course = client.get(f"/courses/{cid}").json()
        src = course["sources"][0]
        assert src["state"] == "ready" and src["job"]["status"] == "succeeded" and src["job"]["progress"] == 1
        assert course["state"] == "ready" and course["active_taxonomy_version"] == 1 and course["jobs"] == []
        assert any("concept count 20 is outside the advisory range 30-80" in w for w in course["taxonomy_warnings"])

        tax = client.get(f"/courses/{cid}/taxonomy").json()
        assert tax["stats"]["concepts"] == 20 and tax["stats"]["units"] == 41 and tax["stats"]["untagged"] == 21
        # 21 text units (the contents page has no concept) + one derived figure unit per plotted page; the fake VLM names no concept
        assert tax["stats"]["accepted_edges"] == len([t for t in gold.TOPICS if t[6]])
        names = {c["name"] for c in tax["concepts"] if c["kind"] == "concept"}
        assert names == {t[0] for t in gold.TOPICS}
        graph = client.get(f"/courses/{cid}/graph").json()
        by_id = {n["id"]: n["name"] for n in graph["nodes"]}
        assert {(by_id[e["src"]], by_id[e["dst"]]) for e in graph["edges"]} == {(t[6], t[0]) for t in gold.TOPICS if t[6]}
        assert all(e["evidence_unit_ids"] and e["confidence"] >= 0.7 for e in graph["edges"])

        # covered question: the cited chip names the gradient descent page and a bbox inside that page
        ans = client.post("/chat", json={"course_id": cid, "message": "What is gradient descent?"}).json()
        assert not ans["refused"] and ans["claims"] and ans["verification_level"] >= 2
        cit = ans["citations"][0]
        assert cit["page"] == gold.page_of(2) and cit["source_kind"] == "pdf" and cit["filename"] == "intro_ml.pdf"
        x0, y0, x1, y1 = cit["bbox"]
        assert 0 <= x0 < x1 <= 595 and 0 <= y0 < y1 <= 842
        gx0, gy0, gx1, gy1 = gold.DEF_RECT                      # the gold definition rect lies inside the cited region
        assert x0 <= gx0 + 5 and y0 <= gy0 + 5 and x1 >= gx1 - 120 and y1 >= gy1 - 100
        assert ans["claims"][0]["citation_ids"] == [cit["unit_id"]]

        # off-material question: refused, nearest material offered
        off = client.post("/chat", json={"course_id": cid, "message": "Who won the 1966 FIFA World Cup?"}).json()
        assert off["refused"] and off["refusal_reason"] == "insufficient_evidence" and off["claims"] == []

        # the chip opens the unit, the viewer fetches the PDF (with a range request)
        unit = client.get(f"/units/{cit['unit_id']}", params={"course_id": cid}).json()
        assert unit["page"] == cit["page"] and unit["bbox"] == cit["bbox"]
        assert client.get(f"/units/{cit['unit_id']}", params={"course_id": cid + 1}).status_code == 404
        f = client.get(f"/sources/{cit['source_id']}/file", headers={"Range": "bytes=0-9"})
        assert f.status_code == 206 and f.content.startswith(b"%PDF-") and len(f.content) == 10
        assert f.headers["x-content-type-options"] == "nosniff"
