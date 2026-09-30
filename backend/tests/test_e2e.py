"""Slice 1 demo as an automated test: upload a PDF, ingest it with the worker, ask a covered question
(citation names the right page and bbox), ask an off-material question (refused), open the cited unit and file."""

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


def test_upload_to_answer(stack):
    with TestClient(create_app(stack.settings, stack.factory)) as client:
        cid = client.post("/courses", json={"name": "ML"}).json()["id"]
        assert client.post("/chat", json={"course_id": cid, "message": "What is entropy?"}).status_code == 409

        r = upload(client, cid, stack.pdf)
        assert r.status_code == 201
        body = r.json()
        assert body["duplicate"] is False and body["source"]["state"] == "queued" and body["job"]["status"] == "queued"
        assert client.get(f"/courses/{cid}").json()["state"] == "ingesting"

        drain(stack.worker)
        course = client.get(f"/courses/{cid}").json()
        src = course["sources"][0]
        assert src["state"] == "ready" and src["job"]["status"] == "succeeded" and src["job"]["progress"] == 1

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
