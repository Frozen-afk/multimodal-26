"""Exercise live GPU deployment endpoints with real local models.

Usage: python3 scripts/gpu_smoke.py --pdf notes.pdf --question "What is ...?"
"""

import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def request(base_url, method, path, payload=None, timeout=240):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read()
            return json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:1000]
        raise RuntimeError(f"{method} {path}: HTTP {exc.code}: {detail}") from exc


def upload(base_url, course_id, path):
    boundary = "course-companion-gpu-smoke"
    file_bytes = path.read_bytes()
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"course_id\"\r\n\r\n{course_id}\r\n".encode(),
        (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
         f"filename=\"{path.name}\"\r\nContent-Type: "
         f"{mimetypes.guess_type(path.name)[0] or 'application/octet-stream'}\r\n\r\n").encode(),
        file_bytes,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    req = urllib.request.Request(
        base_url + "/api/sources", data=b"".join(parts), method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"upload {path.name}: HTTP {exc.code}: {exc.read().decode()[:1000]}") from exc


def wait_for_source(base_url, course_id, source_id, deadline):
    while time.monotonic() < deadline:
        rows = request(base_url, "GET", f"/api/courses/{course_id}/sources")
        row = next((item for item in rows if item["id"] == source_id), None)
        if row and row["status"] in {"ready", "failed"}:
            return row
        time.sleep(5)
    raise RuntimeError(f"source {source_id} did not finish before timeout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--pdf", type=Path, help="A real course PDF for ingestion and citation check")
    parser.add_argument("--question", help="A question whose answer is explicitly in that PDF")
    parser.add_argument("--video", type=Path, help="Optional lecture video to exercise GPU ASR")
    parser.add_argument("--wait-minutes", type=int, default=30)
    args = parser.parse_args()
    if bool(args.pdf) != bool(args.question):
        parser.error("--pdf and --question must be provided together")
    for path in (args.pdf, args.video):
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    base_url = args.base_url.rstrip("/")

    health = request(base_url, "GET", "/api/health", timeout=30)
    roles = health["models"]["roles"]
    for name, status in roles.items():
        print(f"{name}: {'ready' if status['ready'] else 'NOT READY'} ({status['model']})")
    if not health["models"]["ready"]:
        raise RuntimeError("one or more configured model roles are unavailable")

    script = request(base_url, "POST", "/api/explainer/script", {
        "text": "Force equals mass times acceleration. Doubling mass at the same acceleration doubles force."
    })
    if not script.get("lines"):
        raise RuntimeError("Pip returned no caption lines")
    print(f"Pip: {len(script['lines'])} verified caption lines")

    if not args.pdf and not args.video:
        print("Model and Pip checks passed. Supply --pdf and --question for citation testing.")
        return

    course = request(base_url, "POST", "/api/courses", {"title": "GPU smoke test"})["id"]
    for path in (args.pdf, args.video):
        if not path:
            continue
        source = upload(base_url, course, path)
        finished = wait_for_source(
            base_url, course, source["id"], time.monotonic() + args.wait_minutes * 60
        )
        if finished["status"] != "ready" or finished["unit_count"] == 0:
            raise RuntimeError(f"{path.name} ingestion failed: {finished.get('error')}")
        print(f"{path.name}: ready with {finished['unit_count']} source units")

    if args.pdf:
        result = request(base_url, "POST", "/api/chat", {
            "course_id": course, "message": args.question,
        }, timeout=360)
        if result.get("declined"):
            raise RuntimeError(f"Tutor declined an answerable question: {result.get('reason')}")
        citations = [cite for segment in result.get("segments", []) for cite in segment["citations"]]
        if not citations:
            raise RuntimeError("Tutor answer has no citations")
        for cite in citations:
            url = cite["url"]
            if not url.startswith("/viewer/"):
                raise RuntimeError(f"Unexpected citation URL: {url}")
            urllib.request.urlopen(base_url + url, timeout=30).close()
        print(f"Tutor: {len(result['segments'])} verified segments, {len(citations)} clickable citations")
    print("GPU deployment smoke check passed")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, urllib.error.URLError, KeyError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
