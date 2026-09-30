"""Slice 4: file serving. PDFs, converted decks and videos are served with the right type and real Range support,
confined to DATA_DIR."""

from pathlib import Path

from fakes import EBML_HEAD, MP4_HEAD, make_video

LECTURE = {"duration": 60, "cuts": [], "words": [[1, 2, "hello"]]}


def sid_of(api, data, name):
    r = api.up(data, name)
    assert r.status_code == 201, r.text
    return r.json()["source"]["id"]


def test_video_range_requests(api):
    data = make_video(LECTURE)
    sid = sid_of(api, data, "a.mp4")
    full = api.get(f"/sources/{sid}/file")
    assert full.status_code == 200 and full.content == data
    assert full.headers["content-type"] == "video/mp4" and full.headers["accept-ranges"] == "bytes"
    assert full.headers["x-content-type-options"] == "nosniff"
    part = api.get(f"/sources/{sid}/file", headers={"Range": "bytes=4-15"})
    assert part.status_code == 206 and part.content == data[4:16]
    assert part.headers["content-range"] == f"bytes 4-15/{len(data)}"
    tail = api.get(f"/sources/{sid}/file", headers={"Range": "bytes=20-"})
    assert tail.status_code == 206 and tail.content == data[20:]
    last = api.get(f"/sources/{sid}/file", headers={"Range": "bytes=-8"})
    assert last.status_code == 206 and last.content == data[-8:]
    assert api.get(f"/sources/{sid}/file", headers={"Range": f"bytes={len(data) + 10}-"}).status_code == 416


def test_video_types_follow_the_container(api):
    webm = sid_of(api, make_video(LECTURE, head=EBML_HEAD), "a.webm")
    mkv = sid_of(api, make_video(LECTURE, head=EBML_HEAD + b"\x01"), "a.mkv")
    assert api.get(f"/sources/{webm}/file").headers["content-type"] == "video/webm"
    assert api.get(f"/sources/{mkv}/file").headers["content-type"] == "video/x-matroska"


def test_pdf_is_served_with_ranges(api):
    from fakes import make_pdf
    sid = sid_of(api, make_pdf([("hello there", False)]), "a.pdf")
    r = api.get(f"/sources/{sid}/file", headers={"Range": "bytes=0-4"})
    assert r.status_code == 206 and r.content == b"%PDF-" and r.headers["content-type"] == "application/pdf"


def test_paths_outside_data_dir_and_missing_files_are_404(api, conn):
    sid = sid_of(api, make_video(LECTURE), "a.mp4")
    assert api.get("/sources/99999/file").status_code == 404
    with api.stack.pool.connection() as c:
        c.execute("UPDATE sources SET path = '../../../../etc/passwd' WHERE id = %s", (sid,))
    assert api.get(f"/sources/{sid}/file").status_code == 404
    with api.stack.pool.connection() as c:
        c.execute("UPDATE sources SET path = 'nope/missing.mp4' WHERE id = %s", (sid,))
    assert api.get(f"/sources/{sid}/file").status_code == 404
    outside = Path(api.stack.settings.data_dir).parent / "secret.mp4"
    outside.write_bytes(MP4_HEAD)
    with api.stack.pool.connection() as c:
        c.execute("UPDATE sources SET path = '../secret.mp4' WHERE id = %s", (sid,))
    assert api.get(f"/sources/{sid}/file").status_code == 404
