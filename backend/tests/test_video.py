"""Slice 4: video. Segmentation (scene cuts, long-segment splitting, word assignment), transcript and keyframe units with
exact timestamps and provenance, resume from a checkpoint, and no partial data after corrupt media or lease loss."""

import itertools

import pytest
from app import jobs
from app.ingest.media import Word
from app.ingest.video import GROUP_SEGMENTS, MAX_SEGMENT_SECONDS, MIN_SEGMENT_SECONDS, make_segments
from fakes import EBML_HEAD, MP4_HEAD, make_video


def speak(t: float, text: str, step: float = 0.5) -> list[list]:
    """[start, end, word] triples, one word every `step` seconds starting at `t`."""
    return [[t + i * step, t + (i + 1) * step, w] for i, w in enumerate(text.split())]


def words(triples) -> list[Word]:
    return [Word(float(a), float(b), w) for a, b, w in triples]


def drain(worker, limit=60):
    for _ in range(limit):
        if not worker.run_once():
            return


def units(conn, sid):
    return conn.execute("SELECT * FROM content_units WHERE source_id = %s ORDER BY order_idx", (sid,)).fetchall()


def upload_ok(api, script, name="lecture.mp4"):
    r = api.up(make_video(script), name)
    assert r.status_code == 201, r.text
    return r.json()["source"]["id"], r.json()["job"]["id"]


# --- segmentation (no database) -------------------------------------------------------------------------------------

def test_scene_cuts_become_contiguous_segments_and_every_word_lands_once():
    w = words([*speak(1, "intro words here."), [99.8, 100.4, "straddles"], *speak(101, "second part text.")])
    segs = make_segments([100.0, 210.0], w, 300.0)
    assert [(s.t_start, s.t_end) for s in segs] == [(0, 100), (100, 210), (210, 300)]
    assert segs[0].text == "intro words here." and segs[1].text == "straddles second part text."   # midpoint 100.1
    assert segs[2].text == ""
    assert sum(len(s.text.split()) for s in segs) == len(w)


def test_cuts_that_make_tiny_segments_are_dropped():
    segs = make_segments([0.5, 50.0, 50.4, 99.5], [], 100.0)
    assert [(s.t_start, s.t_end) for s in segs] == [(0, 50), (50, 100)]
    assert all(s.t_end - s.t_start >= MIN_SEGMENT_SECONDS for s in segs)


def test_long_segment_splits_at_the_sentence_end_nearest_to_an_even_split():
    # sentence ends at 50, 90, 130, 170, 230, 300: even split of 300 s in 3 is 100 and 200
    w = []
    t = 0.0
    for end in (50, 90, 130, 170, 230, 300):
        n = int((end - t) / 2)
        w += speak(t, " ".join(["word"] * (n - 1) + ["end."]), step=(end - t) / n)
        t = end
    segs = make_segments([], words(w), 300.0)
    assert segs[0].t_end == 90                                         # |90-100| < |130-100|
    assert all(s.t_end - s.t_start <= MAX_SEGMENT_SECONDS + 1e-9 for s in segs) and len(segs) == 3
    ends = {round(x[1], 3) for x in w}
    assert segs[1].t_end in ends and 180 <= segs[1].t_end <= 210      # no sentence end fits: nearest word end in the window
    assert [s.t_start for s in segs[1:]] == [s.t_end for s in segs[:-1]] and segs[-1].t_end == 300


def test_segments_always_cover_the_video_and_respect_the_maximum():
    for duration in (5, 119.9, 120.0, 120.1, 250, 401.3, 3600):
        w = words(speak(0, "a b c d e f g h", step=duration / 8))
        segs = make_segments([], w, duration)
        assert segs[0].t_start == 0 and abs(segs[-1].t_end - duration) < 1e-6
        assert all(a.t_end == b.t_start for a, b in itertools.pairwise(segs))
        assert all(0 < s.t_end - s.t_start <= MAX_SEGMENT_SECONDS + 1e-6 for s in segs)
        assert sum(len(s.text.split()) for s in segs) == 8


# --- ingest ----------------------------------------------------------------------------------------------------------

LECTURE = {
    "duration": 300,
    "cuts": [100, 210],
    "words": (speak(2, "Welcome to the lecture. Today we study gradient descent and learning rates.")
              + speak(215, "Backpropagation applies the chain rule to compute gradients layer by layer.")),
}


@pytest.fixture
def vapi(api):
    api.stack.chat.vlm_hook = lambda img, ctx, default: f"Slide on screen {ctx}"
    return api


def test_video_ingest_writes_transcript_and_keyframe_units_with_provenance(vapi, conn):
    sid, jid = upload_ok(vapi, LECTURE)
    drain(vapi.stack.worker)
    rows = {u["ingest_key"]: u for u in units(conn, sid)}
    assert sorted(rows) == ["k0", "k1", "k2", "s0", "s2"]                          # the silent middle has no transcript
    s0, s2 = rows["s0"], rows["s2"]
    assert (s0["origin"], s0["modality"], s0["t_start"], s0["t_end"]) == ("source", "transcript", 0, 100)
    assert (s2["t_start"], s2["t_end"]) == (210, 300) and s2["page"] is None and s2["bbox"] is None
    assert s2["text"].startswith("Backpropagation applies the chain rule")
    asr = conn.execute("SELECT * FROM model_runs WHERE role = 'asr'").fetchall()
    assert len(asr) == 1 and s0["extraction_run_id"] == s2["extraction_run_id"] == asr[0]["id"]
    assert asr[0]["params"]["word_timestamps"] is True and asr[0]["output"]["cuts"] == [100, 210]
    assert len(asr[0]["output"]["words"]) == len(LECTURE["words"])
    k1 = rows["k1"]
    assert (k1["origin"], k1["modality"], k1["t_start"], k1["t_end"]) == ("derived", "figure", 100, 210)
    assert k1["parent_unit_id"] is None and rows["k2"]["parent_unit_id"] == s2["id"] and rows["k0"]["parent_unit_id"] == s0["id"]
    assert k1["text"] == "Slide on screen a frame of a lecture video at 2:35" and k1["extraction_run_id"] is None
    assert conn.execute("SELECT role FROM model_runs WHERE id = %s", (k1["model_run_id"],)).fetchone()["role"] == "vlm"
    assert vapi.stack.media.frames.calls == [50.0, 155.0, 255.0]                   # the middle frame of each segment
    assert all(u["embedding"] is not None for u in rows.values())
    assert [u["order_idx"] for u in units(conn, sid)] == [0, 1, 2, 3, 4]
    arts = conn.execute("SELECT kind, ingest_key, unit_id FROM source_artifacts WHERE source_id = %s ORDER BY ingest_key",
                        (sid,)).fetchall()
    assert [(a["kind"], a["ingest_key"]) for a in arts] == [("keyframe", "k0"), ("keyframe", "k1"), ("keyframe", "k2")]
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"
    assert jobs.get_job(conn, jid)["progress"] == 1


def test_long_unsegmented_video_is_split_under_two_minutes(vapi, conn):
    sid, _ = upload_ok(vapi, {"duration": 400, "cuts": [], "words": speak(0, "sentence one here. " * 100, step=1.3)})
    drain(vapi.stack.worker)
    rows = [u for u in units(conn, sid) if u["modality"] == "transcript"]
    assert len(rows) == 4 and all(0 < u["t_end"] - u["t_start"] <= 120 for u in rows)
    assert [u["t_end"] for u in rows[:-1]] == [u["t_start"] for u in rows[1:]]


def test_video_citation_seeks_within_15_seconds(vapi, conn, ingest):
    cid, _sid = ingest(make_video(LECTURE), name="lecture.mp4")
    ans = vapi.post("/chat", json={"course_id": cid, "message": "Backpropagation chain rule gradients layer"}).json()
    assert not ans["refused"]
    cit = ans["citations"][0]
    spoken_at = 215.0                                                   # when "Backpropagation" is said
    assert (cit["source_kind"], cit["origin"], cit["modality"], cit["page"]) == ("video", "source", "transcript", None)
    assert cit["t_start"] <= spoken_at <= cit["t_end"] and abs(cit["t_start"] - spoken_at) <= 15
    f = vapi.get(f"/sources/{cit['source_id']}/file", headers={"Range": f"bytes=0-{len(MP4_HEAD) - 1}"})
    assert f.status_code == 206 and f.content == MP4_HEAD


# --- validation ------------------------------------------------------------------------------------------------------

def test_video_upload_validation(api, conn):
    assert api.up(b"plain text", "a.mp4").status_code == 415
    assert api.up(make_video(LECTURE, head=EBML_HEAD), "a.mp4").status_code == 415     # matroska bytes, mp4 name
    assert api.up(make_video(LECTURE, head=MP4_HEAD), "a.webm").status_code == 415     # mp4 bytes, webm name
    assert api.up(make_video(LECTURE, head=MP4_HEAD), "a.mkv").status_code == 415
    assert api.up(make_video(raw=b"{ not json"), "a.mp4").status_code == 422          # right container, probe fails
    assert api.up(make_video(raw=b"no script at all"), "a.mp4").status_code == 422
    assert api.up(make_video({"duration": 10, "words": [], "cuts": [], "video": False}), "a.mp4").status_code == 422
    assert api.up(make_video({"duration": 99999, "words": [], "cuts": []}), "a.mp4").status_code == 422
    assert api.up(make_video({"duration": 0, "words": [], "cuts": []}), "a.mp4").status_code == 422
    assert api.get(f"/courses/{api.cid}").json()["sources"] == []
    from pathlib import Path
    root = Path(api.stack.settings.data_dir)
    assert not [p for p in root.rglob("*") if p.is_file()]                              # nothing stored for any rejection
    assert api.up(make_video(LECTURE), "lec.mp4").status_code == 201
    assert api.up(make_video(LECTURE, head=EBML_HEAD), "lec.WEBM").status_code == 201
    assert api.up(make_video(LECTURE, head=EBML_HEAD + b"\x01"), "lec.mkv").status_code == 201
    assert [s["kind"] for s in api.get(f"/courses/{api.cid}").json()["sources"]] == ["video"] * 3


def test_video_upload_needs_a_configured_media_provider(stack, pool, conn):
    import io

    from app import sources
    cid = conn.execute("INSERT INTO courses (name) VALUES ('c') RETURNING id").fetchone()["id"]
    conn.commit()
    with pytest.raises(sources.UploadError) as e:
        sources.save_upload(pool, stack.settings, cid, "a.mp4", io.BytesIO(make_video(LECTURE)))
    assert e.value.status == 503


def test_size_cap_is_per_type(api, monkeypatch):
    from app import sources
    kind, magic, _ = sources.ALLOWED[".mp4"]
    monkeypatch.setitem(sources.ALLOWED, ".mp4", (kind, magic, 100))
    assert api.up(make_video(LECTURE), "a.mp4").status_code == 413
    assert api.up(make_video(LECTURE), "a.webm").status_code == 415      # other types keep their own rules


# --- retries, checkpoints, failures --------------------------------------------------------------------------------

def ten_segments():
    return {"duration": 100, "cuts": list(range(10, 100, 10)),
            "words": [w for i in range(10) for w in speak(i * 10 + 1, f"segment number {i} talks about topic {i} here.")]}


def test_retry_resumes_from_the_checkpoint_without_duplicates(vapi, conn):
    sid, jid = upload_ok(vapi, ten_segments())
    n = []
    real = vapi.stack.chat.vlm_hook

    def flaky(img, ctx, default):
        n.append(ctx)
        if len(n) == GROUP_SEGMENTS + 2:                                  # second group, first attempt
            raise RuntimeError("vlm hiccup")
        return real(img, ctx, default)
    vapi.stack.chat.vlm_hook = flaky
    drain(vapi.stack.worker)
    j = conn.execute("SELECT attempts, status FROM jobs WHERE id = %s", (jid,)).fetchone()
    assert (j["attempts"], j["status"]) == (2, "succeeded")
    rows = units(conn, sid)
    assert len(rows) == 20 and len({u["ingest_key"] for u in rows}) == 20
    media = vapi.stack.media
    assert media.transcriber.calls == 1 and media.scenes.calls == 1        # the stored asr run was reused
    assert media.frames.calls[-2:] == [85.0, 95.0] and len(media.frames.calls) == 8 + 2 + 2    # resumed at segment 8
    assert conn.execute("SELECT count(*) AS n FROM model_runs WHERE role = 'asr'").fetchone()["n"] == 1
    assert conn.execute("SELECT count(*) AS n FROM source_artifacts WHERE source_id = %s", (sid,)).fetchone()["n"] == 10


def test_terminal_failure_retires_everything_and_a_manual_retry_reuses_the_rows(vapi, conn):
    sid, jid = upload_ok(vapi, ten_segments())
    n = []
    real = vapi.stack.chat.vlm_hook

    def down_after_first_group(img, ctx, default):
        n.append(1)
        if len(n) > GROUP_SEGMENTS:
            raise RuntimeError("vlm down")
        return real(img, ctx, default)
    vapi.stack.chat.vlm_hook = down_after_first_group
    with vapi.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 2 WHERE id = %s", (jid,))
    drain(vapi.stack.worker)
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "failed"
    first = {u["ingest_key"]: u["id"] for u in units(conn, sid)}
    assert len(first) == 16 and all(u["retired_at"] is not None for u in units(conn, sid))
    assert conn.execute("SELECT count(*) AS n FROM source_artifacts WHERE source_id = %s", (sid,)).fetchone()["n"] == 0
    from pathlib import Path
    assert not (Path(vapi.stack.settings.data_dir) / str(vapi.cid) / str(sid) / "derived").exists()
    assert conn.execute("SELECT checkpoint FROM jobs WHERE id = %s", (jid,)).fetchone()["checkpoint"] is None
    conn.commit()
    vapi.stack.chat.vlm_hook = real
    assert vapi.post(f"/jobs/{jid}/retry").status_code == 200
    drain(vapi.stack.worker)
    rows = units(conn, sid)
    assert len(rows) == 20 and all(u["retired_at"] is None for u in rows)
    assert all({u["ingest_key"]: u["id"] for u in rows}[k] == i for k, i in first.items())   # same rows, upserted


def test_corrupt_audio_fails_cleanly_and_leaves_no_trace(vapi, conn):
    from app.ingest.media import MediaError
    sid, jid = upload_ok(vapi, LECTURE)

    def bad():
        raise MediaError("audio stream is corrupt")
    vapi.stack.media.transcriber.hook = bad
    with vapi.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 2 WHERE id = %s", (jid,))
    drain(vapi.stack.worker)
    src = conn.execute("SELECT state, error FROM sources WHERE id = %s", (sid,)).fetchone()
    assert src["state"] == "failed" and "audio stream is corrupt" in src["error"]
    assert units(conn, sid) == []
    assert conn.execute("SELECT count(*) AS n FROM model_runs WHERE role IN ('asr', 'vlm')").fetchone()["n"] == 0
    assert conn.execute("SELECT count(*) AS n FROM source_artifacts WHERE source_id = %s", (sid,)).fetchone()["n"] == 0
    assert vapi.stack.media.frames.calls == []


def test_file_corrupted_after_upload_is_caught_by_the_ingest_probe(vapi, conn):
    from pathlib import Path
    sid, jid = upload_ok(vapi, LECTURE)
    (Path(vapi.stack.settings.data_dir) / f"{vapi.cid}/{sid}/original.mp4").write_bytes(make_video(raw=b"\xff\xfe garbage"))
    with vapi.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 1 WHERE id = %s", (jid,))
    drain(vapi.stack.worker)
    src = conn.execute("SELECT state, error FROM sources WHERE id = %s", (sid,)).fetchone()
    assert src["state"] == "failed" and "corrupt media" in src["error"]
    assert units(conn, sid) == [] and vapi.stack.media.transcriber.calls == 0


def test_lease_lost_during_transcription_writes_nothing(vapi, conn):
    sid, jid = upload_ok(vapi, LECTURE)

    def expire():
        with vapi.stack.pool.connection() as c:
            c.execute("UPDATE jobs SET lease_expires_at = clock_timestamp() - interval '1 second' WHERE id = %s", (jid,))
    vapi.stack.media.transcriber.hook = expire
    assert vapi.stack.worker.run_once() is True
    assert units(conn, sid) == []
    assert conn.execute("SELECT count(*) AS n FROM model_runs WHERE role IN ('asr', 'vlm')").fetchone()["n"] == 0
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "processing"
    from pathlib import Path
    assert not (Path(vapi.stack.settings.data_dir) / str(vapi.cid) / str(sid) / "derived").exists()   # no file either
    conn.commit()
    vapi.stack.media.transcriber.hook = None
    assert jobs.reap(vapi.stack.pool) == [jid]
    drain(vapi.stack.worker)
    assert len(units(conn, sid)) == 5 and conn.execute(
        "SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"


def test_lease_lost_in_the_second_group_keeps_the_first_and_resumes(vapi, conn):
    sid, jid = upload_ok(vapi, ten_segments())
    n = []
    real = vapi.stack.chat.vlm_hook

    def expire(img, ctx, default):
        n.append(1)
        if len(n) == GROUP_SEGMENTS + 1:
            with vapi.stack.pool.connection() as c:
                c.execute("UPDATE jobs SET lease_expires_at = clock_timestamp() - interval '1 second' WHERE id = %s", (jid,))
        return real(img, ctx, default)
    vapi.stack.chat.vlm_hook = expire
    assert vapi.stack.worker.run_once() is True
    assert len(units(conn, sid)) == 16                                   # group 1 only; group 2 is all or nothing
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "processing"
    conn.commit()
    assert jobs.reap(vapi.stack.pool) == [jid]
    drain(vapi.stack.worker)
    rows = units(conn, sid)
    assert len(rows) == 20 and len({u["ingest_key"] for u in rows}) == 20
    assert [a["outcome"] for a in conn.execute("SELECT outcome FROM job_attempts WHERE job_id = %s ORDER BY attempt", (jid,))] == [
        "lease_expired", "succeeded"]


# --- defensive media handling: result shapes, silent video, typed errors ---------------------------------------------

def fail_once(vapi, conn, script, name="lecture.mp4"):
    """Upload, let the only attempt run, return (source row, job row)."""
    sid, jid = upload_ok(vapi, script, name)
    with vapi.stack.pool.connection() as c:
        c.execute("UPDATE jobs SET max_attempts = 1 WHERE id = %s", (jid,))
    drain(vapi.stack.worker)
    return (conn.execute("SELECT * FROM sources WHERE id = %s", (sid,)).fetchone(),
            conn.execute("SELECT * FROM jobs WHERE id = %s", (jid,)).fetchone())


def test_silent_video_is_ingested_as_keyframes_without_transcribing(vapi, conn):
    sid, jid = upload_ok(vapi, {"duration": 30, "cuts": [10], "words": [], "audio": False})
    drain(vapi.stack.worker)
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"
    assert [u["ingest_key"] for u in units(conn, sid)] == ["k0", "k1"]
    assert vapi.stack.media.transcriber.calls == 0 and vapi.stack.media.scenes.calls == 1
    assert jobs.get_job(conn, jid)["status"] == "succeeded"


def test_silent_video_without_keyframes_says_an_audio_stream_is_required(vapi, conn):
    vapi.stack.settings.extract_figures = False
    src, job = fail_once(vapi, conn, {"duration": 30, "cuts": [], "words": [], "audio": False})
    assert src["state"] == "failed" and "audio stream required" in src["error"]
    assert "stage=segmentation" in job["last_error"] and vapi.stack.media.transcriber.calls == 0


def test_no_speech_no_scenes_still_gives_one_keyframe(vapi, conn):
    sid, _ = upload_ok(vapi, {"duration": 30, "cuts": [], "words": []})        # empty transcript, empty scene list
    drain(vapi.stack.worker)
    assert [u["ingest_key"] for u in units(conn, sid)] == ["k0"]
    assert vapi.stack.media.transcriber.calls == 1


def test_an_unexpected_index_error_becomes_a_typed_error_and_leaves_no_trace(vapi, conn):
    from pathlib import Path

    def decode_missing_stream():
        return ()[0]                                           # IndexError: tuple index out of range
    vapi.stack.media.transcriber.hook = decode_missing_stream
    src, job = fail_once(vapi, conn, LECTURE)
    assert job["status"] == "dead" and src["state"] == "failed"
    for text in (src["error"], job["last_error"]):
        assert text.startswith("MediaError: unexpected failure during transcription [stage=transcription; retryable=no; "
                               f"source={src['id']}; cause=IndexError@test_video.py:")
        assert "tuple index out of range" not in text and vapi.stack.settings.data_dir not in text and "/" not in text
    assert units(conn, src["id"]) == [] and vapi.stack.media.frames.calls == []
    assert conn.execute("SELECT count(*) AS n FROM source_artifacts WHERE source_id = %s", (src["id"],)).fetchone()["n"] == 0
    assert not (Path(vapi.stack.settings.data_dir) / str(vapi.cid) / str(src["id"]) / "derived").exists()
    conn.commit()
    shown = next(s for s in vapi.get(f"/courses/{vapi.cid}").json()["sources"] if s["id"] == src["id"])
    assert shown["job"]["last_error"] == job["last_error"]     # what the course page shows after "Could not be processed: "
    vapi.stack.media.transcriber.hook = None
    assert vapi.post(f"/jobs/{job['id']}/retry").status_code == 200           # the upload stayed: a retry works
    drain(vapi.stack.worker)
    assert len(units(conn, src["id"])) == 5


@pytest.mark.parametrize(("provider", "method", "result", "stage"), [
    ("transcriber", "transcribe", lambda *a: None, None),                                   # no transcript object: no words
    ("transcriber", "transcribe", lambda *a: type("T", (), {"words": [(1.0, 2.0)]})(), "transcription"),
    ("transcriber", "transcribe", lambda *a: type("T", (), {"words": [[1.0, float("nan"), "x"]]})(), "transcription"),
    ("scenes", "cuts", lambda *a: None, None),                                              # no scene list: no cuts
    ("scenes", "cuts", lambda *a: [(1.0, 2.0)], "scene_detection"),
    ("frames", "frame", lambda *a: b"", "frame_extraction"),
    ("frames", "frame", lambda *a: None, "frame_extraction"),
])
def test_malformed_provider_results_are_validated_before_use(vapi, conn, monkeypatch, provider, method, result, stage):
    monkeypatch.setattr(getattr(vapi.stack.media, provider), method, result)
    src, job = fail_once(vapi, conn, {"duration": 30, "cuts": [], "words": speak(1, "some words here.")})
    if stage is None:
        assert src["state"] == "ready" and [u["modality"] for u in units(conn, src["id"])][-1] == "figure"
    else:
        assert src["state"] == "failed" and f"[stage={stage}; retryable=no; source={src['id']}]" in job["last_error"]
        assert units(conn, src["id"]) == []


def test_audio_only_and_unknown_duration_are_rejected_by_the_ingest_probe(vapi, conn, monkeypatch):
    from app.ingest.media import MediaInfo
    for info, reason in ((MediaInfo(30.0, False, True), "no picture track (audio only)"),
                         (MediaInfo(float("nan"), True, True), "duration is unknown")):
        sid, jid = upload_ok(vapi, {"duration": 30 + len(reason), "cuts": [], "words": []})
        monkeypatch.setattr(vapi.stack.media.prober, "probe", lambda path, info=info: info)
        with vapi.stack.pool.connection() as c:
            c.execute("UPDATE jobs SET max_attempts = 1 WHERE id = %s", (jid,))
        drain(vapi.stack.worker)
        monkeypatch.undo()
        err = conn.execute("SELECT error FROM sources WHERE id = %s", (sid,)).fetchone()["error"]
        assert reason in err and f"[stage=probe; retryable=no; source={sid}]" in err
    assert vapi.stack.media.transcriber.calls == 0


def test_a_malformed_stored_asr_run_is_recomputed(vapi, conn, monkeypatch):
    from app.llm import Models
    real, asked = Models.find_run, []

    def find_run(self, c, role, *args):
        asked.append(role)
        if asked == ["asr"]:                                    # the first lookup: a run stored in another shape
            return {"id": 0, "output": {"words": [[1]], "cuts": "x"}}
        return real(self, c, role, *args)
    monkeypatch.setattr(Models, "find_run", find_run)
    sid, jid = upload_ok(vapi, LECTURE)
    drain(vapi.stack.worker)
    assert jobs.get_job(conn, jid)["status"] == "succeeded" and len(units(conn, sid)) == 5
    assert vapi.stack.media.transcriber.calls == 1 and vapi.stack.media.scenes.calls == 1


def test_video_without_a_useful_extension_is_accepted_by_content(api, conn):
    for name, head, ext in (("lecture", MP4_HEAD, ".mp4"), ("lecture.bin", EBML_HEAD, ".mkv"),
                            ("clip.download", EBML_HEAD[:4] + b"\x42\x82\x84webm", ".webm")):
        r = api.up(make_video({"duration": 10 + len(name), "words": [], "cuts": []}, head=head), name)
        assert r.status_code == 201, r.text
        src = r.json()["source"]
        assert src["kind"] == "video" and src["filename"] == name
        assert conn.execute("SELECT path FROM sources WHERE id = %s", (src["id"],)).fetchone()["path"].endswith(f"original{ext}")
    assert api.up(b"plain text", "notes").status_code == 415                               # not a video: still refused
    assert api.up(make_video(raw=b"{ not json"), "broken").status_code == 422              # a video head, probe fails
    assert api.up(make_video({"duration": 10, "words": [], "cuts": [], "video": False}), "song").status_code == 422


def test_video_recovers_from_a_frame_token_loop_without_losing_transcript_or_provenance(vapi, conn):
    from app.llm import DegenerateOutput

    calls = 0

    def describe_frame(image, context, default):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise DegenerateOutput("prediction aborted, token repeat limit reached")
        return f"Slide on screen {context}"

    vapi.stack.chat.vlm_hook = describe_frame
    sid, jid = upload_ok(vapi, LECTURE)
    drain(vapi.stack.worker)
    rows = {u["ingest_key"]: u for u in units(conn, sid)}
    assert sorted(rows) == ["k0", "k1", "k2", "s0", "s2"]
    assert jobs.get_job(conn, jid)["status"] == "succeeded"
    assert conn.execute("SELECT state FROM sources WHERE id = %s", (sid,)).fetchone()["state"] == "ready"
    assert vapi.stack.media.transcriber.calls == 1 and calls == 4
    recovered = conn.execute("SELECT status, params FROM model_runs WHERE role = 'vlm' ORDER BY id").fetchall()
    assert recovered[0]["status"] == "invalid_output" and recovered[0]["params"]["seed"] == 0
    assert recovered[1]["status"] == "ok" and recovered[1]["params"]["seed"] == 1
    frame = rows["k0"]
    assert frame["model_run_id"] == conn.execute("SELECT id FROM model_runs WHERE role = 'vlm' AND status = 'ok' ORDER BY id LIMIT 1").fetchone()["id"]
    assert (frame["t_start"], frame["t_end"]) == (0, 100)
