"""Live course evaluation (SPEC §12.4): evaluation sessions over completed tutor answers of one course.

A session collects answers the user already got from chat (or asks through the normal `tutor.chat_turn`), takes a
reviewer's annotations, and generates reports with `eval/live_report.py` (the dataset report pipeline). The tutor is
never rerun except by `ask` and `rerun`, which the user calls explicitly. When the first report starts the session is
frozen: every item gets its `snapshot` and reports read only that. Annotations are a reviewer's input; no code here
writes a label, a reference answer or a location.

Report generation runs in a thread of the API process and reports progress in `evaluation_reports`.
ponytail: a restart loses a running report (`fail_stale` marks it failed at startup; with several API processes one
restart also fails the others' running reports). Move it to the job queue if reports must survive restarts.
"""

import json
import logging
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from app import tutor
from app.config import Settings
from app.llm import Models

log = logging.getLogger("evaluation")
EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"
Category = Literal["direct", "multi_source", "diagram", "prerequisite", "numerical", "ambiguous", "off_material"]


class EvaluationError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class GoldIn(BaseModel):
    """One expected source location: a PDF page (optionally a region), a slide, or a video time."""
    source_id: int
    page: int | None = Field(None, ge=1)                 # pdf page or slide number
    bbox: list[float] | None = None                      # x0, y0, x1, y1 in PDF points, origin top-left
    t: float | None = Field(None, ge=0)                  # video seconds


class AnnotationIn(BaseModel):
    expected: Literal["answerable", "off_material"] | None = None
    category: Category | None = None
    reference_answer: str | None = Field(None, max_length=8000)
    gold: list[GoldIn] = Field(default=[], max_length=30)
    human_reviewed: bool = False
    reviewed_by: str | None = Field(None, max_length=200)


class SessionIn(BaseModel):
    name: str = Field(min_length=1, max_length=200, pattern=r"\S")


class ItemsIn(BaseModel):
    answer_ids: list[int] = Field(min_length=1, max_length=200)


class AskIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    response_mode: Literal["brief", "deep"] = "brief"


class ReportIn(BaseModel):
    mode: Literal["diagnostic", "formal"]
    include_personalization: bool = False


def _live():
    """eval/live_report.py (and with it report.py, rag_eval.py, common.py). The API runs from a repository checkout."""
    if not (EVAL_DIR / "live_report.py").is_file():
        raise EvaluationError(503, f"the evaluation tools are not installed next to the backend ({EVAL_DIR})")
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    import live_report
    return live_report


# --- sessions and items -----------------------------------------------------------------------------------------------------

def _session(conn: psycopg.Connection, session_id: int, *, lock: bool = False) -> dict:
    row = conn.execute("SELECT * FROM evaluation_sessions WHERE id = %s" + (" FOR UPDATE" if lock else ""), (session_id,)).fetchone()
    if row is None:
        raise EvaluationError(404, "evaluation session not found")
    return row


def _open(conn: psycopg.Connection, session_id: int) -> dict:
    s = _session(conn, session_id, lock=True)
    if s["frozen_at"] is not None:
        raise EvaluationError(409, "this session is frozen: report generation has started, so its answers cannot change. "
                                   "Create a new session to evaluate other answers.")
    return s


def create_session(conn: psycopg.Connection, user_id: int, course_id: int, name: str) -> dict:
    sid = conn.execute("INSERT INTO evaluation_sessions (course_id, user_id, name) VALUES (%s, %s, %s) RETURNING id",
                       (course_id, user_id, name.strip())).fetchone()["id"]
    return session_out(conn, sid)


def list_sessions(conn: psycopg.Connection, user_id: int, course_id: int) -> list[dict]:
    return conn.execute(
        """SELECT s.id, s.name, s.created_at, s.frozen_at,
                  (SELECT count(*) FROM evaluation_items i WHERE i.session_id = s.id) AS items,
                  (SELECT count(*) FROM evaluation_reports r WHERE r.session_id = s.id) AS reports
           FROM evaluation_sessions s WHERE s.course_id = %s AND s.user_id = %s ORDER BY s.id DESC""",
        (course_id, user_id)).fetchall()


def candidates(conn: psycopg.Connection, student_id: int, course_id: int) -> list[dict]:
    """The caller's completed tutor answers in this course, newest first."""
    return conn.execute(
        """SELECT a.id AS answer_id, r.query AS question, a.refused, a.latency_ms, a.created_at
           FROM chat_messages m JOIN answers a ON a.id = m.answer_id JOIN retrievals r ON r.id = a.retrieval_id
           WHERE m.student_id = %s AND m.course_id = %s AND m.role = 'assistant' ORDER BY a.id DESC LIMIT 200""",
        (student_id, course_id)).fetchall()


def snapshot(conn: psycopg.Connection, answer_id: int) -> dict:
    """Everything a report needs about one stored answer, read from the rows chat wrote. Nothing is recomputed."""
    a = conn.execute(
        """SELECT a.id AS answer_id, a.refused, a.refusal_reason, a.category, a.latency_ms, a.created_at,
                  a.generator_run_id, a.repair_run_id, a.translation_run_id, v.verifier_run_id, coalesce(v.level, 0) AS verification_level,
                  r.id AS retrieval_id, r.course_id, r.query, r.scope, r.mode, r.sufficient, r.top_rerank_score,
                  r.sufficiency_threshold_id, r.sufficiency_run_id, r.category AS retrieval_category
           FROM answers a JOIN retrievals r ON r.id = a.retrieval_id LEFT JOIN verifications v ON v.id = a.verification_id
           WHERE a.id = %s""", (answer_id,)).fetchone()
    claims = conn.execute(
        """SELECT c.idx, coalesce(c.shown_text, c.text) AS text, c.proposed_kind, c.verdict, c.disposition,
                  coalesce((SELECT array_agg(cc.unit_id ORDER BY cc.unit_id) FROM claim_citations cc
                            WHERE cc.answer_id = c.answer_id AND cc.claim_idx = c.idx AND cc.supported), '{}') AS citation_ids
           FROM answer_claims c WHERE c.answer_id = %s ORDER BY c.idx""", (answer_id,)).fetchall()
    units = conn.execute(
        """SELECT rr.unit_id, rr.final_rank AS rank, rr.rerank_score, rr.via, u.text, s.filename, u.page, u.t_start
           FROM retrieval_results rr JOIN content_units u ON u.id = rr.unit_id JOIN sources s ON s.id = u.source_id
           WHERE rr.retrieval_id = %s AND rr.final_rank IS NOT NULL ORDER BY rr.final_rank""", (a["retrieval_id"],)).fetchall()
    cited = list(dict.fromkeys(u for c in claims if c["disposition"] == "source" for u in c["citation_ids"]))
    rows = {r["unit_id"]: r for r in conn.execute(
        """SELECT u.id AS unit_id, u.source_id, s.kind AS source_kind, s.filename, u.modality, u.page, u.bbox, u.t_start, u.t_end,
                  u.text, (u.course_id = %s AND u.retired_at IS NULL AND s.retired_at IS NULL
                           AND (u.page IS NOT NULL OR u.t_start IS NOT NULL)) AS valid
           FROM content_units u JOIN sources s ON s.id = u.source_id WHERE u.id = ANY(%s)""", (a["course_id"], cited)).fetchall()}
    retrieved = {u["unit_id"] for u in units}
    run_ids = [a[k] for k in ("sufficiency_run_id", "generator_run_id", "verifier_run_id", "repair_run_id", "translation_run_id") if a[k]]
    runs = conn.execute(
        """SELECT mr.id, mr.role, m.name AS model, m.family, m.version, p.name AS prompt, p.version AS prompt_version, mr.status,
                  mr.latency_ms, mr.tokens_in, mr.tokens_out
           FROM model_runs mr JOIN model_configs m ON m.id = mr.model_id LEFT JOIN prompts p ON p.id = mr.prompt_id
           WHERE mr.id = ANY(%s) ORDER BY mr.id""", (run_ids,)).fetchall()
    return {
        "answer_id": a["answer_id"], "course_id": a["course_id"], "question": a["query"], "created_at": a["created_at"].isoformat(),
        "refused": a["refused"], "refusal_reason": a["refusal_reason"], "category": a["category"], "latency_ms": a["latency_ms"],
        "verification_level": a["verification_level"], "claims": claims,
        "citations": [{**rows[u], "bbox": [float(x) for x in rows[u]["bbox"]] if rows[u]["bbox"] else None,
                       "retrieved": u in retrieved} for u in cited if u in rows],
        "retrieval": {"id": a["retrieval_id"], "mode": a["mode"], "scope": a["scope"], "sufficient": a["sufficient"],
                      "top_rerank_score": a["top_rerank_score"], "threshold_id": a["sufficiency_threshold_id"],
                      "category": a["retrieval_category"], "units": units},
        "model_runs": runs}


def _items(conn: psycopg.Connection, session_id: int) -> list[dict]:
    """Items in selection order, each with its snapshot: the frozen one, or a fresh read while the session is open."""
    rows = conn.execute("SELECT * FROM evaluation_items WHERE session_id = %s ORDER BY id", (session_id,)).fetchall()
    for r in rows:
        if r["snapshot"] is None:
            r["snapshot"] = snapshot(conn, r["answer_id"])
    return rows


def session_out(conn: psycopg.Connection, session_id: int) -> dict:
    live = _live()
    s = _session(conn, session_id)
    items = []
    for i in _items(conn, session_id):
        snap = i["snapshot"]
        items.append({
            "id": i["id"], "answer_id": i["answer_id"], "question": snap["question"], "refused": snap["refused"],
            "refusal_reason": snap["refusal_reason"], "latency_ms": snap["latency_ms"], "created_at": snap["created_at"],
            "answer_text": " ".join(c["text"] for c in snap["claims"] if c["disposition"] in ("source", "outside")),
            "citations": [{k: c[k] for k in ("unit_id", "source_id", "source_kind", "filename", "page", "bbox", "t_start", "t_end")}
                          for c in snap["citations"]],
            **{k: i[k] for k in ("expected", "category", "reference_answer", "gold", "human_reviewed", "reviewed_by", "reviewed_at")},
            "missing": live.missing_annotations(i)})
    sources = conn.execute("SELECT id, kind, filename, state FROM sources WHERE course_id = %s AND state <> 'retired' ORDER BY id",
                           (s["course_id"],)).fetchall()
    reports = [report_out(r) for r in conn.execute(
        "SELECT * FROM evaluation_reports WHERE session_id = %s ORDER BY id DESC", (session_id,)).fetchall()]
    return {**{k: s[k] for k in ("id", "course_id", "name", "created_at", "frozen_at", "dataset_sha256")},
            "items": items, "sources": sources, "reports": reports,
            "formal_ready": bool(items) and not any(i["missing"] for i in items),
            "unreviewed": sum(not i["human_reviewed"] for i in items)}


def add_items(conn: psycopg.Connection, session_id: int, student_id: int, answer_ids: list[int]) -> dict:
    s = _open(conn, session_id)
    own = {r["answer_id"] for r in conn.execute(
        "SELECT answer_id FROM chat_messages WHERE student_id = %s AND course_id = %s AND answer_id = ANY(%s)",
        (student_id, s["course_id"], answer_ids)).fetchall()}
    if set(answer_ids) - own:                      # another course, another user, or no such answer: all look the same
        raise EvaluationError(404, f"not a completed tutor answer of yours in this course: {sorted(set(answer_ids) - own)}")
    for a in dict.fromkeys(answer_ids):
        conn.execute("INSERT INTO evaluation_items (session_id, answer_id) VALUES (%s, %s) ON CONFLICT DO NOTHING", (session_id, a))
    return session_out(conn, session_id)


def remove_item(conn: psycopg.Connection, session_id: int, item_id: int) -> dict:
    _open(conn, session_id)
    if conn.execute("DELETE FROM evaluation_items WHERE id = %s AND session_id = %s", (item_id, session_id)).rowcount == 0:
        raise EvaluationError(404, "evaluation item not found")
    return session_out(conn, session_id)


def ask(conn: psycopg.Connection, models: Models, settings: Settings, session_id: int, student_id: int, body: AskIn) -> dict:
    """Ask the normal tutor inside the session (a real chat turn, learner effects included) and select its answer."""
    s = _open(conn, session_id)
    ans = tutor.chat_turn(conn, models, settings, s["course_id"], body.message, None, student_id, response_mode=body.response_mode)
    return add_items(conn, session_id, student_id, [ans.answer_id])


def rerun(conn: psycopg.Connection, models: Models, settings: Settings, session_id: int, student_id: int, item_id: int) -> dict:
    """Explicit request only: ask the item's question again and select the new answer in its place. The annotations,
    which describe the question, move to the new item; the review flag does not (the answer changed)."""
    s = _open(conn, session_id)
    old = conn.execute(
        """SELECT i.*, r.query FROM evaluation_items i JOIN answers a ON a.id = i.answer_id JOIN retrievals r ON r.id = a.retrieval_id
           WHERE i.id = %s AND i.session_id = %s""", (item_id, session_id)).fetchone()
    if old is None:
        raise EvaluationError(404, "evaluation item not found")
    ans = tutor.chat_turn(conn, models, settings, s["course_id"], old["query"], None, student_id)
    conn.execute("DELETE FROM evaluation_items WHERE id = %s", (item_id,))
    conn.execute(
        """INSERT INTO evaluation_items (session_id, answer_id, expected, category, reference_answer, gold)
           VALUES (%s, %s, %s, %s, %s, %s)""",
        (session_id, ans.answer_id, old["expected"], old["category"], old["reference_answer"], Jsonb(old["gold"])))
    return session_out(conn, session_id)


def annotate(conn: psycopg.Connection, session_id: int, item_id: int, body: AnnotationIn) -> dict:
    """Store a reviewer's annotation exactly as given, after checking it. Evidence must be a source of this course."""
    s = _session(conn, session_id, lock=True)
    if conn.execute("SELECT 1 FROM evaluation_items WHERE id = %s AND session_id = %s", (item_id, session_id)).fetchone() is None:
        raise EvaluationError(404, "evaluation item not found")
    if (body.expected == "off_material") != (body.category == "off_material") and body.expected and body.category:
        raise EvaluationError(422, "the off-material label and the off_material category go together")
    if body.expected == "off_material" and body.gold:
        raise EvaluationError(422, "an off-material question has no source location")
    sources = {r["id"]: r for r in conn.execute("SELECT id, kind, filename FROM sources WHERE course_id = %s", (s["course_id"],)).fetchall()}
    gold = []
    for g in body.gold:
        src = sources.get(g.source_id)
        if src is None:
            raise EvaluationError(422, f"source {g.source_id} does not belong to this course")
        if src["kind"] == "video":
            if g.t is None or g.page is not None or g.bbox is not None:
                raise EvaluationError(422, f"{src['filename']} is a video: give a timestamp in seconds, no page or region")
            gold.append({"source_id": src["id"], "source": src["filename"], "kind": "video", "t": g.t})
            continue
        if g.page is None or g.t is not None:
            raise EvaluationError(422, f"{src['filename']}: give a page or slide number, no timestamp")
        loc = {"source_id": src["id"], "source": src["filename"], "kind": "slide" if src["kind"] == "pptx" else "pdf", "page": g.page}
        if g.bbox is not None:
            if len(g.bbox) != 4 or not (g.bbox[0] < g.bbox[2] and g.bbox[1] < g.bbox[3]) or min(g.bbox) < 0:
                raise EvaluationError(422, "a region is [x0, y0, x1, y1] in PDF points with x0 < x1 and y0 < y1")
            loc["bbox"] = [round(x, 2) for x in g.bbox]
        gold.append(loc)
    reviewer = (body.reviewed_by or "").strip() or None
    if body.human_reviewed and not reviewer:
        raise EvaluationError(422, "a human review needs the reviewer's name")
    conn.execute(
        """UPDATE evaluation_items SET expected = %s, category = %s, reference_answer = %s, gold = %s, human_reviewed = %s,
                  reviewed_by = %s, reviewed_at = CASE WHEN %s THEN now() END WHERE id = %s""",
        (body.expected, body.category, (body.reference_answer or "").strip() or None, Jsonb(gold), body.human_reviewed,
         reviewer if body.human_reviewed else None, body.human_reviewed, item_id))
    return session_out(conn, session_id)


# --- reports ------------------------------------------------------------------------------------------------------------------

def report_out(r: dict) -> dict:
    summary = r["summary"] or {}
    return {**{k: r[k] for k in ("id", "session_id", "mode", "include_personalization", "status", "progress", "error", "final",
                                 "created_at", "finished_at")},
            "run": Path(r["run_dir"]).name if r["run_dir"] else None, **{k: summary.get(k) for k in (
                "final_label", "checks", "failures", "personalization", "n_questions")},
            "files": sorted(summary.get("artifacts", {}).values())}


def get_report(conn: psycopg.Connection, report_id: int) -> dict:
    row = conn.execute("SELECT * FROM evaluation_reports WHERE id = %s", (report_id,)).fetchone()
    if row is None:
        raise EvaluationError(404, "evaluation report not found")
    return row


def start_report(conn: psycopg.Connection, session_id: int, body: ReportIn) -> dict:
    """Check the request, freeze the session on its first report, and insert the report row. The caller starts `run_report`."""
    live = _live()
    s = _session(conn, session_id, lock=True)
    items = conn.execute("SELECT * FROM evaluation_items WHERE session_id = %s ORDER BY id", (session_id,)).fetchall()
    if not items:
        raise EvaluationError(409, "select at least one completed tutor answer first")
    if conn.execute("SELECT 1 FROM evaluation_reports WHERE session_id = %s AND status = 'running'", (session_id,)).fetchone():
        raise EvaluationError(409, "a report of this session is still being generated")
    if body.mode == "formal":
        bad = {i["answer_id"]: m for i in items if (m := live.missing_annotations(i))}
        if bad:
            raise EvaluationError(409, "formal mode needs every question annotated; missing: "
                                  + "; ".join(f"answer {a}: {', '.join(m)}" for a, m in bad.items()))
    if s["frozen_at"] is None:
        for i in items:
            conn.execute("UPDATE evaluation_items SET snapshot = %s WHERE id = %s",
                         (Jsonb(json.loads(json.dumps(snapshot(conn, i["answer_id"]), default=str))), i["id"]))
        frozen = [r["snapshot"] for r in conn.execute(           # hashed as stored, so a later read hashes the same
            "SELECT snapshot FROM evaluation_items WHERE session_id = %s ORDER BY id", (session_id,)).fetchall()]
        conn.execute("UPDATE evaluation_sessions SET frozen_at = now(), dataset_sha256 = %s WHERE id = %s",
                     (live.report.digest(frozen), session_id))
    return conn.execute("INSERT INTO evaluation_reports (session_id, mode, include_personalization) VALUES (%s, %s, %s) RETURNING *",
                        (session_id, body.mode, body.include_personalization)).fetchone()


def run_report(pool, models: Models, settings: Settings, report_id: int, provider: str) -> None:
    """Score the frozen items with the judge and write the run directory. Every outcome ends in the report row."""
    try:
        live = _live()
        with pool.connection() as conn:
            rep = get_report(conn, report_id)
            s = _session(conn, rep["session_id"])
            items = _items(conn, s["id"])

        def progress(done: int, total: int) -> None:
            with pool.connection() as c:
                c.execute("UPDATE evaluation_reports SET progress = %s WHERE id = %s", (0.9 * done / total, report_id))
        judge = settings.judge is not None
        seeds = {"bootstrap": 0, "n_boot": 1000}
        results = live.evaluate(models, settings, items, rep["mode"], judge=judge, n_boot=seeds["n_boot"], seed=seeds["bootstrap"],
                                progress=progress)
        with pool.connection() as conn:
            prov = live.common.provenance(conn, settings, provider=provider, seeds=seeds, threshold_ids=results["threshold_ids"],
                                          manifest={f"session_{s['id']}/answers": s["dataset_sha256"],
                                                    f"session_{s['id']}/annotations": live.report.digest(live.annotations_of(items))})
        rag = live.payload(results, prov, items, mode=rep["mode"], course_id=s["course_id"], session_id=s["id"],
                           frozen_sha256=s["dataset_sha256"], judge=judge)
        sim, pers = None, {"included": False, "reason": "Not requested for this report."}
        if rep["include_personalization"]:
            found = live.find_simulation()                # a saved result only; the simulation is never run from here
            if found:
                sim, pers = found[0], {"included": True, "source": str(found[1].relative_to(live.common.ROOT))}
            else:
                pers = {"included": False, "reason": "Requested, but no saved simulated-student result (simulate_*.json under "
                                                     "eval/results) exists; run eval/simulate.py or eval/run_all.py to create one."}
        rel = Path(str(s["course_id"])) / "evaluation" / f"session_{s['id']}" / \
            f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}_{rep['mode']}"
        paths = live.write(rag, sim, Path(settings.data_dir).resolve() / rel, pers)
        doc = json.loads(paths["json"].read_text())
        summary = {"final_label": doc["final_label"], "checks": doc["integrity"]["checks"], "failures": doc["failures"],
                   "personalization": pers, "n_questions": doc["dataset"]["n_questions"], "artifacts": doc["artifacts"]}
        with pool.connection() as conn:
            conn.execute(
                """UPDATE evaluation_reports SET status = 'done', progress = 1, final = %s, summary = %s, run_dir = %s,
                          finished_at = now() WHERE id = %s""", (doc["final"], Jsonb(summary), str(rel), report_id))
    except Exception as e:  # noqa: BLE001 - a background thread: the failure must reach the report row, not only the log
        log.exception("evaluation report %s failed", report_id)
        with pool.connection() as conn:
            conn.execute("UPDATE evaluation_reports SET status = 'failed', error = %s, finished_at = now() WHERE id = %s",
                         (f"{type(e).__name__}: {e}"[:2000], report_id))


def spawn_report(pool, models: Models, settings: Settings, report_id: int, provider: str) -> None:
    threading.Thread(target=run_report, args=(pool, models, settings, report_id, provider), name=f"evaluation-report-{report_id}",
                     daemon=True).start()


def fail_stale(pool) -> None:
    """At API start: a report still `running` belonged to a process that is gone."""
    with pool.connection() as conn:
        conn.execute("UPDATE evaluation_reports SET status = 'failed', error = 'interrupted: the API restarted while the "
                     "report was being generated', finished_at = now() WHERE status = 'running'")
