import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  api, type EvalAnnotation, type EvalCandidate, type EvalCategory, type EvalGold, type EvalItem, type EvalReport,
  type EvalSession, type EvalSessionSummary,
} from "./api";
import { progressPercent } from "./bbox";
import { fmtTime } from "./citation";
import { PageHeading } from "./PageHeading";
import { PdfView } from "./PdfView";

const CATEGORIES: EvalCategory[] = ["direct", "multi_source", "diagram", "prerequisite", "numerical", "ambiguous"];
const FILE_LABELS: Record<string, string> = {
  "system_evaluation.zip": "Download ZIP", "system_evaluation.md": "Report (Markdown)", "system_evaluation.json": "JSON",
  "rag_question_results.csv": "Per-question CSV", "rag_summary.csv": "Summary CSV", "personalization_results.csv": "Personalization CSV",
};

function goldLabel(g: EvalGold): string {
  if (g.t != null) return `${g.source} · ${fmtTime(g.t)}`;
  return `${g.source} · ${g.kind === "slide" ? "slide" : "page"} ${g.page}${g.bbox ? " · region" : ""}`;
}

/** The annotation form for one selected answer, with the course's uploaded sources beside it. Everything here is the
 *  reviewer's own input: nothing is pre-filled from the tutor's answer, and the tutor's citations only move the viewer. */
function Annotator({ item, session, reviewer, onSave }: {
  item: EvalItem; session: EvalSession; reviewer: string; onSave: (body: EvalAnnotation) => Promise<void>;
}) {
  const [expected, setExpected] = useState(item.expected);
  const [category, setCategory] = useState(item.category);
  const [reference, setReference] = useState(item.reference_answer ?? "");
  const [gold, setGold] = useState<EvalGold[]>(item.gold);
  const [reviewed, setReviewed] = useState(item.human_reviewed);
  const [by, setBy] = useState(item.reviewed_by ?? reviewer);
  const [sourceId, setSourceId] = useState<number | null>(session.sources[0]?.id ?? null);
  const [page, setPage] = useState(1);
  const [pages, setPages] = useState<number | null>(null);
  const [region, setRegion] = useState<number[] | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [busy, setBusy] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const source = session.sources.find((s) => s.id === sourceId) ?? null;
  const off = expected === "off_material";

  const show = (id: number, p: number | null, t: number | null) => {
    setSourceId(id); setRegion(null);
    if (p != null) setPage(p);
    if (t != null) { setSeconds(Math.round(t)); if (video.current) video.current.currentTime = t; }
  };
  const add = (g: EvalGold) => setGold((cur) => [...cur, { ...g, source: source?.filename, kind: source?.kind === "pptx" ? "slide" : source?.kind }]);
  const save = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      await onSave({
        expected, category: off ? "off_material" : category, reference_answer: off ? null : reference,
        gold: off ? [] : gold.map(({ source_id, page: p, bbox, t }) => ({ source_id, page: p, bbox, t })),
        human_reviewed: reviewed, reviewed_by: reviewed ? by : null,
      });
    } finally { setBusy(false); }
  };

  return (
    <div className="card eval-annotate">
      <form onSubmit={(e) => void save(e)}>
        <div className="eyebrow">Annotate answer {item.answer_id}</div>
        <p className="q">{item.question}</p>
        <div className="message">{item.refused ? <em>The tutor refused ({item.refusal_reason}).</em> : item.answer_text}</div>
        {item.citations.length > 0 && (
          <p className="muted">The tutor cited (click to look, nothing is added):{" "}
            {item.citations.map((c) => (
              <button type="button" key={c.unit_id} className="chip" onClick={() => show(c.source_id, c.page, c.t_start)}>
                {c.filename} {c.page != null ? `p.${c.page}` : c.t_start != null ? fmtTime(c.t_start) : ""}
              </button>))}
          </p>
        )}
        <fieldset>
          <legend>Expected outcome</legend>
          <label><input type="radio" name="expected" checked={expected === "answerable"} onChange={() => setExpected("answerable")} /> Answerable from the course</label>{" "}
          <label><input type="radio" name="expected" checked={off} onChange={() => setExpected("off_material")} /> Off-material (should be refused)</label>
        </fieldset>
        {!off && (
          <>
            <label className="block">Category{" "}
              <select value={category && category !== "off_material" ? category : ""} onChange={(e) => setCategory((e.target.value || null) as EvalCategory | null)}>
                <option value="">Choose…</option>
                {CATEGORIES.map((c) => <option key={c} value={c}>{c.replace("_", " ")}</option>)}
              </select>
            </label>
            <label className="block">Reference answer
              <textarea rows={5} value={reference} onChange={(e) => setReference(e.target.value)}
                        placeholder="What a complete, correct answer says, in full sentences." />
            </label>
            <div className="eyebrow">Expected source locations</div>
            {gold.length === 0 ? <p className="muted">None yet. Pick a page, slide, region or video time on the right and add it.</p> : (
              <ul>{gold.map((g, i) => (
                <li key={i}>{goldLabel(g)}{" "}
                  <button type="button" className="chip" onClick={() => show(g.source_id, g.page ?? null, g.t ?? null)}>Show</button>
                  <button type="button" className="chip" onClick={() => setGold(gold.filter((_, j) => j !== i))}>Remove</button></li>))}</ul>
            )}
          </>
        )}
        <fieldset>
          <legend>Human review</legend>
          <label><input type="checkbox" checked={reviewed} onChange={(e) => setReviewed(e.target.checked)} /> I checked this annotation against the sources</label>
          {reviewed && <label className="block">Reviewed by <input value={by} onChange={(e) => setBy(e.target.value)} required maxLength={200} /></label>}
        </fieldset>
        <div className="row"><button disabled={busy}>{busy ? "Saving…" : "Save annotation"}</button></div>
      </form>

      <div>
        <label className="block">Course source{" "}
          <select value={sourceId ?? ""} onChange={(e) => { setSourceId(Number(e.target.value)); setPage(1); setPages(null); setRegion(null); }}>
            {session.sources.map((s) => <option key={s.id} value={s.id}>{s.filename} ({s.kind === "pptx" ? "slides" : s.kind})</option>)}
          </select>
        </label>
        {source === null && <p className="muted">This course has no sources.</p>}
        {source && source.kind !== "video" && (
          <>
            <div className="row">
              <label>{source.kind === "pptx" ? "Slide" : "Page"}{" "}
                <input type="number" min={1} max={pages ?? undefined} value={page}
                       onChange={(e) => { setPage(Math.max(1, Number(e.target.value) || 1)); setRegion(null); }} />{pages ? ` of ${pages}` : ""}</label>
              <button type="button" disabled={off} onClick={() => add({ source_id: source.id, page })}>Add {source.kind === "pptx" ? "slide" : "page"}</button>
              <button type="button" disabled={off || !region} onClick={() => { if (region) add({ source_id: source.id, page, bbox: region }); setRegion(null); }}>Add marked region</button>
            </div>
            <p className="muted">Drag on the page to mark a region.</p>
            <PdfView key={`${source.id}:${page}`} sourceId={source.id} page={page} bbox={region} onRegion={setRegion} onPages={setPages} />
          </>
        )}
        {source && source.kind === "video" && (
          <>
            <video ref={video} src={api.fileUrl(source.id)} controls preload="metadata" aria-label={`Video ${source.filename}`}
                   onTimeUpdate={(e) => setSeconds(Math.round(e.currentTarget.currentTime))} />
            <div className="row">
              <label>Time (seconds){" "}
                <input type="number" min={0} value={seconds} onChange={(e) => { const t = Math.max(0, Number(e.target.value) || 0); setSeconds(t); if (video.current) video.current.currentTime = t; }} /></label>
              <button type="button" disabled={off} onClick={() => add({ source_id: source.id, t: seconds })}>Add timestamp {fmtTime(seconds)}</button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function ReportRow({ r }: { r: EvalReport }) {
  const failed = (r.checks ?? []).filter((c) => !c.ok);
  return (
    <div className="eval-report">
      <strong>{r.mode === "formal" ? "Formal" : "Diagnostic"} report</strong>
      {r.final_label && <span className={`badge ${r.final ? "ready" : "warn"}`}>{r.final_label}</span>}
      {r.mode === "diagnostic" && r.status === "done" && <span className="badge ai">judge-based, non-final</span>}
      <span className="muted"> · {new Date(r.created_at).toLocaleString()}{r.run ? ` · ${r.run}` : ""}</span>
      {r.status === "running" && (
        <p role="status">Generating… {progressPercent(r.progress)}%<progress value={r.progress} max={1} aria-label="Report generation progress" /></p>
      )}
      {r.status === "failed" && <p role="alert" className="error">Generation failed: {r.error}</p>}
      {r.status === "done" && (
        <>
          {failed.length > 0 ? (
            <details open={r.mode === "formal"}>
              <summary>Not final: {failed.length} of {r.checks?.length} conditions failed</summary>
              <ul>{failed.map((c) => <li key={c.name}><code>{c.name}</code>: {c.detail}</li>)}</ul>
            </details>
          ) : <p className="ok">Every finality condition passed.</p>}
          {r.failures && r.failures.length > 0 && (
            <ul className="error">{r.failures.map((f) => <li key={f.answer_id}>Answer {f.answer_id}: judge failed ({f.error})</li>)}</ul>
          )}
          <p className="muted">Personalization: {r.personalization?.included ? `included from ${r.personalization.source} (not rerun)` : `not included. ${r.personalization?.reason ?? ""}`}</p>
          <div className="row">
            {Object.entries(FILE_LABELS).filter(([name]) => r.files.includes(name)).map(([name, label]) => (
              <a key={name} href={api.evalFileUrl(r.id, name)} download>{label}</a>))}
          </div>
        </>
      )}
    </div>
  );
}

/** Live course evaluation: select completed tutor answers, annotate them, generate a system-evaluation report. */
export function Evaluation({ courseId, reviewer }: { courseId: number | null; reviewer: string }) {
  const [sessions, setSessions] = useState<EvalSessionSummary[]>([]);
  const [session, setSession] = useState<EvalSession | null>(null);
  const [candidates, setCandidates] = useState<EvalCandidate[]>([]);
  const [picked, setPicked] = useState<number[]>([]);
  const [name, setName] = useState("");
  const [question, setQuestion] = useState("");
  const [editing, setEditing] = useState<number | null>(null);
  const [mode, setMode] = useState<"diagnostic" | "formal">("diagnostic");
  const [personalization, setPersonalization] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const guard = useCallback(async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null);
    try { await fn(); } catch (e) { setError((e as Error).message); } finally { setBusy(null); }
  }, []);
  const loadList = useCallback(async () => {
    if (courseId === null) return;
    const [list, answers] = await Promise.all([api.evalSessions(courseId), api.evalAnswers(courseId)]);
    setSessions(list); setCandidates(answers);
  }, [courseId]);
  useEffect(() => {
    setSession(null); setSessions([]); setCandidates([]); setEditing(null); setPicked([]);
    void guard("load", loadList);
  }, [guard, loadList]);

  const sessionId = session?.id ?? null;
  const running = session?.reports.some((r) => r.status === "running") ?? false;
  useEffect(() => {
    if (sessionId === null || !running) return;
    const timer = setInterval(() => void api.evalSession(sessionId).then(setSession).catch((e: Error) => setError(e.message)), 1500);
    return () => clearInterval(timer);
  }, [sessionId, running]);

  if (courseId === null) return <p className="muted">Choose or create a course in the Course library first.</p>;
  const frozen = session?.frozen_at != null;
  const inSession = new Set(session?.items.map((i) => i.answer_id));
  const available = candidates.filter((c) => !inSession.has(c.answer_id));
  const incomplete = session?.items.filter((i) => i.missing.length > 0).length ?? 0;
  const item = session?.items.find((i) => i.id === editing) ?? null;
  const open = (id: number) => guard("open", async () => { setSession(await api.evalSession(id)); setEditing(null); setPicked([]); });

  return (
    <section>
      <PageHeading eyebrow="System evaluation" title={<>Evaluate the tutor on <em>your course</em></>}>
        Ask the tutor as usual, select completed answers, optionally annotate what a correct answer and its sources are,
        then generate a report. The tutor is not rerun unless you ask for it.
      </PageHeading>
      {error && <p role="alert" className="error">{error}</p>}

      <div className="card">
        <form className="row" onSubmit={(e) => { e.preventDefault(); void guard("create", async () => { setSession(await api.evalCreate(courseId, name)); setName(""); setEditing(null); await loadList(); }); }}>
          <label>Evaluation session{" "}
            <select value={session?.id ?? ""} onChange={(e) => { if (e.target.value) void open(Number(e.target.value)); else setSession(null); }}>
              <option value="">Choose…</option>
              {sessions.map((s) => <option key={s.id} value={s.id}>{s.name} · {s.items} answers{s.frozen_at ? " · frozen" : ""}</option>)}
            </select>
          </label>
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="New session name" maxLength={200} aria-label="New session name" />
          <button disabled={busy !== null || !name.trim()}>Create session</button>
        </form>
      </div>

      {session && (
        <>
          <h2>{session.name} <span className={`badge ${frozen ? "warn" : "ready"}`}>{frozen ? "frozen" : "open"}</span></h2>
          {frozen
            ? <p className="muted">Frozen {new Date(session.frozen_at!).toLocaleString()} when report generation began: the selected answers
                cannot change (dataset {session.dataset_sha256?.slice(0, 12)}). Annotations can still be edited for a formal report.</p>
            : <p className="muted">Open: add or remove answers freely. The selection freezes when the first report is generated.</p>}

          {!frozen && (
            <div className="card">
              <div className="eyebrow">Add completed tutor answers</div>
              {available.length === 0 ? <p className="muted">No other completed answers in this course. Ask in “Study with a tutor” or below.</p> : (
                <>
                  <table>
                    <thead><tr><th /><th>Question</th><th>Outcome</th><th>Asked</th></tr></thead>
                    <tbody>{available.map((c) => (
                      <tr key={c.answer_id}>
                        <td><input type="checkbox" aria-label={`Select answer ${c.answer_id}`} checked={picked.includes(c.answer_id)}
                                   onChange={(e) => setPicked(e.target.checked ? [...picked, c.answer_id] : picked.filter((p) => p !== c.answer_id))} /></td>
                        <td>{c.question}</td><td>{c.refused ? "refused" : "answered"}</td>
                        <td className="muted">{new Date(c.created_at).toLocaleString()}</td>
                      </tr>))}</tbody>
                  </table>
                  <div className="row">
                    <button disabled={busy !== null || picked.length === 0}
                            onClick={() => void guard("add", async () => { setSession(await api.evalAdd(session.id, picked)); setPicked([]); })}>
                      Add {picked.length || ""} selected</button>
                  </div>
                </>
              )}
              <form className="row" onSubmit={(e) => { e.preventDefault(); void guard("ask", async () => { setSession(await api.evalAsk(session.id, question)); setQuestion(""); await loadList(); }); }}>
                <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask the tutor a new question in this session"
                       maxLength={4000} style={{ flex: 1 }} aria-label="Question for the tutor" />
                <button disabled={busy !== null || !question.trim()}>{busy === "ask" ? "The tutor is answering…" : "Ask and add"}</button>
              </form>
            </div>
          )}

          <h2>Selected answers ({session.items.length})</h2>
          {session.items.length === 0 ? <p className="muted">Nothing selected yet.</p> : (
            <table>
              <thead><tr><th>Answer</th><th>Question</th><th>Outcome</th><th>Latency</th><th>Annotation</th><th /></tr></thead>
              <tbody>{session.items.map((i) => (
                <tr key={i.id}>
                  <td>{i.answer_id}</td><td>{i.question}</td><td>{i.refused ? "refused" : "answered"}</td>
                  <td>{i.latency_ms != null ? `${(i.latency_ms / 1000).toFixed(1)} s` : "—"}</td>
                  <td>{i.missing.length === 0 ? <span className="ok">complete</span> : <span className="warn">needs {i.missing.join(", ")}</span>}
                    {i.human_reviewed ? <span className="muted"> · reviewed by {i.reviewed_by}</span> : <span className="muted"> · not reviewed</span>}</td>
                  <td>
                    <button className="chip" onClick={() => setEditing(editing === i.id ? null : i.id)}>{editing === i.id ? "Close" : "Annotate"}</button>
                    {!frozen && <button className="chip" disabled={busy !== null}
                                        onClick={() => { if (window.confirm("Ask the tutor this question again and replace the selected answer?")) void guard("rerun", async () => { setSession(await api.evalRerun(session.id, i.id)); setEditing(null); await loadList(); }); }}>
                      {busy === "rerun" ? "Asking…" : "Ask again"}</button>}
                    {!frozen && <button className="chip" disabled={busy !== null}
                                        onClick={() => void guard("remove", async () => { setSession(await api.evalRemove(session.id, i.id)); setEditing(null); })}>Remove</button>}
                  </td>
                </tr>))}</tbody>
            </table>
          )}
          {item && <Annotator key={item.id} item={item} session={session} reviewer={reviewer}
                              onSave={(body) => guard("annotate", async () => { setSession(await api.evalAnnotate(session.id, item.id, body)); })} />}

          <h2>Generate evaluation report</h2>
          <div className="card">
            <fieldset>
              <legend>Report mode</legend>
              <label className="block"><input type="radio" name="mode" checked={mode === "diagnostic"} onChange={() => setMode("diagnostic")} /> <strong>Diagnostic</strong>
                {" "}— works now. Judge-based faithfulness, answer relevancy, context precision, citation validity, refusal outcomes and latency.
                Always <strong>FINAL: NO</strong>; no gold metric is reported.</label>
              <label className="block"><input type="radio" name="mode" checked={mode === "formal"} onChange={() => setMode("formal")} /> <strong>Formal</strong>
                {" "}— needs every question annotated. Adds context recall, citation precision/recall, location accuracy and refusal
                precision/recall/F1. <strong>FINAL: YES</strong> only if every integrity condition passes.</label>
            </fieldset>
            {mode === "formal" && (
              <ul>
                <li className={incomplete ? "warn" : "ok"}>{incomplete ? `${incomplete} of ${session.items.length} questions still need annotations: the report cannot be generated.` : "Every question is annotated."}</li>
                <li className={session.unreviewed ? "warn" : "ok"}>{session.unreviewed ? `${session.unreviewed} annotations are not human-reviewed: the report will be FINAL: NO.` : "Every annotation is human-reviewed."}</li>
                <li className="muted">Also required for FINAL: YES: real models, an independent judge, calibrated thresholds, a clean git commit. The report lists what failed.</li>
              </ul>
            )}
            <label className="block"><input type="checkbox" checked={personalization} onChange={(e) => setPersonalization(e.target.checked)} />
              {" "}Include the existing simulated-student (personalization) results. Nothing is rerun; if no saved result exists the report says “not included”.</label>
            <div className="row">
              <button className="primary" disabled={busy !== null || running || session.items.length === 0 || (mode === "formal" && !session.formal_ready)}
                      onClick={() => void guard("generate", async () => { await api.evalGenerate(session.id, mode, personalization); setSession(await api.evalSession(session.id)); await loadList(); })}>
                {running ? "A report is being generated…" : "Generate evaluation report"}</button>
              {!frozen && <span className="muted">Generating freezes the selected answers.</span>}
            </div>
            {session.reports.length === 0 ? <p className="muted">No reports yet.</p> : session.reports.map((r) => <ReportRow key={r.id} r={r} />)}
          </div>
        </>
      )}
    </section>
  );
}
