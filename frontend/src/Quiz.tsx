import { useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router";
import { api, type AskType, type AssessmentOut, type AssessmentSummary, type Citation, type Course, type Graded, type QuestionCounts, type Taxonomy } from "./api";
import { CitationPanel } from "./CitationPanel";
import { CoursePending } from "./CourseGate";
import { KIND_LABEL, materialTitle } from "./courseLogic";
import { NoCourse, PageHeading } from "./PageHeading";
import { QuestionCard } from "./QuestionCard";
import {
  ASK_TYPES, buildScope, COUNT_CHOICES, describeCounts, expectedTotal, KIND_TITLE, mergeQuestions, missingNote, readyShare,
  type ScopeMode, summaryStatus, summaryTypes, toggle, totalCount, TYPE_INFO,
} from "./quizLogic";

type Kind = "diagnostic" | "quiz" | "exam";
const KIND_HELP: Record<Kind, string> = {
  diagnostic: "A new student's first check: starts at the basics and adapts to your answers (up to 10 questions).",
  quiz: "Questions picked for what you know least and are due to review.",
  exam: "Fixed coverage of every topic in proportion, mixed question types.",
};
const SCOPE_LABEL: Record<ScopeMode, string> = {
  sources: "Chosen files", course: "Whole course", topics: "Chosen topics", concepts: "Chosen concepts",
};
const POLL_MS = 2000;

export function Quiz({ courseId, studentId }: { courseId: number | null; studentId: number | null }) {
  const nav = useNavigate();
  const started = (useLocation().state as { assessment?: AssessmentOut } | null)?.assessment ?? null;
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [course, setCourse] = useState<Course | null>(null);
  const [kind, setKind] = useState<Kind>("quiz");
  const [mode, setMode] = useState<ScopeMode>("sources");
  const [ids, setIds] = useState<number[]>([]);
  const [n, setN] = useState(5);
  const [counts, setCounts] = useState<QuestionCounts>({ mcq: 4, msq: 2, numeric: 0 });
  const [run, setRun] = useState<AssessmentOut | null>(started);
  const [index, setIndex] = useState(0);              // the question shown: run.questions[index]
  const [done, setDone] = useState(false);
  const [graded, setGraded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState<Citation | null>(null);
  const [history, setHistory] = useState<AssessmentSummary[] | null>(null);

  useEffect(() => {
    if (courseId == null) return;
    let live = true;
    const refresh = () => {
      void api.getCourse(courseId).then((c) => { if (live) setCourse(c); }).catch(() => { if (live) setCourse(null); });
      void api.taxonomy(courseId).then((t) => { if (live) setTax(t); }).catch(() => { if (live) setTax(null); });
    };
    refresh();
    const timer = setInterval(refresh, 2000);
    return () => { live = false; clearInterval(timer); };
  }, [courseId]);

  // The student's past quizzes of this course, reloaded whenever they come back to the setup form.
  const inRun = run != null;
  useEffect(() => {
    if (courseId == null || inRun) return;
    let live = true;
    api.courseAssessments(courseId).then((h) => { if (live) setHistory(h); }).catch(() => { if (live) setHistory([]); });
    return () => { live = false; };
  }, [courseId, inRun]);

  // While questions are still being written for this run, poll for them; new ones join the end of the list.
  const writing = run?.generation?.status === "writing";
  const runId = run?.id ?? null;
  useEffect(() => {
    if (runId == null || !writing) return;
    let live = true;
    const poll = () => {
      api.getAssessment(runId).then((a) => {
        if (!live) return;
        setRun((prev) => prev && prev.id === a.id
          ? { ...prev, generation: a.generation, questions: mergeQuestions(prev.questions, a.questions) } : prev);
      }).catch(() => { /* a missed poll is retried on the next tick */ });
    };
    const timer = setInterval(poll, POLL_MS);
    return () => { live = false; clearInterval(timer); };
  }, [runId, writing]);

  if (courseId == null) return <NoCourse what="Practice" />;
  if (studentId == null) return <p className="hint" role="status">Preparing your practice profile…</p>;

  const total = totalCount(counts);
  async function begin() {
    if (courseId == null || studentId == null) return;
    setBusy(true); setError(null);
    try {
      const a = await api.createAssessment(kind === "diagnostic"
        ? { student_id: studentId, course_id: courseId, kind, scope: {}, n }
        : { student_id: studentId, course_id: courseId, kind, scope: buildScope(mode, ids), counts });
      setRun(a); setIndex(0); setDone(false); setGraded(false);
      window.scrollTo({ top: 0 });
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  /** Reopen a past quiz at its first unanswered question (answered ones keep their saved feedback). */
  async function resume(id: number) {
    setBusy(true); setError(null);
    try {
      const a = await api.getAssessment(id);
      const first = a.questions.findIndex((q) => !q.answered);
      setRun(a); setIndex(first === -1 ? Math.max(0, a.questions.length - 1) : first); setDone(false); setGraded(first === -1);
      window.scrollTo({ top: 0 });
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  function onGraded(g: Graded) {
    setGraded(true);
    if (g.assessment_done) setDone(true);
    const nextQ = g.next_question;        // adaptive diagnostic: the server picks the next one here
    if (nextQ) setRun((prev) => prev && { ...prev, questions: mergeQuestions(prev.questions, [nextQ]) });
  }

  function next() {
    setIndex((i) => i + 1); setGraded(false);
    window.scrollTo({ top: 0 });
  }

  const concepts = tax?.concepts.filter((c) => c.kind === "concept") ?? [];
  const topics = tax?.concepts.filter((c) => c.kind === "topic") ?? [];
  const files = (course?.sources ?? []).filter((s) => s.state === "ready");
  const options = mode === "sources"
    ? files.map((s) => ({ id: s.id, name: `${materialTitle(s.filename)} · ${KIND_LABEL[s.kind].short}` }))
    : mode === "topics" ? topics : mode === "concepts" ? concepts : [];

  if (run) {
    const gen = run.generation ?? null;
    const current = run.questions[index] ?? null;
    const hasNext = index + 1 < run.questions.length;
    const of = gen ? expectedTotal(gen) : run.questions.length;
    const note = gen ? missingNote(gen) : null;
    const finished = done || (graded && !hasNext && !writing && run.kind !== "diagnostic");
    const title = run.kind === "diagnostic" ? "Diagnostic" : run.kind === "exam" ? "Exam" : "Quiz";
    return (
      <div className={`chat ${open ? "with-panel" : ""}`}>
        <section>
          <h1 className="run-title">{title}</h1>
          {current && <p className="muted" aria-live="polite">Question {index + 1}{run.kind === "diagnostic" ? "" : ` of ${of}`}</p>}
          {gen && writing && <GenerationBar ready={totalCount(gen.ready)} of={of} share={readyShare(gen)} first={!current} />}
          {note && <p className={`gen-note ${gen?.status === "stopped" ? "error" : ""}`} role="status">{note}</p>}
          {!current && !writing && <p className="hint">No question could be prepared for this choice. Try other files or question types.</p>}
          {run.bank?.generating && !writing && <p className="muted" role="status">Additional questions are being written for this course.</p>}
          {current && !done && <QuestionCard key={current.attempt_id} q={current} onGraded={onGraded} onOpen={setOpen} />}
          {current && done && <QuestionCard key={current.attempt_id} q={current} onOpen={setOpen} />}
          <div className="row">
            {graded && !done && hasNext && <button className="primary" onClick={next}>Next question</button>}
            {graded && !done && !hasNext && writing && <p className="muted" role="status">The next question is being written and checked…</p>}
            {finished && <button className="primary" onClick={() => nav(`/report/${run.id}`)}>See the report</button>}
            <button onClick={() => { setRun(null); setIndex(0); }}>New quiz</button>
          </div>
        </section>
        {open && <CitationPanel citation={open} courseId={courseId} onClose={() => setOpen(null)} />}
      </div>
    );
  }

  const ready = course?.practice_ready ?? false;
  const noFiles = mode === "sources" && ids.length === 0;
  return (
    <section>
      <PageHeading title="Practice">
        Questions checked against your material, with feedback that points back to the page.
      </PageHeading>
      {!course ? <p className="hint" role="status">Loading the course…</p>
        : !ready ? <CoursePending course={course} need="practice" what="Practice" onChanged={() => void api.getCourse(courseId).then(setCourse)} /> : <>
      <div className="practice-layout">
      <form onSubmit={(e) => { e.preventDefault(); void begin(); }} className="stack sheet">
        <h2>Set your focus</h2>
        <fieldset>
          <legend>Type</legend>
          {(Object.keys(KIND_HELP) as Kind[]).map((k) => (
            <label key={k} className="option"><input type="radio" name="kind" checked={kind === k} onChange={() => setKind(k)} /> <strong>{k === "diagnostic" ? "Diagnostic" : k === "quiz" ? "Quiz" : "Exam"}</strong> <span className="muted">{KIND_HELP[k]}</span></label>
          ))}
        </fieldset>
        {kind !== "diagnostic" ? (
          <>
            <fieldset>
              <legend>Material</legend>
              {(["sources", "course", "topics", "concepts"] as ScopeMode[]).map((m) => (
                <label key={m} className="option"><input type="radio" name="scope" checked={mode === m} onChange={() => { setMode(m); setIds([]); }} /> {SCOPE_LABEL[m]}</label>
              ))}
              {mode !== "course" && (
                options.length === 0 ? <p className="hint">Nothing to choose yet.</p> : (
                  <ul className="pick">
                    {options.map((o) => (
                      <li key={o.id}><label><input type="checkbox" checked={ids.includes(o.id)} onChange={() => setIds(toggle(ids, o.id))} /> {o.name}</label></li>
                    ))}
                  </ul>
                )
              )}
              {noFiles && options.length > 0 && <p className="hint">Tick one or more files, or nothing for the whole course.</p>}
            </fieldset>
            <fieldset className="counts">
              <legend>Questions</legend>
              {ASK_TYPES.map((t) => <CountRow key={t} type={t} value={counts[t]} onChange={(v) => setCounts({ ...counts, [t]: v })} />)}
              <p className={`count-total ${total === 0 ? "error" : ""}`} aria-live="polite">
                {total === 0 ? "Pick at least one question." : <>Total <strong>{total}</strong> · {describeCounts(counts)}</>}
              </p>
            </fieldset>
          </>
        ) : (
          <label>Questions <input type="number" min={1} max={10} value={n} onChange={(e) => setN(Number(e.target.value))} /></label>
        )}
        <div><button disabled={busy || !ready || (kind !== "diagnostic" && total === 0)}>{busy ? "Preparing…" : "Start practice"}</button></div>
        {error && <p role="alert" className="error">{error}</p>}
      </form>
      <div className="practice-aside">
        <h2>How questions are made</h2>
        <p>Questions you have not seen yet start at once. The rest are written from your material and checked by a second
          model while you answer, so they appear one by one; only checked questions are shown.</p>
        <p><strong>SCQ</strong> has one right option, <strong>MCQ</strong> two or more (each right option you mark earns its share
          of the mark, but marking any wrong option scores 0), <strong>Numerical</strong> asks for a number from the formulas in your files.</p>
        <h2>Not sure where to start?</h2>
        <p>Take the diagnostic first. It starts with the basics and adapts to your answers, so later quizzes know what to focus on.</p>
      </div>
      </div>
      <PastQuizzes history={history} busy={busy} onResume={(id) => void resume(id)} onReport={(id) => nav(`/report/${id}`)} />
      </>}
    </section>
  );
}

function CountRow({ type, value, onChange }: { type: AskType; value: number; onChange: (v: number) => void }) {
  const id = `count-${type}`;
  const info = TYPE_INFO[type];
  return (
    <div className="count-row">
      <label htmlFor={id}><strong>{info.short}</strong> <span className="muted">{info.long}</span></label>
      <select id={id} value={value} onChange={(e) => onChange(Number(e.target.value))} aria-describedby={`${id}-hint`}>
        {COUNT_CHOICES.map((c) => <option key={c} value={c}>{c}</option>)}
      </select>
      <span id={`${id}-hint`} className="hint">{info.hint}</span>
    </div>
  );
}

function GenerationBar({ ready, of, share, first }: { ready: number; of: number; share: number; first: boolean }) {
  const pct = Math.round(share * 100);
  return (
    <div className="gen-bar" role="status">
      <div className="pending-progress">
        <progress max={100} value={pct} aria-label={`Questions ready: ${ready} of ${of}`} />
        <span>{ready} of {of} ready</span>
      </div>
      <p className="hint">{first ? "Writing and checking your first question against your material…"
        : "More questions are being written and checked; they appear here as they pass."}</p>
    </div>
  );
}

function PastQuizzes({ history, busy, onResume, onReport }: {
  history: AssessmentSummary[] | null; busy: boolean; onResume: (id: number) => void; onReport: (id: number) => void;
}) {
  return (
    <section className="history" aria-label="Past quizzes in this course">
      <h2>Past quizzes in this course</h2>
      {history == null ? <p className="hint" role="status">Loading your past quizzes…</p>
        : history.length === 0 ? <p className="hint">No quiz yet. The ones you take on this course are kept here, with their reports.</p> : (
        <ul>
          {history.map((a) => {
            const st = summaryStatus(a);
            return (
              <li key={a.id}>
                <div className="what">
                  <strong>{KIND_TITLE[a.kind]}</strong>
                  <span className="muted">{new Date(a.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</span>
                  <div>{summaryTypes(a)} <span className="muted">· {st.label}</span></div>
                </div>
                <div className="actions">
                  {st.canResume && <button type="button" className="primary" disabled={busy} onClick={() => onResume(a.id)}>Continue</button>}
                  {a.answered > 0 && <button type="button" onClick={() => onReport(a.id)}>Report</button>}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
