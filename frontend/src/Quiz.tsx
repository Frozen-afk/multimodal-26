import { useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router";
import { api, type AssessmentOut, type Citation, type Course, type Graded, type QType, type Question, type Taxonomy } from "./api";
import { CitationPanel } from "./CitationPanel";
import { CoursePending } from "./CourseGate";
import { NoCourse, PageHeading } from "./PageHeading";
import { QuestionCard } from "./QuestionCard";
import { buildScope, type ScopeMode, toggle, typeMix } from "./quizLogic";

type Kind = "diagnostic" | "quiz" | "exam";
const KIND_HELP: Record<Kind, string> = {
  diagnostic: "A new student's first check: starts at the basics and adapts to your answers (up to 10 questions).",
  quiz: "Questions picked for what you know least and are due to review, with prerequisite checks.",
  exam: "Fixed coverage of every topic in proportion, mixed question types.",
};

export function Quiz({ courseId, studentId }: { courseId: number | null; studentId: number | null }) {
  const nav = useNavigate();
  const started = (useLocation().state as { assessment?: AssessmentOut } | null)?.assessment ?? null;
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [course, setCourse] = useState<Course | null>(null);
  const [kind, setKind] = useState<Kind>("quiz");
  const [mode, setMode] = useState<ScopeMode>("course");
  const [ids, setIds] = useState<number[]>([]);
  const [n, setN] = useState(5);
  const [types, setTypes] = useState<Record<QType, boolean>>({ mcq: true, short: true, numeric: true });
  const [run, setRun] = useState<AssessmentOut | null>(started);
  const [current, setCurrent] = useState<Question | null>(started?.questions[0] ?? null);
  const [queue, setQueue] = useState<Question[]>(started?.questions.slice(1) ?? []);
  const [done, setDone] = useState(false);
  const [graded, setGraded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState<Citation | null>(null);
  const [count, setCount] = useState(started ? 1 : 0);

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

  if (courseId == null) return <NoCourse what="Practice" />;
  if (studentId == null) return <p className="hint" role="status">Preparing your practice profile…</p>;

  async function begin() {
    if (courseId == null || studentId == null) return;
    setBusy(true); setError(null);
    try {
      const a = await api.createAssessment({ student_id: studentId, course_id: courseId, kind, scope: buildScope(mode, ids), n, types: kind === "diagnostic" ? undefined : typeMix(types) });
      setRun(a); setCurrent(a.questions[0] ?? null); setQueue(a.questions.slice(1)); setDone(false); setGraded(false); setCount(1);
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  function onGraded(g: Graded) {
    setGraded(true);
    if (g.assessment_done) setDone(true);
    if (g.next_question) setQueue([g.next_question]);   // adaptive diagnostic: the server picks the next one
  }

  function next() {
    if (queue.length === 0) return;
    setCurrent(queue[0]); setQueue(queue.slice(1)); setGraded(false); setCount((c) => c + 1);
  }

  const concepts = tax?.concepts.filter((c) => c.kind === "concept") ?? [];
  const topics = tax?.concepts.filter((c) => c.kind === "topic") ?? [];
  const options = mode === "topics" ? topics : mode === "concepts" ? concepts : [];

  if (run) {
    return (
      <div className={`chat ${open ? "with-panel" : ""}`}>
        <section>
          <h1 className="run-title">{run.kind === "diagnostic" ? "Diagnostic" : run.kind === "exam" ? "Exam" : "Quiz"}</h1>
          {current && <p className="muted" aria-live="polite">Question {count}{run.kind === "diagnostic" ? "" : ` of ${run.questions.length}`}</p>}
          {current && !done && <QuestionCard key={current.attempt_id} q={current} onGraded={onGraded} onOpen={setOpen} />}
          {current && done && <QuestionCard key={current.attempt_id} q={current} onOpen={setOpen} />}
          <div className="row">
            {graded && !done && queue.length > 0 && <button onClick={next}>Next question</button>}
            {graded && !done && queue.length === 0 && run.kind !== "diagnostic" && <p className="muted">Answer to continue.</p>}
            {(done || (graded && queue.length === 0 && run.kind !== "diagnostic")) && (
              <button onClick={() => nav(`/report/${run.id}`)}>See the report</button>
            )}
            <button onClick={() => { setRun(null); setCurrent(null); }}>New quiz</button>
          </div>
        </section>
        {open && <CitationPanel citation={open} courseId={courseId} onClose={() => setOpen(null)} />}
      </div>
    );
  }

  const ready = course?.practice_ready ?? false;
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
        {kind !== "diagnostic" && (
          <>
            <fieldset>
              <legend>Scope</legend>
              {(["course", "topics", "concepts", "sources"] as ScopeMode[]).map((m) => (
                <label key={m} className="option"><input type="radio" name="scope" checked={mode === m} onChange={() => { setMode(m); setIds([]); }} /> {m === "course" ? "Whole course" : m === "topics" ? "Chosen topics" : m === "concepts" ? "Chosen concepts" : "Chosen files"}</label>
              ))}
              {mode !== "course" && (
                <ul className="pick">
                  {(mode === "sources" ? (course?.sources ?? []).filter((s) => s.state === "ready")
                    .map((s) => ({ id: s.id, name: s.filename })) : options).map((o) => (
                    <li key={o.id}><label><input type="checkbox" checked={ids.includes(o.id)} onChange={() => setIds(toggle(ids, o.id))} /> {o.name}</label></li>
                  ))}
                </ul>
              )}
            </fieldset>
            <fieldset>
              <legend>Question types</legend>
              {(["mcq", "short", "numeric"] as QType[]).map((t) => (
                <label key={t} className="option"><input type="checkbox" checked={types[t]} onChange={() => setTypes({ ...types, [t]: !types[t] })} /> {t === "mcq" ? "multiple choice" : t === "short" ? "short answer" : "numeric"}</label>
              ))}
            </fieldset>
          </>
        )}
        <label>Questions <input type="number" min={1} max={kind === "diagnostic" ? 10 : 30} value={n} onChange={(e) => setN(Number(e.target.value))} /></label>
        <div><button disabled={busy || !ready}>{busy ? "Choosing questions…" : "Start practice"}</button></div>
        {error && <p role="alert" className="error">{error}</p>}
      </form>
      <div className="practice-aside">
        <h2>Not sure where to start?</h2>
        <p>Take the diagnostic first. It starts with the basics and adapts to your answers, so later quizzes know what to focus on.</p>
        <p>After each quiz, the report shows your weak concepts and what to study next.</p>
      </div>
      </div>
      </>}
    </section>
  );
}
