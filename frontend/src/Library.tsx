import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, type Course, type CourseSummary } from "./api";
import { progressPercent } from "./bbox";
import { courseHue, isPreparing, materialCount, STATE_LABEL } from "./courseLogic";
import { Icon } from "./Icon";
import { PageHeading } from "./PageHeading";

export function NewCourse({ onCreated, onCancel }: { onCreated: (id: number) => void; onCancel?: () => void }) {
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function create() {
    const clean = name.trim();
    if (!clean) return;
    setError(null); setBusy(true);
    try { onCreated((await api.createCourse(clean)).id); setName(""); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  return (
    <form onSubmit={(e) => { e.preventDefault(); void create(); }} className="new-course">
      <label className="field">
        <span>Course name</span>
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Signals and Systems" maxLength={200} required autoFocus />
      </label>
      <p className="hint">You add PDFs, slides or lecture videos on the next screen.</p>
      {error && <p role="alert" className="error">{error}</p>}
      <div className="form-actions">
        {onCancel && <button type="button" onClick={onCancel}>Cancel</button>}
        <button className="primary" disabled={!name.trim() || busy}>{busy ? "Creating…" : "Create course"}</button>
      </div>
    </form>
  );
}

/** A course's state in one short line: ready, preparing with a percentage, or what needs attention. */
export function CourseStatus({ course }: { course: Course }) {
  const pct = progressPercent(course.progress);
  if (isPreparing(course.state)) {
    return (
      <span className="status preparing" role="status">
        <span className="status-dot" />{STATE_LABEL[course.state]}, {pct}%
        <progress max={100} value={pct} aria-label={`${course.name} preparation`} />
      </span>
    );
  }
  return <span className={`status ${course.state}`}><span className="status-dot" />{STATE_LABEL[course.state]}</span>;
}

function Binder({ summary, course, last, onAsk }: {
  summary: CourseSummary; course: Course | undefined; last: boolean; onAsk: () => void;
}) {
  return (
    <li className="binder" style={{ "--hue": courseHue(summary.id) } as React.CSSProperties}>
      <span className="binder-spine" aria-hidden="true" />
      <div className="binder-body">
        {last && <span className="binder-tag">Last opened</span>}
        <h2><Link className="stretched" to={`/courses/${summary.id}`}>{summary.name}</Link></h2>
        <p className="binder-meta">{course ? materialCount(course.sources) : "…"}</p>
        {course && <CourseStatus course={course} />}
      </div>
      <div className="binder-actions">
        <button type="button" disabled={!course?.chat_ready} onClick={onAsk}
                title={course?.chat_ready ? undefined : "Available once one source is ready"}>
          <Icon name="doubt" size={16} /> Ask a doubt
        </button>
      </div>
    </li>
  );
}

const STEPS = [
  ["Create a course", "One per subject you are studying, like Thermodynamics or Linear Algebra."],
  ["Add your material", "Lecture PDFs, slide decks and recorded lectures. They are read in the background."],
  ["Ask doubts", "About one PDF, one page or the whole course. Every answer points back to the page it came from."],
] as const;

export function Library({ courses, courseId, error, notice, onCreated, onOpen, onRetry }: {
  courses: CourseSummary[] | null; courseId: number | null; error: string | null; notice: string | null;
  onCreated: (id: number) => void; onOpen: (id: number) => void; onRetry: () => void;
}) {
  const [details, setDetails] = useState<Map<number, Course>>(new Map());
  const dialog = useRef<HTMLDialogElement>(null);
  const navigate = useNavigate();
  const ids = courses?.map((c) => c.id).join(",") ?? "";
  const working = [...details.values()].some((c) => isPreparing(c.state));

  useEffect(() => {
    if (!ids) return;
    let live = true;
    const load = () => void Promise.all(ids.split(",").map((id) => api.getCourse(Number(id)).catch(() => null)))
      .then((rows) => { if (live) setDetails(new Map(rows.filter((c) => c != null).map((c) => [c.id, c]))); });
    load();
    const timer = window.setInterval(load, working ? 3000 : 15000);
    return () => { live = false; window.clearInterval(timer); };
  }, [ids, working]);

  const ask = (id: number) => { onOpen(id); navigate(`/chat?course=${id}`); };

  if (courses?.length === 0) {
    return (
      <section className="welcome">
        <PageHeading title="Start your first course">
          Put a subject’s lecture notes in one place, then ask doubts and get answers that cite your own material.
        </PageHeading>
        {notice && <p role="status" className="notice">{notice}</p>}
        <div className="welcome-grid">
          <ol className="steps">
            {STEPS.map(([title, body]) => <li key={title}><strong>{title}</strong><span>{body}</span></li>)}
          </ol>
          <div className="sheet"><NewCourse onCreated={onCreated} /></div>
        </div>
      </section>
    );
  }

  return (
    <section>
      <PageHeading title="My courses"
                   action={<button className="primary" onClick={() => dialog.current?.showModal()}><Icon name="plus" size={16} /> New course</button>}>
        Open a course to see its PDFs, read them, and ask doubts about one file or the whole course.
      </PageHeading>
      {notice && <p role="status" className="notice">{notice}</p>}
      {error && <p role="alert" className="error">Your courses could not be loaded: {error} <button onClick={onRetry}>Try again</button></p>}
      {!error && courses == null && <p className="hint" role="status">Loading your courses…</p>}
      {courses && courses.length > 0 && (
        <ul className="binders">
          {courses.map((c) => (
            <Binder key={c.id} summary={c} course={details.get(c.id)} last={c.id === courseId} onAsk={() => ask(c.id)} />
          ))}
          <li className="binder new">
            <button type="button" onClick={() => dialog.current?.showModal()}>
              <Icon name="plus" size={22} /><span>New course</span>
            </button>
          </li>
        </ul>
      )}
      <dialog ref={dialog} aria-labelledby="new-course-title">
        <h2 id="new-course-title">New course</h2>
        <NewCourse onCreated={(id) => { dialog.current?.close(); onCreated(id); }} onCancel={() => dialog.current?.close()} />
      </dialog>
    </section>
  );
}
