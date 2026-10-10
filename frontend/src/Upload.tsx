import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type Course, type CourseSummary, type Source } from "./api";
import { isCourseGone } from "./courseLogic";
import { progressPercent } from "./bbox";
import { PageHeading } from "./PageHeading";

const STATE_LABEL: Record<string, string> = {
  created: "Created", ingesting: "Ingesting", building_taxonomy: "Building taxonomy", filling_bank: "Filling question bank",
  ready: "Ready", updating: "Updating", failed: "Failed", archived: "Archived",
};

function SourceRow({ source, courseProgress, canManage, busy, onRetry, onRemove, onRestore }: {
  source: Source; courseProgress: number; canManage: boolean; busy: boolean; onRetry: (jobId: number) => void;
  onRemove: () => void; onRestore: () => void;
}) {
  const job = source.job;
  const pct = source.state === "retired" ? 0 : source.state === "ready"
    ? progressPercent(courseProgress) : progressPercent((job?.progress ?? 0) * 0.6);
  return (
    <li className="source">
      <span className="source-icon">{source.kind.toUpperCase()}</span>
      <div className="source-body">
      <strong>{source.filename}</strong>
      {source.state !== "retired" && <progress max={100} value={pct} aria-label={`${source.filename} course preparation progress`} />}
      <p className="muted">{source.state === "retired" ? "Removed from future study; past citations remain available"
        : `${pct}% of course preparation`}</p>
      {job?.status === "queued" && job.attempts === 0 && <p className="muted">Queued; processing will start after the current work unit.</p>}
      {job?.status === "queued" && job.attempts > 0 && job.last_error && (
        <p className="muted">Retrying (attempt {job.attempts}/{job.max_attempts}): {job.last_error}</p>
      )}
      {job?.status === "dead" && (
        <p className="error" role="alert">
          Failed after {job.attempts} attempts: {job.last_error}{" "}
          <button onClick={() => onRetry(job.id)}>Retry</button>
        </p>
      )}
      {source.kind === "pdf" && (source.state === "ready" || source.state === "failed" || source.state === "queued") && (
        <button type="button" disabled={source.state === "queued" ? busy : !canManage} onClick={onRemove}>Remove PDF</button>
      )}
      {source.kind === "pdf" && source.state === "retired" && (
        <button type="button" disabled={!canManage} onClick={onRestore}>Restore PDF</button>
      )}
      </div>
      <span className={`badge ${source.state}`}>{source.state}</span>
    </li>
  );
}

function NewCourse({ onCreated }: { onCreated: (id: number) => void }) {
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
    <form onSubmit={(e) => { e.preventDefault(); void create(); }} className="stack new-course">
      <label>Course name <input value={name} onChange={(e) => setName(e.target.value)}
        placeholder="e.g. Environmental Studies" maxLength={200} required autoFocus /></label>
      <p className="muted">Create a course, then add one or more PDFs. You can add more material later.</p>
      <button disabled={!name.trim() || busy}>{busy ? "Creating…" : "Create course"}</button>
      {error && <p role="alert" className="error">{error}</p>}
    </form>
  );
}

export function Upload({ courseId, courses, error: listError, notice, onCourse, onDeleted, onGone, onRetry }: {
  courseId: number | null; courses: CourseSummary[] | null; error: string | null; notice: string | null;
  onCourse: (id: number) => void; onDeleted: () => void; onGone: () => void; onRetry: () => void;
}) {
  const [course, setCourse] = useState<Course | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const hero = (action?: React.ReactNode) => (
    <PageHeading eyebrow="One place to begin" title={<>Your material.<br /><em>A clearer picture.</em></>} action={action}>
      Bring your lectures, slides and textbooks together. Build understanding you can trace back to the source.
    </PageHeading>
  );

  const refresh = useCallback(async () => {
    if (courseId == null) return;
    try { setCourse(await api.getCourse(courseId)); }
    catch (e) {
      if (isCourseGone(e)) { setCourse(null); onGone(); }   // deleted or database reset: App clears the id and says so
      else setError((e as Error).message);
    }
  }, [courseId, onGone]);

  useEffect(() => {
    setCourse(null); setError(null); setEditing(false);   // a switched course must not show the previous one
    void refresh();
    const t = setInterval(() => void refresh(), 2000);   // SPEC §11.2: poll every 2 s
    return () => clearInterval(t);
  }, [refresh]);

  async function send(files: FileList | File[]) {
    if (courseId == null) return;
    setError(null); setBusy(true);
    try {
      for (const f of Array.from(files)) await api.upload(courseId, f);
      if (input.current) input.current.value = "";
      await refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally { setBusy(false); }
  }

  async function changeSource(source: Source, action: "remove" | "restore") {
    if (courseId == null) return;
    setError(null); setBusy(true);
    try {
      const updated = action === "remove" ? await api.removeSource(courseId, source.id)
        : await api.restoreSource(courseId, source.id);
      setCourse(updated);
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  async function rename() {
    if (courseId == null || !draft.trim()) return;
    setError(null); setBusy(true);
    try { setCourse(await api.renameCourse(courseId, draft.trim())); setEditing(false); onRetry(); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  async function removeCourse() {
    if (courseId == null || !course) return;
    if (!window.confirm(`Delete “${course.name}” and all its course files and study history? This cannot be undone.`)) return;
    setError(null); setBusy(true);
    try { await api.deleteCourse(courseId); onDeleted(); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  if (courseId == null) {
    return (
      <section>
        {hero()}
        <h2>Start a course</h2>
        {notice && <p role="status" className="warn">{notice}</p>}
        {listError && <p role="alert" className="error">Could not load courses: {listError} <button onClick={onRetry}>Retry</button></p>}
        {!listError && courses == null && <p className="muted">Loading courses…</p>}
        {courses?.length === 0 && <p className="muted">No courses yet. Create one to start.</p>}
        {courses && courses.length > 0 && <p className="muted">Choose a course in the bar above, or create a new one.</p>}
        <NewCourse onCreated={onCourse} />
      </section>
    );
  }
  return (
    <section>
      {hero(<button className="primary" onClick={() => dialog.current?.showModal()}>+ New course</button>)}
      <div className="stats">
        <div><span>{course?.sources.filter((s) => s.state !== "retired").length ?? 0}</span><p>Active sources</p></div>
        <div><span>{course ? `${progressPercent(course.progress)}%` : "…"}</span><p>Course preparation</p></div>
        <div><span>{course ? STATE_LABEL[course.state] : "…"}</span><p>Course status</p></div>
      </div>
      {course && <div className="course-progress" role="status">
        <progress max={100} value={progressPercent(course.progress)} aria-label="Overall course preparation progress" />
        <span>{progressPercent(course.progress)}% · {course.progress < 1 && course.state === "ready"
          ? "Processing new material or filling questions" : STATE_LABEL[course.state]}</span>
        {course.jobs.filter((j) => j.status === "queued" || j.status === "running").map((j) =>
          <span key={j.id} className="muted">{j.kind.replaceAll("_", " ")}: {j.status}</span>)}
        <span className="muted">Tutor: {course.chat_ready ? "ready" : "preparing"} · Practice: {course.practice_ready ? "ready" : "preparing"} · Map: {course.map_ready ? "ready" : "preparing"}</span>
      </div>}
      <div
        className="drop" role="button" tabIndex={0} aria-label="Upload course material"
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); void send(e.dataTransfer.files); }}
      >
        <div className="upload-icon">↑</div>
        <h2>Add a new perspective</h2>
        <p className="muted">{busy ? "Uploading…" : "Drop a PDF, PowerPoint deck or lecture video here, or click to choose one"}</p>
        <p className="muted">Processing runs in the background. You can follow each source below.</p>
        <input ref={input} type="file" accept=".pdf,.pptx,.mp4,.webm,.mkv,application/pdf,video/mp4,video/webm,video/x-matroska" hidden
               onChange={(e) => e.target.files && void send(e.target.files)} />
      </div>
      {error && <p role="alert" className="error">{error}</p>}
      {course?.taxonomy_warnings.map((w) => <p key={w} className="warn">{w}</p>)}
      <div className="section-heading"><h2>In your library</h2><span>{course?.name}</span></div>
      {course && <div className="course-manager">
        {editing ? <form onSubmit={(e) => { e.preventDefault(); void rename(); }}>
          <label>Course name <input value={draft} onChange={(e) => setDraft(e.target.value)} maxLength={200} required /></label>
          <button disabled={busy || !draft.trim()}>Save name</button>
          <button type="button" onClick={() => setEditing(false)}>Cancel</button>
        </form> : <button type="button" onClick={() => { setDraft(course.name); setEditing(true); }}>Rename course</button>}
        <button type="button" className="danger" disabled={busy} onClick={() => void removeCourse()}>Delete course</button>
      </div>}
      <ul className="sources">
        {course?.sources.map((s) => (
          <SourceRow key={s.id} source={s} courseProgress={course.progress} busy={busy}
            canManage={!busy && (course.state === "ready" || course.state === "created" || course.state === "failed") &&
              !course.jobs.some((j) => j.status === "queued" || j.status === "running") &&
              !course.sources.some((other) => other.state === "queued" || other.state === "processing")}
            onRetry={(id) => void api.retryJob(id).then(refresh).catch((e) => setError(e.message))}
            onRemove={() => void changeSource(s, "remove")} onRestore={() => void changeSource(s, "restore")} />
        ))}
      </ul>
      {course && course.sources.some((s) => s.kind === "pdf") &&
        course.state !== "ready" && course.state !== "created" && course.state !== "failed" &&
        <p className="muted">Queued PDFs can be removed now. Processing PDFs can be removed once they finish.</p>}
      {course && course.sources.length === 0 && <p className="muted">No sources yet.</p>}
      <dialog ref={dialog}>
        <div className="eyebrow">A new chapter</div>
        <h2>Create a course</h2>
        <NewCourse onCreated={(id) => { dialog.current?.close(); onCourse(id); }} />
        <p><button onClick={() => dialog.current?.close()}>Cancel</button></p>
      </dialog>
    </section>
  );
}
