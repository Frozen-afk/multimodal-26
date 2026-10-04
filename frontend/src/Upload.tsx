import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type Course, type CourseSummary, type Source } from "./api";
import { isCourseGone } from "./courseLogic";
import { progressPercent } from "./bbox";
import { PageHeading } from "./PageHeading";

const STATE_LABEL: Record<string, string> = {
  created: "Created", ingesting: "Ingesting", building_taxonomy: "Building taxonomy", filling_bank: "Filling question bank",
  ready: "Ready", updating: "Updating", failed: "Failed", archived: "Archived",
};

function SourceRow({ source, onRetry }: { source: Source; onRetry: (jobId: number) => void }) {
  const job = source.job;
  const pct = source.state === "ready" ? 100 : progressPercent(job?.progress ?? 0);
  return (
    <li className="source">
      <span className="source-icon">{source.kind.toUpperCase()}</span>
      <div className="source-body">
      <strong>{source.filename}</strong>
      <progress max={100} value={pct} aria-label={`${source.filename} ingestion progress`} />
      <p className="muted">{pct}%</p>
      {job?.status === "queued" && job.attempts > 0 && job.last_error && (
        <p className="muted">Retrying (attempt {job.attempts}/{job.max_attempts}): {job.last_error}</p>
      )}
      {job?.status === "dead" && (
        <p className="error" role="alert">
          Failed after {job.attempts} attempts: {job.last_error}{" "}
          <button onClick={() => onRetry(job.id)}>Retry</button>
        </p>
      )}
      </div>
      <span className={`badge ${source.state}`}>{source.state}</span>
    </li>
  );
}

function NewCourse({ onCreated }: { onCreated: (id: number) => void }) {
  const [name, setName] = useState("My course");
  const [error, setError] = useState<string | null>(null);
  async function create() {
    setError(null);
    try { onCreated((await api.createCourse(name)).id); }
    catch (e) { setError((e as Error).message); }
  }
  return (
    <form onSubmit={(e) => { e.preventDefault(); void create(); }}>
      <label>Course name <input value={name} onChange={(e) => setName(e.target.value)} /></label>
      <button disabled={!name.trim()}>Create course</button>
      {error && <p role="alert" className="error">{error}</p>}
    </form>
  );
}

export function Upload({ courseId, courses, error: listError, notice, onCourse, onGone, onRetry }: {
  courseId: number | null; courses: CourseSummary[] | null; error: string | null; notice: string | null;
  onCourse: (id: number) => void; onGone: () => void; onRetry: () => void;
}) {
  const [course, setCourse] = useState<Course | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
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
    setCourse(null); setError(null);   // a switched course must not show the previous one
    void refresh();
    const t = setInterval(() => void refresh(), 2000);   // SPEC §11.2: poll every 2 s
    return () => clearInterval(t);
  }, [refresh]);

  async function send(files: FileList | File[]) {
    if (courseId == null) return;
    setError(null); setBusy(true);
    try {
      for (const f of Array.from(files)) await api.upload(courseId, f);
      await refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally { setBusy(false); }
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
        <div><span>{course?.sources.length ?? 0}</span><p>Course sources</p></div>
        <div><span>{course?.sources.filter((s) => s.state === "ready").length ?? 0}</span><p>Ready to study</p></div>
        <div><span>{course ? STATE_LABEL[course.state] : "…"}</span><p>Course status</p></div>
      </div>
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
      <ul className="sources">
        {course?.sources.map((s) => (
          <SourceRow key={s.id} source={s} onRetry={(id) => void api.retryJob(id).then(refresh).catch((e) => setError(e.message))} />
        ))}
      </ul>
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
