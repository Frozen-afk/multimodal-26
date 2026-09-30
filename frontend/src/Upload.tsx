import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type Course, type Source } from "./api";
import { progressPercent } from "./bbox";

const STATE_LABEL: Record<string, string> = {
  created: "Created", ingesting: "Ingesting", building_taxonomy: "Building taxonomy", filling_bank: "Filling question bank",
  ready: "Ready", updating: "Updating", failed: "Failed", archived: "Archived",
};

function SourceRow({ source, onRetry }: { source: Source; onRetry: (jobId: number) => void }) {
  const job = source.job;
  const pct = source.state === "ready" ? 100 : progressPercent(job?.progress ?? 0);
  return (
    <li className="source">
      <div className="row">
        <span className="name">{source.filename}</span>
        <span className={`badge ${source.state}`}>{source.state}</span>
      </div>
      <progress max={100} value={pct} aria-label={`${source.filename} ingestion progress`} />
      <span className="muted">{pct}%</span>
      {job?.status === "queued" && job.attempts > 0 && job.last_error && (
        <p className="muted">Retrying (attempt {job.attempts}/{job.max_attempts}): {job.last_error}</p>
      )}
      {job?.status === "dead" && (
        <p className="error" role="alert">
          Failed after {job.attempts} attempts: {job.last_error}{" "}
          <button onClick={() => onRetry(job.id)}>Retry</button>
        </p>
      )}
    </li>
  );
}

export function Upload({ courseId, onCourse }: { courseId: number | null; onCourse: (id: number) => void }) {
  const [course, setCourse] = useState<Course | null>(null);
  const [name, setName] = useState("My course");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    if (courseId == null) return;
    try { setCourse(await api.getCourse(courseId)); }
    catch (e) { setError((e as Error).message); }
  }, [courseId]);

  useEffect(() => {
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

  async function create() {
    setError(null);
    try { onCourse((await api.createCourse(name)).id); }
    catch (e) { setError((e as Error).message); }
  }

  if (courseId == null) {
    return (
      <section>
        <h1>Start a course</h1>
        <label>Course name <input value={name} onChange={(e) => setName(e.target.value)} /></label>
        <button onClick={create} disabled={!name.trim()}>Create course</button>
        {error && <p role="alert" className="error">{error}</p>}
      </section>
    );
  }
  return (
    <section>
      <h1>{course?.name ?? "Course"} {course && <span className={`badge ${course.state}`}>{STATE_LABEL[course.state]}</span>}</h1>
      <div
        className="drop" role="button" tabIndex={0} aria-label="Upload course material"
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); void send(e.dataTransfer.files); }}
      >
        {busy ? "Uploading…" : "Drop a PDF, PowerPoint deck or lecture video here, or click to choose one"}
        <input ref={input} type="file" accept=".pdf,.pptx,.mp4,.webm,.mkv,application/pdf,video/mp4,video/webm,video/x-matroska" hidden
               onChange={(e) => e.target.files && void send(e.target.files)} />
      </div>
      {error && <p role="alert" className="error">{error}</p>}
      {course?.taxonomy_warnings.map((w) => <p key={w} className="warn">{w}</p>)}
      <ul className="sources">
        {course?.sources.map((s) => (
          <SourceRow key={s.id} source={s} onRetry={(id) => void api.retryJob(id).then(refresh).catch((e) => setError(e.message))} />
        ))}
      </ul>
      {course && course.sources.length === 0 && <p className="muted">No sources yet.</p>}
    </section>
  );
}
