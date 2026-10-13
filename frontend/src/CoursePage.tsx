import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { Link, useParams } from "react-router";
import { api, ApiError, type Course, type Source } from "./api";
import { progressPercent } from "./bbox";
import { chatKey, chatStore } from "./chatStore";
import { canManageSources, courseHue, doubtsBySource, groupMaterials, KIND_LABEL, materialTitle } from "./courseLogic";
import { Icon } from "./Icon";
import { CourseStatus } from "./Library";
import { PdfThumb } from "./PdfView";
import { useCourse } from "./useCourse";

const ACCEPT = ".pdf,.pptx,.mp4,.webm,.mkv,application/pdf,video/mp4,video/webm,video/x-matroska";

/** Where a file is in processing, in one line. */
function sourceStatus(s: Source, courseProgress: number): string {
  const job = s.job;
  if (s.state === "ready") return "Ready to read and ask about";
  if (s.state === "failed" || job?.status === "dead") return `Could not be processed${job?.last_error ? `: ${job.last_error}` : ""}`;
  if (job?.status === "queued" && job.attempts > 0) return `Trying again (attempt ${job.attempts} of ${job.max_attempts})`;
  if (s.state === "queued") return "Waiting to be processed";
  return `Processing, ${progressPercent(job?.progress ?? courseProgress)}%`;
}

function Material({ s, course, doubts, canManage, busy, onRemove, onRetry }: {
  s: Source; course: Course; doubts: number; canManage: boolean; busy: boolean;
  onRemove: () => void; onRetry: (jobId: number) => void;
}) {
  const ready = s.state === "ready";
  const working = s.state === "queued" || s.state === "processing";
  // Only PDFs can be removed by the server; a queued one can go at any time, others once the course is idle.
  const removable = s.kind === "pdf" && (s.state === "queued" ? !busy : canManage && (ready || s.state === "failed"));
  return (
    <li className={`material ${s.state}`}>
      <div className="material-thumb">
        {ready && s.kind !== "video" ? <PdfThumb sourceId={s.id} /> : <span className="kind-chip">{KIND_LABEL[s.kind].short}</span>}
      </div>
      <div className="material-body">
        {ready ? <Link className="material-title stretched" to={`/courses/${course.id}/read/${s.id}`}>{materialTitle(s.filename)}</Link>
          : <span className="material-title">{materialTitle(s.filename)}</span>}
        <span className={`material-status ${s.state}`}>
          {sourceStatus(s, course.progress)}
          {ready && doubts > 0 && <>, {doubts} doubt{doubts === 1 ? "" : "s"} asked</>}
        </span>
        {working && <progress max={100} value={progressPercent((s.job?.progress ?? 0))} aria-label={`${s.filename} processing`} />}
      </div>
      <div className="material-actions">
        {s.job?.status === "dead" && <button type="button" onClick={() => onRetry(s.job!.id)}>Try again</button>}
        {ready && <Link className="button" to={`/courses/${course.id}/read/${s.id}`}><Icon name="read" size={16} /> Read</Link>}
        {ready && <Link className="button" to={`/chat?course=${course.id}&file=${s.id}`}><Icon name="doubt" size={16} /> Ask a doubt</Link>}
        {removable && (
          <button type="button" className="icon-button quiet" onClick={onRemove} aria-label={`Remove ${s.filename}`} title="Remove from course">
            <Icon name="close" size={16} />
          </button>
        )}
      </div>
    </li>
  );
}

export function CoursePage({ userId, onOpen, onRenamed, onDeleted, onGone, onUpdated }: {
  userId: number; onOpen: (id: number) => void; onRenamed: () => void; onDeleted: () => void; onGone: () => void;
  onUpdated?: (course: Course) => void;
}) {
  const courseId = Number(useParams().id);
  const { course, setCourse, error: loadError, gone, reload } = useCourse(courseId);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [filter, setFilter] = useState("");
  const [confirmRemove, setConfirmRemove] = useState<Source | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const confirmDelete = useRef<HTMLDialogElement>(null);
  const removeDialog = useRef<HTMLDialogElement>(null);
  const conv = useSyncExternalStore(chatStore.subscribe, () => chatStore.get(chatKey(userId, courseId)));
  const doubts = useMemo(() => doubtsBySource(conv.turns), [conv.turns]);

  useEffect(() => { if (Number.isFinite(courseId)) onOpen(courseId); }, [courseId, onOpen]);   // the course worked on next
  useEffect(() => { if (gone) onGone(); }, [gone, onGone]);
  useEffect(() => { if (course) onUpdated?.(course); }, [course, onUpdated]);
  useEffect(() => { if (confirmRemove) removeDialog.current?.showModal(); }, [confirmRemove]);
  useEffect(() => { if (Number.isFinite(courseId)) void chatStore.load(chatKey(userId, courseId), courseId); }, [userId, courseId]);   // doubt counts per file

  if (gone) return <div className="empty-state"><h2>This course no longer exists</h2><p>It may have been deleted.</p><Link className="button primary" to="/">Back to my courses</Link></div>;
  if (!course) return loadError ? <p role="alert" className="error">The course could not be loaded: {loadError} <button onClick={() => void reload()}>Try again</button></p>
    : <p className="hint" role="status">Opening the course…</p>;

  const manage = !busy && canManageSources(course);
  const { groups, removed } = groupMaterials(course.sources);
  const needle = filter.trim().toLowerCase();
  const shown = groups.map((g) => ({ ...g, sources: g.sources.filter((s) => !needle || s.filename.toLowerCase().includes(needle)) }))
    .filter((g) => g.sources.length > 0);
  const total = groups.reduce((n, g) => n + g.sources.length, 0);

  async function send(files: FileList | File[]) {
    setError(null); setBusy(true);
    try {
      for (const f of Array.from(files)) { setUploading(f.name); await api.upload(courseId, f); }
      if (input.current) input.current.value = "";
      await reload();
    } catch (e) { setError(e instanceof ApiError ? e.message : String(e)); }
    finally { setBusy(false); setUploading(null); }
  }

  async function change(source: Source, action: "remove" | "restore") {
    setError(null); setBusy(true);
    try { setCourse(action === "remove" ? await api.removeSource(courseId, source.id) : await api.restoreSource(courseId, source.id)); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  async function rename() {
    if (!draft.trim()) return;
    setError(null); setBusy(true);
    try { setCourse(await api.renameCourse(courseId, draft.trim())); setEditing(false); onRenamed(); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  async function remove() {
    setError(null); setBusy(true);
    try { await api.deleteCourse(courseId); confirmDelete.current?.close(); onDeleted(); }
    catch (e) { setError((e as Error).message); setBusy(false); }
  }

  const pick = () => input.current?.click();

  return (
    <section className="course-page" style={{ "--hue": courseHue(course.id) } as React.CSSProperties}>
      <Link className="back" to="/"><Icon name="back" size={16} /> My courses</Link>
      <header className="course-head">
        <span className="course-spine" aria-hidden="true" />
        <div className="course-title">
          {editing ? (
            <form className="rename" onSubmit={(e) => { e.preventDefault(); void rename(); }}>
              <label className="sr-only" htmlFor="course-name">Course name</label>
              <input id="course-name" value={draft} onChange={(e) => setDraft(e.target.value)} maxLength={200} required autoFocus
                     onKeyDown={(e) => e.key === "Escape" && setEditing(false)} />
              <button className="primary" disabled={busy || !draft.trim()}>Save</button>
              <button type="button" onClick={() => setEditing(false)}>Cancel</button>
            </form>
          ) : <h1>{course.name}</h1>}
          <div className="course-facts">
            <CourseStatus course={course} />
            {course.state !== "created" && <>
              <span className={course.chat_ready ? "fact on" : "fact"}>Tutor {course.chat_ready ? "ready" : "preparing"}</span>
              <span className={course.practice_ready ? "fact on" : "fact"}>Practice {course.practice_ready ? "ready" : "preparing"}</span>
              <span className={course.map_ready ? "fact on" : "fact"}>Course map {course.map_ready ? "ready" : "preparing"}</span>
              {course.bank && <span className={course.bank.starter_ready ? "fact on" : "fact"} role="status">
                {course.bank.starter_ready ? "Starter bank ready" : "Starter bank preparing"}
                {course.bank.generating && course.bank.starter_ready ? ", additional questions generating" : ""}
              </span>}
            </>}
          </div>
        </div>
        {!editing && (
          <div className="course-actions">
            <button type="button" onClick={() => { setDraft(course.name); setEditing(true); }}><Icon name="review" size={16} /> Rename</button>
            <button type="button" className="danger" onClick={() => confirmDelete.current?.showModal()}><Icon name="trash" size={16} /> Delete course</button>
          </div>
        )}
      </header>

      {error && <p role="alert" className="error">{error}</p>}
      {course.taxonomy_warnings.length > 0 && (
        <details className="notice"><summary>{course.taxonomy_warnings.length} note{course.taxonomy_warnings.length === 1 ? "" : "s"} about the topic map</summary>
          <ul>{course.taxonomy_warnings.map((w) => <li key={w}>{w}</li>)}</ul></details>
      )}

      <div className="course-grid">
        <div className={`materials${dragging ? " dragging" : ""}`}
             onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
             onDrop={(e) => { e.preventDefault(); setDragging(false); void send(e.dataTransfer.files); }}>
          <div className="materials-head">
            <h2>Course material <span className="count">{total}</span></h2>
            {total > 5 && (
              <label className="search">
                <Icon name="search" size={16} />
                <span className="sr-only">Find a file</span>
                <input type="search" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Find a file" />
              </label>
            )}
            <button type="button" className="primary" onClick={pick} disabled={busy}><Icon name="upload" size={16} /> Add material</button>
            <input ref={input} type="file" multiple accept={ACCEPT} hidden onChange={(e) => e.target.files && void send(e.target.files)} />
          </div>
          {uploading && <p className="hint" role="status">Uploading {uploading}…</p>}

          {total === 0 ? (
            <button type="button" className="dropzone" onClick={pick} disabled={busy}>
              <Icon name="upload" size={28} />
              <strong>Add the first file for this course</strong>
              <span>Drop PDFs, PowerPoint decks or lecture videos here, or choose them from your computer.</span>
            </button>
          ) : shown.length === 0 ? <p className="hint">No file name contains “{filter}”.</p> : shown.map((g) => (
            <section key={g.kind} className="material-group" aria-label={g.label}>
              <h3>{g.label} <span className="count">{g.sources.length}</span></h3>
              <ul>
                {g.sources.map((s) => (
                  <Material key={s.id} s={s} course={course} doubts={doubts.get(s.id) ?? 0} canManage={manage} busy={busy}
                            onRemove={() => setConfirmRemove(s)}
                            onRetry={(id) => void api.retryJob(id).then(reload).catch((e: Error) => setError(e.message))} />
                ))}
              </ul>
            </section>
          ))}
          {total > 0 && <p className="drop-hint">Drop more files anywhere on this list to add them. Processing runs in the background.</p>}

          {removed.length > 0 && (
            <details className="removed">
              <summary>Removed from the course ({removed.length})</summary>
              <p className="hint">Not used for new answers or practice. Earlier answers still link to them.</p>
              <ul>{removed.map((s) => (
                <li key={s.id}>
                  <span>{materialTitle(s.filename)}</span>
                  <button type="button" disabled={!manage} onClick={() => void change(s, "restore")}>Restore</button>
                </li>
              ))}</ul>
            </details>
          )}
        </div>

        <aside className="course-side">
          <nav className="study-links" aria-label="Study this course">
            <Link to={`/chat?course=${course.id}`} className={course.chat_ready ? undefined : "off"}><Icon name="doubt" /><span><strong>Ask a doubt</strong>{course.chat_ready ? "About the whole course or one file" : "Opens once a file is processed"}</span></Link>
            <Link to="/quiz" className={course.practice_ready ? undefined : "off"}><Icon name="practice" /><span><strong>Practice</strong>Quizzes picked for what you know least</span></Link>
            <Link to="/flashcards" className={course.practice_ready ? undefined : "off"}><Icon name="cards" /><span><strong>Flashcards</strong>Quick recall from checked questions</span></Link>
            <Link to="/dashboard" className={course.map_ready ? undefined : "off"}><Icon name="progress" /><span><strong>Progress</strong>Mastery by topic and what to revise</span></Link>
            <Link to="/map" className={course.map_ready ? undefined : "off"}><Icon name="map" /><span><strong>Course map</strong>Topics and what to learn first</span></Link>
          </nav>
        </aside>
      </div>

      <dialog ref={confirmDelete} aria-labelledby="delete-title">
        <h2 id="delete-title">Delete {course.name}?</h2>
        <p>This deletes the course, all {total} of its files, your conversation with the tutor and your practice history for it. It cannot be undone.</p>
        <div className="form-actions">
          <button type="button" onClick={() => confirmDelete.current?.close()}>Keep course</button>
          <button type="button" className="danger solid" disabled={busy} onClick={() => void remove()}>{busy ? "Deleting…" : "Delete course"}</button>
        </div>
      </dialog>
      <dialog ref={removeDialog} aria-labelledby="remove-title" onClose={() => setConfirmRemove(null)}>
        <h2 id="remove-title">Remove {confirmRemove ? materialTitle(confirmRemove.filename) : "file"}?</h2>
        <p>New answers and practice will stop using it. Earlier answers keep their links, and you can restore it later.</p>
        <div className="form-actions">
          <button type="button" onClick={() => removeDialog.current?.close()}>Keep file</button>
          <button type="button" className="danger solid" onClick={() => { const s = confirmRemove; removeDialog.current?.close(); if (s) void change(s, "remove"); }}>Remove file</button>
        </div>
      </dialog>
    </section>
  );
}
