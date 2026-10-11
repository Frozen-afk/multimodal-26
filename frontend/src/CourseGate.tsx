import { useState, type ReactNode } from "react";
import { Link } from "react-router";
import { api, type Course } from "./api";
import { progressPercent } from "./bbox";
import { courseWait, materialTitle, type Need } from "./courseLogic";
import { Icon } from "./Icon";
import { NoCourse, PageHeading } from "./PageHeading";
import { useCourse } from "./useCourse";

/** In place of a course screen that cannot open yet: why, how far along, and the one action that helps (add material,
 *  retry a failed build, start a missing one). Every course screen uses it, so the same state reads the same everywhere. */
export function CoursePending({ course, need, what, onChanged }: { course: Course; need: Need; what: string; onChanged: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const wait = courseWait(course, need);
  if (wait.kind === "ready") return null;

  async function act(run: () => Promise<unknown>) {
    setBusy(true); setError(null);
    try { await run(); onChanged(); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  const opens = `${what} opens here by itself when it is ready; you can leave this page meanwhile.`;
  const courseLink = <Link className="button" to={`/courses/${course.id}`}>Open {course.name}</Link>;
  let title: string, body: ReactNode, pct: number | null = null, action: ReactNode = courseLink;
  switch (wait.kind) {
    case "empty":
      title = "This course has no material yet";
      body = `${what} works from the files in a course. Add lecture PDFs, slide decks or videos to ${course.name} to start.`;
      action = <Link className="button primary" to={`/courses/${course.id}`}><Icon name="upload" size={16} /> Add material</Link>;
      break;
    case "reading":
      title = "Reading your material";
      body = <>{wait.done} of {wait.total} file{wait.total === 1 ? "" : "s"} processed. {opens}
        {wait.failed.length > 0 && <> {wait.failed.length === 1 ? "One file" : `${wait.failed.length} files`} could not be
          processed ({wait.failed.map((s) => materialTitle(s.filename)).join(", ")}): retry or remove {wait.failed.length === 1 ? "it" : "them"} on the course page.</>}</>;
      pct = wait.total ? Math.round((wait.done / wait.total) * 100) : 0;
      break;
    case "building":
      title = need === "chat" ? "Preparing the tutor" : "Mapping the topics";
      body = need === "chat" ? `Your files are being indexed. ${opens}`
        : `The concepts in your files, and the order to learn them in, are being worked out. ${opens}`;
      pct = progressPercent(wait.progress);
      break;
    case "questions":
      title = "Writing practice questions";
      body = `Questions are being written and checked against your material. ${opens}`;
      pct = progressPercent(wait.progress);
      break;
    case "failed":
      title = wait.files.length > 0 && wait.jobId == null ? "Your files could not be processed" : "Preparation stopped";
      body = <>{wait.error ? <>The last attempt stopped with: <code>{wait.error}</code>. </> : null}
        {wait.files.length > 0 ? <>Problem files: {wait.files.map((s) => materialTitle(s.filename)).join(", ")}. Try them again or replace them on the course page.</>
          : "Your files and earlier answers are unaffected."}</>;
      if (wait.jobId != null || wait.files.length === 0) {
        const jobId = wait.jobId;
        action = <>
          <button type="button" className="primary" disabled={busy}
                  onClick={() => void act(() => (jobId != null ? api.retryJob(jobId) : api.rebuildTaxonomy(course.id)))}>
            {busy ? "Starting…" : "Try again"}
          </button>
          {courseLink}
        </>;
      }
      break;
    case "missing":
      title = "This course has no topic map yet";
      body = `Every file is processed, but no map has been built. ${what} needs it.`;
      action = <>
        <button type="button" className="primary" disabled={busy} onClick={() => void act(() => api.rebuildTaxonomy(course.id))}>
          <Icon name="map" size={16} /> {busy ? "Starting…" : "Build the map"}
        </button>
        {courseLink}
      </>;
      break;
  }
  return (
    <div className={`pending-card ${wait.kind}`} role="status">
      <span className="pending-icon" aria-hidden="true"><Icon name={wait.kind === "empty" ? "upload" : need === "chat" ? "doubt" : "map"} size={26} /></span>
      <h2>{title}</h2>
      <p>{body}</p>
      {pct != null && <div className="pending-progress"><progress max={100} value={pct} aria-label={`${title}, ${pct}%`} /><span>{pct}%</span></div>}
      {error && <p className="error" role="alert">{error}</p>}
      <div className="form-actions">{action}</div>
    </div>
  );
}

/** A course screen's body: loads the course and renders `children` only once it has what `need` asks for. The course
 *  is polled (fast while it is being prepared), so the screen opens by itself when preparation finishes. With `title`,
 *  the waiting states get that page heading (for screens whose heading is drawn by the children). */
export function CourseGate({ courseId, need, what, title, children }: {
  courseId: number; need: Need; what: string; title?: string; children: (course: Course, reload: () => Promise<void>) => ReactNode;
}) {
  const { course, error, gone, reload } = useCourse(courseId);
  const wait = (body: ReactNode) => (title ? <section><PageHeading title={title} />{body}</section> : <>{body}</>);
  if (gone) return wait(<div className="empty-state"><h2>This course no longer exists</h2><p>It may have been deleted.</p><Link className="button primary" to="/">Back to my courses</Link></div>);
  if (!course) return wait(error ? <p role="alert" className="error">The course could not be loaded: {error} <button type="button" onClick={() => void reload()}>Try again</button></p>
    : <p className="hint" role="status">Loading the course…</p>);
  if (courseWait(course, need).kind !== "ready") return wait(<CoursePending course={course} need={need} what={what} onChanged={() => void reload()} />);
  return <>{children(course, reload)}</>;
}

/** A whole course screen behind the gate: "open a course first" without one, the waiting states until it is ready. */
export function Gated({ courseId, need, title, what, children }: { courseId: number | null; need: Need; title: string; what: string; children: ReactNode }) {
  if (courseId === null) return <NoCourse what={what} />;
  return <CourseGate key={courseId} courseId={courseId} need={need} what={what} title={title}>{() => children}</CourseGate>;
}
