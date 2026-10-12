import { useCallback, useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { api } from "./api";
import { courseHue, groupMaterials, materialTitle } from "./courseLogic";
import { Icon } from "./Icon";
import { PdfPage } from "./PdfView";
import { useCourse } from "./useCourse";

const ZOOMS = [0.75, 1, 1.25, 1.5, 2];

/** Read one file of a course. Doubts about it go to the Ask a doubt page with this file chosen. */
export function Reader({ onOpen }: { onOpen: (id: number) => void }) {
  const params = useParams();
  const courseId = Number(params.id), sourceId = Number(params.sourceId);
  const { course, error } = useCourse(courseId);
  const [search] = useSearchParams();
  const [page, setPage] = useState(() => Math.max(1, Number(search.get("page")) || 1));   // ?page= from a Topics link
  const [pages, setPages] = useState(0);
  const [pageDraft, setPageDraft] = useState("1");
  const [zoom, setZoom] = useState(1);
  const onPages = useCallback((n: number) => setPages(n), []);

  useEffect(() => { if (Number.isFinite(courseId)) onOpen(courseId); }, [courseId, onOpen]);
  // A file opens at its ?page= (a link from the Topics page), else at page 1.
  useEffect(() => { setPage(Math.max(1, Number(search.get("page")) || 1)); setPages(0); }, [sourceId]);
  useEffect(() => { setPageDraft(String(page)); }, [page]);

  const go = useCallback((p: number) => setPage((cur) => Math.min(Math.max(1, p), pages || cur)), [pages]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [contenteditable]")) return;
      if (e.key === "ArrowRight" || e.key === "PageDown") go(page + 1);
      if (e.key === "ArrowLeft" || e.key === "PageUp") go(page - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go, page]);

  if (error) return <p role="alert" className="error">The course could not be loaded: {error}</p>;
  if (!course) return <p className="hint" role="status">Opening…</p>;
  const source = course.sources.find((s) => s.id === sourceId);
  if (!source) {
    return <div className="empty-state"><h2>This file is not in the course</h2><p>It may have been removed.</p>
      <Link className="button primary" to={`/courses/${courseId}`}>Back to {course.name}</Link></div>;
  }
  const others = groupMaterials(course.sources).groups.flatMap((g) => g.sources).filter((s) => s.state === "ready");   // course page order
  const index = others.findIndex((s) => s.id === sourceId);
  const isVideo = source.kind === "video";

  return (
    <section className="reader" style={{ "--hue": courseHue(course.id) } as React.CSSProperties}>
      <nav className="reader-crumbs" aria-label="Breadcrumb">
        <Link to="/">My courses</Link><span aria-hidden="true">/</span>
        <Link to={`/courses/${courseId}`}>{course.name}</Link><span aria-hidden="true">/</span>
        <span aria-current="page">{materialTitle(source.filename)}</span>
      </nav>
      <div className="reader-grid solo">
        <div className="reader-main">
          <header className="reader-bar">
            <h1>{materialTitle(source.filename)}</h1>
            {source.state === "ready" && course.chat_ready && (
              <Link className="button primary" to={`/chat?course=${courseId}&file=${sourceId}`}><Icon name="doubt" size={16} /> Ask a doubt</Link>
            )}
            {!isVideo && (
              <div className="reader-tools">
                <button type="button" className="icon-button" onClick={() => go(page - 1)} disabled={page <= 1} aria-label="Previous page"><Icon name="back" /></button>
                <form className="page-jump" onSubmit={(e) => { e.preventDefault(); go(Number(pageDraft) || page); }}>
                  <label className="sr-only" htmlFor="page-no">Page number</label>
                  <input id="page-no" inputMode="numeric" value={pageDraft} onChange={(e) => setPageDraft(e.target.value.replace(/\D/g, ""))}
                         onBlur={() => go(Number(pageDraft) || page)} />
                  <span>of {pages || "…"}</span>
                </form>
                <button type="button" className="icon-button" onClick={() => go(page + 1)} disabled={pages > 0 && page >= pages} aria-label="Next page"><Icon name="next" /></button>
                <span className="tool-gap" />
                <button type="button" className="icon-button" onClick={() => setZoom(ZOOMS[Math.max(0, ZOOMS.indexOf(zoom) - 1)])} disabled={zoom === ZOOMS[0]} aria-label="Zoom out"><Icon name="zoomOut" /></button>
                <span className="zoom" aria-live="polite">{Math.round(zoom * 100)}%</span>
                <button type="button" className="icon-button" onClick={() => setZoom(ZOOMS[Math.min(ZOOMS.length - 1, ZOOMS.indexOf(zoom) + 1)])} disabled={zoom === ZOOMS.at(-1)} aria-label="Zoom in"><Icon name="zoomIn" /></button>
              </div>
            )}
          </header>
          {source.state !== "ready" && <p className="notice">This file is still being processed. You can read it, but the tutor cannot answer from it yet.</p>}
          {isVideo
            ? <video className="reader-video" src={api.fileUrl(sourceId)} controls preload="metadata" aria-label={`Lecture video ${source.filename}`} />
            : <div className="reader-sheet"><PdfPage sourceId={sourceId} page={page} zoom={zoom} onPages={onPages} /></div>}
          {others.length > 1 && (
            <div className="reader-next">
              {index > 0 && <Link to={`/courses/${courseId}/read/${others[index - 1].id}`}><Icon name="back" size={16} /> {materialTitle(others[index - 1].filename)}</Link>}
              {index >= 0 && index < others.length - 1 && <Link className="to-next" to={`/courses/${courseId}/read/${others[index + 1].id}`}>{materialTitle(others[index + 1].filename)} <Icon name="next" size={16} /></Link>}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
