import * as pdfjs from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { type PointerEvent, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { bboxToRect, dragToBbox, fitScale } from "./bbox";

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;

interface Props {
  sourceId: number; page: number; bbox: number[] | null;
  onRegion?: (bbox: number[]) => void;   // a reviewer drags a rectangle on the page (PDF points)
  onPages?: (count: number) => void;
}

/** One PDF page rendered with PDF.js and the cited region highlighted. With `onRegion` a region can be drawn. */
export function PdfView({ sourceId, page, bbox, onRegion, onPages }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const mark = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(1);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState<{ ax: number; ay: number; bx: number; by: number } | null>(null);
  const at = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - box.left, y: e.clientY - box.top };
  };

  useEffect(() => {
    let cancelled = false;
    let task: pdfjs.RenderTask | null = null;
    const loading = pdfjs.getDocument({ url: api.fileUrl(sourceId) });
    setError(null);
    (async () => {
      try {
        const doc = await loading.promise;
        onPages?.(doc.numPages);
        const pg = await doc.getPage(page);
        if (cancelled || !canvas.current || !wrap.current) return;
        const s = fitScale(pg.getViewport({ scale: 1 }).width, wrap.current.clientWidth);
        const viewport = pg.getViewport({ scale: s });
        const c = canvas.current;
        const ratio = window.devicePixelRatio || 1;
        c.width = Math.floor(viewport.width * ratio);
        c.height = Math.floor(viewport.height * ratio);
        c.style.width = `${viewport.width}px`;
        c.style.height = `${viewport.height}px`;
        setScale(s);
        setSize({ w: viewport.width, h: viewport.height });
        task = pg.render({
          canvas: c, viewport,
          transform: ratio === 1 ? undefined : [ratio, 0, 0, ratio, 0, 0],
        });
        await task.promise;
        mark.current?.scrollIntoView({ block: "center", behavior: "smooth" });
      } catch (e) {
        if (!cancelled && (e as Error).name !== "RenderingCancelledException") setError((e as Error).message);
      }
    })();
    return () => {
      cancelled = true;
      task?.cancel();
      void loading.destroy();
    };
  }, [sourceId, page]);

  const shown = drag ? dragToBbox(drag.ax, drag.ay, drag.bx, drag.by, scale) : bbox;
  const r = shown ? bboxToRect(shown, scale) : null;
  return (
    <div ref={wrap} className="pdf-wrap">
      {error && <p role="alert" className="error">Could not open the PDF: {error}</p>}
      <div className={onRegion ? "pdf-page draw" : "pdf-page"} style={{ width: size.w || undefined, height: size.h || undefined }}
           onPointerDown={onRegion && ((e) => { const p = at(e); e.currentTarget.setPointerCapture(e.pointerId); setDrag({ ax: p.x, ay: p.y, bx: p.x, by: p.y }); })}
           onPointerMove={onRegion && ((e) => { if (drag) { const p = at(e); setDrag({ ...drag, bx: p.x, by: p.y }); } })}
           onPointerUp={onRegion && (() => {
             if (drag && Math.abs(drag.bx - drag.ax) > 4 && Math.abs(drag.by - drag.ay) > 4) onRegion(dragToBbox(drag.ax, drag.ay, drag.bx, drag.by, scale));
             setDrag(null);
           })}>
        <canvas ref={canvas} aria-label={`PDF page ${page}`} />
        {r && (
          <div ref={mark} className="bbox" data-testid="bbox" title={onRegion ? "Marked region" : "Cited passage"}
               style={{ left: r.left, top: r.top, width: r.width, height: r.height }} />
        )}
      </div>
    </div>
  );
}

/** The first page of a PDF (or converted slide deck) as a small preview, drawn only once it scrolls into view.
 *  The server answers Range requests, so a preview reads little more than the first page. */
export function PdfThumb({ sourceId, width = 52 }: { sourceId: number; width?: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState<"waiting" | "shown" | "failed">("waiting");
  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    let cancelled = false;
    let loading: pdfjs.PDFDocumentLoadingTask | null = null;
    const draw = async () => {
      loading = pdfjs.getDocument({ url: api.fileUrl(sourceId), disableAutoFetch: true, disableStream: true });
      try {
        const doc = await loading.promise;
        const pg = await doc.getPage(1);
        if (cancelled) return;
        const ratio = window.devicePixelRatio || 1;
        const viewport = pg.getViewport({ scale: (width * ratio) / pg.getViewport({ scale: 1 }).width });
        c.width = Math.floor(viewport.width); c.height = Math.floor(viewport.height);
        await pg.render({ canvas: c, viewport }).promise;
        if (!cancelled) setState("shown");
      } catch { if (!cancelled) setState("failed"); }
    };
    const seen = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { seen.disconnect(); void draw(); }
    }, { rootMargin: "200px" });
    seen.observe(c);
    return () => { cancelled = true; seen.disconnect(); void loading?.destroy(); };
  }, [sourceId, width]);
  return <canvas ref={canvas} className={`thumb-canvas ${state}`} style={{ width }} aria-hidden="true" />;
}

/** A whole PDF for reading: one page at a time at the width of its column times `zoom`. The document is loaded once;
 *  turning a page only renders that page. `onPages` reports the page count once it is known. */
export function PdfPage({ sourceId, page, zoom, onPages }: {
  sourceId: number; page: number; zoom: number; onPages: (n: number) => void;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [doc, setDoc] = useState<pdfjs.PDFDocumentProxy | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const loading = pdfjs.getDocument({ url: api.fileUrl(sourceId) });
    let cancelled = false;
    setDoc(null); setError(null);
    loading.promise.then((d) => { if (!cancelled) { setDoc(d); onPages(d.numPages); } })
      .catch((e: Error) => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; void loading.destroy(); };
  }, [sourceId, onPages]);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const watch = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);

  useEffect(() => {
    if (!doc || !canvas.current || width === 0) return;
    let task: pdfjs.RenderTask | null = null;
    let cancelled = false;
    (async () => {
      try {
        const pg = await doc.getPage(Math.min(Math.max(1, page), doc.numPages));
        if (cancelled || !canvas.current) return;
        const s = fitScale(pg.getViewport({ scale: 1 }).width, width) * zoom;
        const viewport = pg.getViewport({ scale: s });
        const c = canvas.current;
        const ratio = window.devicePixelRatio || 1;
        c.width = Math.floor(viewport.width * ratio); c.height = Math.floor(viewport.height * ratio);
        c.style.width = `${viewport.width}px`; c.style.height = `${viewport.height}px`;
        task = pg.render({ canvas: c, viewport, transform: ratio === 1 ? undefined : [ratio, 0, 0, ratio, 0, 0] });
        await task.promise;
      } catch (e) {
        if (!cancelled && (e as Error).name !== "RenderingCancelledException") setError((e as Error).message);
      }
    })();
    return () => { cancelled = true; task?.cancel(); };
  }, [doc, page, zoom, width]);

  return (
    <div ref={wrap} className="reader-page">
      {error && <p role="alert" className="error">This file could not be opened: {error}</p>}
      {!doc && !error && <p className="hint" role="status">Opening…</p>}
      <canvas ref={canvas} aria-label={`Page ${page}`} />
    </div>
  );
}
