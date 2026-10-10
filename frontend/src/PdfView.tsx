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
