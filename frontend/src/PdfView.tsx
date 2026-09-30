import * as pdfjs from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { bboxToRect, fitScale } from "./bbox";

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;

interface Props { sourceId: number; page: number; bbox: number[] | null }

/** One PDF page rendered with PDF.js and the cited region highlighted. */
export function PdfView({ sourceId, page, bbox }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const mark = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(1);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let task: pdfjs.RenderTask | null = null;
    const loading = pdfjs.getDocument({ url: api.fileUrl(sourceId) });
    setError(null);
    (async () => {
      try {
        const doc = await loading.promise;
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

  const r = bbox ? bboxToRect(bbox, scale) : null;
  return (
    <div ref={wrap} className="pdf-wrap">
      {error && <p role="alert" className="error">Could not open the PDF: {error}</p>}
      <div className="pdf-page" style={{ width: size.w || undefined, height: size.h || undefined }}>
        <canvas ref={canvas} aria-label={`PDF page ${page}`} />
        {r && (
          <div ref={mark} className="bbox" data-testid="bbox" title="Cited passage"
               style={{ left: r.left, top: r.top, width: r.width, height: r.height }} />
        )}
      </div>
    </div>
  );
}
