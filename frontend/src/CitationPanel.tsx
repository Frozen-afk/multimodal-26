import { useEffect, useState } from "react";
import { api, type Citation } from "./api";
import { aiLabel, linkedLabel, locationLabel, viewerFor } from "./citation";
import { PdfView } from "./PdfView";
import { VideoView } from "./VideoView";

/** Right-hand panel: the cited page, slide or video segment. Chips for linked units (same idea in another modality)
 *  replace what the panel shows, so a student can go from a slide to the lecture moment and back. */
export function CitationPanel({ citation, onClose, courseId }: { citation: Citation; onClose: () => void; courseId?: number }) {
  const [current, setCurrent] = useState(citation);
  const [linked, setLinked] = useState<Citation[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { setCurrent(citation); }, [citation]);
  useEffect(() => {
    let cancelled = false;
    setLinked([]); setError(null);
    Promise.all(current.linked.map((id) => api.unit(id, courseId)))
      .then((rows) => { if (!cancelled) setLinked(rows); })
      .catch((e: Error) => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; };
  }, [current, courseId]);

  const viewer = viewerFor(current);
  const ai = aiLabel(current);
  return (
    <aside className="panel" aria-label="Citation viewer">
      <header>
        <div>
          <strong>{current.filename}</strong>
          {locationLabel(current) && <span> · {locationLabel(current)}</span>}
          {ai && <span className="badge ai">{ai}</span>}
        </div>
        <button onClick={onClose} aria-label="Close citation viewer">×</button>
      </header>
      {current.excerpt && <blockquote>{ai && <strong>{ai}: </strong>}{current.excerpt}{current.excerpt.length >= 300 ? "…" : ""}</blockquote>}
      {current.image_kind && <img className="described" src={api.imageUrl(current.unit_id)} alt="The image the AI description is about" />}
      {linked.length > 0 && (
        <div aria-label="Same idea in another form">
          <span className="muted">Also in:</span>{" "}
          {linked.map((l) => (
            <button key={l.unit_id} className="chip linked" onClick={() => setCurrent(l)}
                    aria-label={`Switch to ${l.filename}, ${linkedLabel(l)}`}>{linkedLabel(l)}</button>
          ))}
        </div>
      )}
      {error && <p role="alert" className="error">Could not load linked material: {error}</p>}
      {viewer.kind === "pdf" && (
        <PdfView key={`${viewer.sourceId}:${viewer.page}`} sourceId={viewer.sourceId} page={viewer.page} bbox={viewer.bbox} />
      )}
      {viewer.kind === "video" && <VideoView key={`${viewer.sourceId}:${viewer.start}`} sourceId={viewer.sourceId} start={viewer.start} end={viewer.end} />}
      {viewer.kind === "none" && <p className="muted">This citation has no location to open.</p>}
    </aside>
  );
}
