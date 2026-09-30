import type { Citation } from "./api";
import { PdfView } from "./PdfView";

/** Right-hand panel: opens the cited page with the passage highlighted. */
export function CitationPanel({ citation, onClose }: { citation: Citation; onClose: () => void }) {
  const isPdf = citation.source_kind === "pdf" || citation.source_kind === "pptx";
  return (
    <aside className="panel" aria-label="Citation viewer">
      <header>
        <div>
          <strong>{citation.filename}</strong>
          {citation.page != null && <span> · page {citation.page}</span>}
          {citation.origin === "derived" && <span className="badge ai">AI description of figure</span>}
        </div>
        <button onClick={onClose} aria-label="Close citation viewer">×</button>
      </header>
      <blockquote>{citation.excerpt}{citation.excerpt.length >= 300 ? "…" : ""}</blockquote>
      {isPdf && citation.page != null ? (
        <PdfView key={`${citation.source_id}:${citation.page}`} sourceId={citation.source_id} page={citation.page}
                 bbox={citation.bbox} />
      ) : (
        <p className="muted">This source type has no viewer yet.</p>
      )}
    </aside>
  );
}
