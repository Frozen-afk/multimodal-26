import { lazy, Suspense, useState } from "react";
import { useLocation } from "react-router";
import { AgentAvatar } from "./AgentAvatar";
import type { Citation } from "../api";
const CitationPanel = lazy(() => import("../CitationPanel").then(m => ({ default: m.CitationPanel })));
const AgentVideoModal = lazy(() => import("./AgentVideoModal").then(m => ({ default: m.AgentVideoModal })));

interface Props {
  courseId: number | null;
  studentId?: number | null;
  onOpenCitation?: (c: Citation) => void;
}

/** Floating Action Button (FAB) and launcher for the Agentic Video Bot.
 * Floats in the bottom-right corner across courses, reader, map, and chat.
 */
export function AgentBotFab({ courseId, studentId, onOpenCitation }: Props) {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const [citation, setCitation] = useState<Citation | null>(null);

  // If no course is active, don't show the course agent bot
  if (courseId == null) return null;

  // Context inference from current route
  let sourceId: number | undefined;
  const match = location.pathname.match(/^\/courses\/\d+\/read\/(\d+)/);
  if (match) sourceId = Number(match[1]);

  const isReader = location.pathname.includes("/read/");
  const isMap = location.pathname === "/map";
  const isChat = location.pathname === "/chat";

  const contextLabel = isReader
    ? "Explain this reading"
    : isMap
    ? "Listen to course sources"
    : isChat
    ? "Agent Video Explainer"
    : "Explain with Agent Video";

  return (
    <>
      {citation && <Suspense fallback={<p role="status">Opening source…</p>}><CitationPanel citation={citation} courseId={courseId} onClose={() => setCitation(null)} /></Suspense>}
      {/* Floating Trigger Button */}
      <aside className="agent-bot-fab-wrap" aria-label="AI Agent Bot Assistant">
        <button
          type="button"
          className="agent-bot-fab-btn"
          onClick={() => setOpen(true)}
          aria-haspopup="dialog"
          aria-expanded={open}
          title="Click to launch interactive Agent Video Explainer"
        >
          <div className="fab-avatar-container">
            <AgentAvatar mood="idle" size={48} />
          </div>
          <div className="fab-label-pill">
            <span className="fab-dot" />
            <span className="fab-text">{contextLabel}</span>
          </div>
        </button>
      </aside>

      {/* Expanded Interactive Video Modal */}
      {open && (
        <Suspense fallback={<p role="status">Loading source walkthrough…</p>}><AgentVideoModal key={courseId}
          courseId={courseId}
          studentId={studentId}
          sourceId={sourceId}
          onClose={() => setOpen(false)}
          onOpenCitation={onOpenCitation ?? (c => {
            setOpen(false);
            setCitation(c);
          })}
        /></Suspense>
      )}
    </>
  );
}
