import { useState, useRef } from "react";
import { api, type Citation, type AgentFastQAResponse } from "../api";
import { Chip } from "../Lesson";
import { Icon } from "../Icon";

interface Props {
  courseId: number;
  unitId?: number;
  onOpenCitation?: (c: Citation) => void;
  studentId?: number | null;
  topic: string;
  currentSceneTitle: string;
  currentSceneNarration: string;
  quickQuestions: string[];
  onStartDoubt: () => void;
  onResumeVideo: () => void;
}

export function FastDoubtBar({
  courseId,
  unitId,
  onOpenCitation,
  studentId,
  topic,
  currentSceneTitle,
  currentSceneNarration,
  quickQuestions,
  onStartDoubt,
  onResumeVideo,
}: Props) {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [response, setResponse] = useState<AgentFastQAResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const askQuestion = async (text: string) => {
    const q = text.trim();
    if (!q || busy) return;

    onStartDoubt();
    setBusy(true);
    setError(null);
    setResponse(null);

    try {
      const res = await api.agentFastQA(courseId, {
        course_id: courseId,
        unit_id: unitId,
        student_id: studentId,
        question: q,
        topic,
        current_scene_title: currentSceneTitle,
        current_scene_narration: currentSceneNarration,
      });
      setResponse(res);
      setQuery("");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Could not verify an answer. Please retry.");
    } finally {
      setBusy(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void askQuestion(query);
    }
  };

  return (
    <div className="fast-doubt-container" aria-label="Fast doubt solving bar">
      {/* Dynamic 1-Click Contextual Chips */}
      {quickQuestions.length > 0 && !response && (
        <div className="fast-chips-scroll" role="group" aria-label="Suggested quick questions">
          {quickQuestions.map((q, idx) => (
            <button
              key={idx}
              type="button"
              className="quick-chip-btn"
              disabled={busy}
              onClick={() => void askQuestion(q)}
            >
              <span className="chip-spark">⚡</span>
              <span>{q}</span>
            </button>
          ))}
        </div>
      )}

      {/* Answer Bubble with Resume Button */}
      {response && (
        <div className="fast-answer-bubble" role="region" aria-live="polite">
          <div className="fast-answer-header">
            <span className="agent-badge">
              <span className="agent-dot" /> Quick Tutor Answer
            </span>
            <button
              type="button"
              className="resume-pill-btn"
              onClick={() => {
                setResponse(null);
                onResumeVideo();
              }}
            >
              <span aria-hidden="true" style={{ fontSize: "11px" }}>▶</span> Resume Video
            </button>
          </div>
          <p className="fast-answer-text">{response.answer}</p>
          {onOpenCitation && response.citations?.map((c, i) => <Chip key={c.unit_id} c={c} n={i + 1} onOpen={onOpenCitation} />)}

          {response.quick_followup && response.quick_followup.length > 0 && (
            <div className="followup-chips">
              {response.quick_followup.map((f, i) => (
                <button
                  key={i}
                  type="button"
                  className="followup-chip-btn"
                  onClick={() => {
                    if (f === "Resume video") {
                      setResponse(null);
                      onResumeVideo();
                    } else {
                      void askQuestion(f);
                    }
                  }}
                >
                  {f}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Input composer with mic button */}
      <div className="fast-composer-row">
        <div className="fast-input-wrap">
          <input
            ref={inputRef}
            type="text"
            className="fast-input"
            value={query}
            maxLength={1000}
            disabled={busy}
            placeholder={busy ? "Thinking fast..." : "Ask a short question fast..."}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            aria-label="Ask a short question fast"
          />
          {query.trim() && (
            <button
              type="button"
              className="fast-send-btn"
              disabled={busy}
              onClick={() => void askQuestion(query)}
              aria-label="Send question"
            >
              <Icon name="send" size={14} />
            </button>
          )}
        </div>
      </div>
      {error && <p className="fast-error-text" role="alert">{error}</p>}
    </div>
  );
}
