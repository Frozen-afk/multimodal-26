import type { AgentVisual } from "../api";
import { Chip, Diagram, MathView } from "../Lesson";
import { VideoView } from "../VideoView";

interface Props {
  visual: AgentVisual;
  onOpenCitation?: (citation: any) => void;
}

export function VideoStageCanvas({ visual, onOpenCitation }: Props) {
  const citation = visual.citation;

  return (
    <div className={`video-stage-canvas canvas-${visual.type}`}>
      {citation && onOpenCitation && <Chip c={citation} n={1} onOpen={onOpenCitation} />}
      {visual.badge && (
        <div className="canvas-badge-pill">
          <span className="badge-dot" />
          <span>{visual.badge}</span>
        </div>
      )}

      {visual.type === "video_clip" && visual.source_id && (
        <div className="stage-video-wrap">
          <VideoView
            sourceId={visual.source_id}
            start={visual.start ?? 0}
            end={visual.end ?? (visual.start ?? 0) + 30}
          />
        </div>
      )}

      {visual.type === "math" && visual.latex && (
        <div className="stage-math-wrap">
          <MathView
            m={{
              claim: 0,
              latex: visual.latex,
              mode: "display",
              explanation: visual.explanation ?? "",
              symbols: [],
              status: "valid",
              repair_run_id: null,
            }}
          />
        </div>
      )}

      {(visual.type === "diagram" || visual.type === "figure") && citation && (
        <div className="stage-diagram-wrap">
          <Diagram
            c={citation}
            onOpen={onOpenCitation ?? (() => {})}
            caption={true}
          />
        </div>
      )}

      {visual.type === "takeaway" && visual.bullets && visual.bullets.length > 0 && (
        <div className="stage-takeaway-wrap">
          <ul className="takeaway-bullet-list">
            {visual.bullets.map((bullet, idx) => (
              <li key={idx} className="takeaway-item" style={{ animationDelay: `${idx * 150}ms` }}>
                <span className="bullet-indicator">{idx + 1}</span>
                <span className="bullet-text">{bullet}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
