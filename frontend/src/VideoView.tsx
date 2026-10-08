import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { fmtTime, pastSegment } from "./citation";

interface Props { sourceId: number; start: number; end: number }

/** The lecture video, seeked to the cited segment. The server answers Range requests, so seeking needs no full download. */
export function VideoView({ sourceId, start, end }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const v = video.current;
    if (!v) return;
    const seek = () => { v.currentTime = start; };
    if (v.readyState >= 1) seek(); else v.addEventListener("loadedmetadata", seek, { once: true });
    return () => v.removeEventListener("loadedmetadata", seek);
  }, [sourceId, start]);

  return (
    <div className="video-wrap">
      {error && <p role="alert" className="error">Could not play the video: {error}</p>}
      <video ref={video} src={api.fileUrl(sourceId)} controls preload="metadata" data-testid="video"
             aria-label={`Lecture video, cited segment ${fmtTime(start)} to ${fmtTime(end)}`}
             onError={() => setError("the file could not be loaded")}
             onTimeUpdate={(e) => { if (pastSegment(e.currentTarget.currentTime, end) && !e.currentTarget.paused) e.currentTarget.pause(); }} />
      <p className="muted">
        Cited segment {fmtTime(start)}–{fmtTime(end)}{" "}
        <button onClick={() => { const v = video.current; if (v) { v.currentTime = start; void v.play(); } }}>Play segment</button>
      </p>
    </div>
  );
}
