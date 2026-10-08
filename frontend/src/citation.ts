// What a citation opens and how it is labelled. Pure, so the rules are tested without a browser.
import type { Citation } from "./api";

export type Viewer =
  | { kind: "pdf"; sourceId: number; page: number; bbox: number[] | null }
  | { kind: "video"; sourceId: number; start: number; end: number }
  | { kind: "none" };

/** m:ss (h:mm:ss from an hour). */
export function fmtTime(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
}

/** Where the citation lives, for chips and the panel header: "page 4", "slide 3" or "2:10–3:40". */
export function locationLabel(c: Citation): string {
  if (c.source_kind === "video") return c.t_start != null ? `${fmtTime(c.t_start)}–${fmtTime(c.t_end ?? c.t_start)}` : "video";
  if (c.page == null) return "";
  return `${c.source_kind === "pptx" ? "slide" : "page"} ${c.page}`;
}

/** The label a derived unit must carry: it is a model's description of an image, not text from the file. */
export function aiLabel(c: Citation): string | null {
  if (c.origin !== "derived") return null;
  if (c.image_kind === "keyframe") return "AI description of video frame";
  return c.image_kind === "slide" ? "AI description of slide" : "AI description of figure";
}

/** Which viewer opens this citation, and at what position. A slide is a page of the converted PDF. */
export function viewerFor(c: Citation): Viewer {
  if (c.source_kind === "video" && c.t_start != null) {
    return { kind: "video", sourceId: c.source_id, start: c.t_start, end: c.t_end ?? c.t_start };
  }
  if ((c.source_kind === "pdf" || c.source_kind === "pptx") && c.page != null) {
    return { kind: "pdf", sourceId: c.source_id, page: c.page, bbox: c.bbox };
  }
  return { kind: "none" };
}

/** Text for a linked-modality chip: what the linked unit is, so the student knows where it switches to. */
export function linkedLabel(c: Citation): string {
  const what = c.source_kind === "video" ? "Video" : c.source_kind === "pptx" ? "Slide" : "Page";
  return `${what} · ${locationLabel(c)}`;
}

/** Stops playback at the end of the cited segment. Returns true when the player should pause. */
export function pastSegment(current: number, end: number, slack = 0.25): boolean {
  return current >= end - slack;
}
