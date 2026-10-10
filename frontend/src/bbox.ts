// Backend bboxes are PDF points with the origin at the page's top-left (same as PyMuPDF and the PDF.js viewport).

export interface Rect { left: number; top: number; width: number; height: number }

/** CSS rectangle (px) for a bbox [x0, y0, x1, y1] in points at `scale` px per point. */
export function bboxToRect(bbox: number[], scale: number): Rect {
  const [x0, y0, x1, y1] = bbox;
  return { left: x0 * scale, top: y0 * scale, width: (x1 - x0) * scale, height: (y1 - y0) * scale };
}

/** Bbox in PDF points for a rectangle dragged between two CSS-pixel points of a page shown at `scale` px per point. */
export function dragToBbox(ax: number, ay: number, bx: number, by: number, scale: number): number[] {
  const pt = (v: number) => Math.round((v / scale) * 100) / 100;
  return [pt(Math.min(ax, bx)), pt(Math.min(ay, by)), pt(Math.max(ax, bx)), pt(Math.max(ay, by))];
}

/** Scale that makes a page `pageWidthPts` wide fill `containerPx`, never below a readable minimum. */
export function fitScale(pageWidthPts: number, containerPx: number, min = 0.3): number {
  return Math.max(min, containerPx / pageWidthPts);
}

export function progressPercent(p: number): number {
  return Math.round(Math.min(1, Math.max(0, p)) * 100);
}
