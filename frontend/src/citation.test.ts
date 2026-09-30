import { describe, expect, it } from "vitest";
import type { Citation } from "./api";
import { aiLabel, fmtTime, linkedLabel, locationLabel, pastSegment, viewerFor } from "./citation";

const base: Citation = {
  unit_id: 1, origin: "source", modality: "text", image_kind: null, source_id: 7, source_kind: "pdf", filename: "f", page: 4,
  bbox: [72, 100, 523, 190], t_start: null, t_end: null, excerpt: "x", linked: [],
};
const slide: Citation = { ...base, source_kind: "pptx", page: 3, bbox: [40, 40, 400, 100] };
const video: Citation = { ...base, source_kind: "video", page: null, bbox: null, modality: "transcript", t_start: 210, t_end: 300 };

describe("fmtTime", () => {
  it("formats minutes and hours", () => expect([fmtTime(0), fmtTime(65.9), fmtTime(3725)]).toEqual(["0:00", "1:05", "1:02:05"]));
  it("never goes negative", () => expect(fmtTime(-3)).toBe("0:00"));
});

describe("viewerFor", () => {
  it("opens a PDF citation at its page with the bbox", () =>
    expect(viewerFor(base)).toEqual({ kind: "pdf", sourceId: 7, page: 4, bbox: [72, 100, 523, 190] }));
  it("opens a slide citation at the slide number of the converted PDF", () =>
    expect(viewerFor(slide)).toEqual({ kind: "pdf", sourceId: 7, page: 3, bbox: [40, 40, 400, 100] }));
  it("seeks a video citation to its time range", () =>
    expect(viewerFor(video)).toEqual({ kind: "video", sourceId: 7, start: 210, end: 300 }));
  it("has no viewer without a location", () => expect(viewerFor({ ...base, page: null })).toEqual({ kind: "none" }));
  it("switches modality along a link: slide -> video keyframe -> slide", () => {
    const frame: Citation = { ...video, origin: "derived", modality: "figure", linked: [slide.unit_id], t_start: 100, t_end: 210 };
    expect([slide, frame, slide].map((c) => viewerFor(c).kind)).toEqual(["pdf", "video", "pdf"]);
  });
});

describe("labels", () => {
  it("names the location by kind", () => {
    expect([locationLabel(base), locationLabel(slide), locationLabel(video)]).toEqual(["page 4", "slide 3", "3:30–5:00"]);
  });
  it("labels derived units as AI descriptions and source units as nothing", () => {
    expect(aiLabel(base)).toBeNull();
    const derived = { origin: "derived", modality: "figure" } as const;
    expect(aiLabel({ ...base, ...derived, image_kind: "figure" })).toBe("AI description of figure");
    expect(aiLabel({ ...slide, ...derived, image_kind: "slide", bbox: [0, 0, 720, 405] })).toBe("AI description of slide");
    expect(aiLabel({ ...slide, ...derived, image_kind: "figure" })).toBe("AI description of figure");
    expect(aiLabel({ ...video, ...derived, image_kind: "keyframe" })).toBe("AI description of video frame");
  });
  it("tells where a linked chip goes", () => {
    expect([linkedLabel(video), linkedLabel(slide), linkedLabel(base)]).toEqual(["Video · 3:30–5:00", "Slide · slide 3", "Page · page 4"]);
  });
});

describe("pastSegment", () => {
  it("pauses at the end of the cited segment", () => {
    expect([pastSegment(100, 300), pastSegment(299.9, 300), pastSegment(300, 300)]).toEqual([false, true, true]);
  });
});
