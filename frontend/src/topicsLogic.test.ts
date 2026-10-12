import { describe, expect, it } from "vitest";
import type { Answer, TopicNode } from "./api";
import { filterTopics, placeLabel, summaryParts } from "./topicsLogic";

describe("topics page", () => {
  it("joins page runs and names slides, pages and video times", () => {
    expect(placeLabel({ source_id: 1, filename: "a.pdf", kind: "pdf", pages: [3, 4, 5, 9], t_start: null, passages: 4 })).toBe("pages 3–5, 9");
    expect(placeLabel({ source_id: 1, filename: "a.pptx", kind: "pptx", pages: [2], t_start: null, passages: 1 })).toBe("slide 2");
    expect(placeLabel({ source_id: 1, filename: "a.mp4", kind: "video", pages: [], t_start: 192, passages: 1 })).toBe("from 3:12");
  });
  it("splits a summary into cited course sentences and labelled general knowledge", () => {
    const c = { unit_id: 7, origin: "source", modality: "text", image_kind: null, source_id: 1, source_kind: "pdf", filename: "a.pdf",
                page: 2, bbox: null, t_start: null, t_end: null, excerpt: "", linked: [] } as const;
    const a = { claims: [{ text: "Course.", kind: "source", citation_ids: [7], section: "", verification_level: 3, original_text: null },
                         { text: "Extra.", kind: "outside", citation_ids: [], section: "", verification_level: 3, original_text: null }],
                citations: [c] } as unknown as Answer;
    const parts = summaryParts(a);
    expect(parts.course[0].cites).toEqual([{ c, n: 1 }]);
    expect(parts.extra.map((x) => x.text)).toEqual(["Extra."]);
  });
  it("filters by topic or concept name; a matching topic keeps all its concepts", () => {
    const concept = (id: number, name: string) => ({ id, name, definition: "", summary: null, summary_status: "pending" as const,
      learn_first: [], leads_to: [], places: [], mastery: null });
    const topics: TopicNode[] = [{ id: 1, name: "Clustering", definition: "", summary: null, summary_status: "pending", concepts: [concept(2, "K-Means"), concept(3, "Centroid")] },
                                 { id: 4, name: "Regression", definition: "", summary: null, summary_status: "pending", concepts: [concept(5, "Least squares")] }];
    expect(filterTopics(topics, "")).toBe(topics);
    expect(filterTopics(topics, "cluster")[0].concepts).toHaveLength(2);
    expect(filterTopics(topics, "squares").map((t) => [t.name, t.concepts.map((c) => c.name)])).toEqual([["Regression", ["Least squares"]]]);
  });
});
