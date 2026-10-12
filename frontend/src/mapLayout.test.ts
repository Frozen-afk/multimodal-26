import { describe, expect, it } from "vitest";
import type { GraphEdge, GraphNode } from "./api";
import { CARD_W, edgePath, layout, related, steps } from "./mapLayout";

const node = (id: number, kind: "topic" | "concept", name: string, parent_id: number | null = null): GraphNode =>
  ({ id, kind, name, parent_id, mastery: null, confidence: null, tagged_units: 1, review_units: 0 });
const edge = (src: number, dst: number): GraphEdge => ({ src, dst, confidence: 0.9, evidence_unit_ids: [] });
// two topics; 11 -> 12 -> 21 and 11 -> 22
const nodes = [node(1, "topic", "Basics"), node(2, "topic", "Methods"), node(11, "concept", "Loss", 1), node(12, "concept", "Gradient", 1),
               node(21, "concept", "Descent", 2), node(22, "concept", "Rate", 2), node(23, "concept", "Alone", 2)];
const edges = [edge(11, 12), edge(12, 21), edge(11, 22)];

describe("course map layout", () => {
  it("puts each topic's concepts in its own column, in syllabus order", () => {
    const l = layout(nodes, edges, "topics");
    expect(l.columns.map((c) => c.label)).toEqual(["Basics", "Methods"]);
    expect([11, 12, 21, 22, 23].map((id) => l.cards.get(id)!.col)).toEqual([0, 0, 1, 1, 1]);
    expect(l.cards.get(12)!.y).toBeGreaterThan(l.cards.get(11)!.y);
    expect(l.width).toBeGreaterThan(2 * CARD_W);
  });
  it("orders concepts by learning step: each after everything it needs", () => {
    expect(Object.fromEntries(steps([11, 12, 21, 22, 23], edges))).toEqual({ 11: 0, 12: 1, 21: 2, 22: 1, 23: 0 });
    const l = layout(nodes, edges, "order");
    expect(l.columns.map((c) => c.label)).toEqual(["Start here", "Step 2", "Step 3"]);
    expect(l.cards.get(21)!.col).toBe(2);
  });
  it("survives a cycle and an edge to an unknown node", () => {
    expect(steps([1, 2], [edge(1, 2), edge(2, 1), edge(1, 99)]).size).toBe(2);
  });
  it("finds everything a concept needs and everything built on it", () => {
    expect(related(21, edges)).toEqual({ before: new Set([12, 11]), after: new Set() });
    expect(related(11, edges).after).toEqual(new Set([12, 21, 22]));
  });
  it("draws arrows across columns and as a side arc within one", () => {
    const l = layout(nodes, edges, "topics");
    expect(edgePath(l.cards.get(12)!, l.cards.get(21)!)).toMatch(/^M\d+ \d+ C/);
    expect(edgePath(l.cards.get(11)!, l.cards.get(12)!).startsWith(`M${l.cards.get(11)!.x} `)).toBe(true);
  });
});
