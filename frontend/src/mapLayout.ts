// Layout of the course map (tested in mapLayout.test.ts). Concepts are cards in columns: one column per topic in
// syllabus order ("topics"), or one per learning step, where a concept's step is one more than its latest prerequisite
// ("order"). Positions are computed here, so the map is the same on every load and readable at any size.
import type { GraphEdge, GraphNode } from "./api";

export type MapView = "topics" | "order";
export const CARD_W = 190, CARD_H = 58, GAP_X = 70, GAP_Y = 14, HEAD_H = 46, PAD = 20;
const PAD_X = 64;      // room on the left for the side arcs between two cards of the first column

export interface Card { id: number; x: number; y: number; col: number; topic: number | null; topicIndex: number }
export interface Column { x: number; label: string; topicIndex: number | null }
export interface Layout { cards: Map<number, Card>; columns: Column[]; width: number; height: number }

/** Step of each concept: 0 without prerequisites, else 1 + the highest step among its prerequisites. Edges that would
 *  form a cycle (the server leaves none, but a stale client could) are ignored after `nodes` passes. */
export function steps(concepts: number[], edges: GraphEdge[]): Map<number, number> {
  const known = new Set(concepts);
  const level = new Map(concepts.map((c) => [c, 0]));
  const usable = edges.filter((e) => known.has(e.src) && known.has(e.dst) && e.src !== e.dst);
  for (let pass = 0, changed = true; changed && pass <= concepts.length; pass++) {
    changed = false;
    for (const e of usable) {
      const want = level.get(e.src)! + 1;
      if (want > level.get(e.dst)! && want <= concepts.length) { level.set(e.dst, want); changed = true; }
    }
  }
  return level;
}

export function layout(nodes: GraphNode[], edges: GraphEdge[], view: MapView): Layout {
  const topics = nodes.filter((n) => n.kind === "topic");
  const topicIndex = new Map(topics.map((t, i) => [t.id, i]));
  const concepts = nodes.filter((n) => n.kind === "concept");
  const order = new Map(concepts.map((c, i) => [c.id, i]));        // syllabus order (the server sends nodes in it)
  const groups: { label: string; topicIndex: number | null; ids: number[] }[] = [];
  if (view === "topics") {
    for (const t of topics) groups.push({ label: t.name, topicIndex: topicIndex.get(t.id)!, ids: concepts.filter((c) => c.parent_id === t.id).map((c) => c.id) });
    const loose = concepts.filter((c) => c.parent_id == null || !topicIndex.has(c.parent_id)).map((c) => c.id);
    if (loose.length) groups.push({ label: "Other", topicIndex: null, ids: loose });
  } else {
    const st = steps(concepts.map((c) => c.id), edges);
    const most = Math.max(0, ...st.values());
    const prereqs = new Map<number, number[]>();
    for (const e of edges) prereqs.set(e.dst, [...(prereqs.get(e.dst) ?? []), e.src]);
    const row = new Map<number, number>();
    for (let s = 0; s <= most; s++) {
      // within a step, sit near the prerequisites (average of their rows), then by topic and syllabus order
      const ids = concepts.filter((c) => st.get(c.id) === s).map((c) => c.id);
      const centre = (id: number) => {
        const r = (prereqs.get(id) ?? []).map((p) => row.get(p)).filter((x) => x != null);
        return r.length ? r.reduce((a, b) => a + b, 0) / r.length : Number.POSITIVE_INFINITY;
      };
      const parent = (id: number) => topicIndex.get(nodes.find((n) => n.id === id)?.parent_id ?? -1) ?? 1e6;
      ids.sort((a, b) => centre(a) - centre(b) || parent(a) - parent(b) || order.get(a)! - order.get(b)!);
      ids.forEach((id, i) => row.set(id, i));
      groups.push({ label: s === 0 ? "Start here" : `Step ${s + 1}`, topicIndex: null, ids });
    }
  }
  const cards = new Map<number, Card>();
  const columns: Column[] = [];
  let tallest = 0;
  groups.forEach((g, col) => {
    const x = PAD_X + col * (CARD_W + GAP_X);
    columns.push({ x, label: g.label, topicIndex: g.topicIndex });
    g.ids.forEach((id, r) => {
      const parent = nodes.find((n) => n.id === id)?.parent_id ?? null;
      cards.set(id, { id, x, y: PAD + HEAD_H + r * (CARD_H + GAP_Y), col, topic: parent, topicIndex: topicIndex.get(parent ?? -1) ?? -1 });
    });
    tallest = Math.max(tallest, g.ids.length);
  });
  return {
    cards, columns,
    width: PAD_X + PAD + Math.max(1, groups.length) * (CARD_W + GAP_X) - GAP_X,
    height: PAD * 2 + HEAD_H + Math.max(1, tallest) * (CARD_H + GAP_Y) - GAP_Y,
  };
}

/** SVG path of a prerequisite arrow: right edge to left edge across columns, a side arc within one column. */
export function edgePath(a: Card, b: Card): string {
  if (a.col === b.col) {
    const x = a.x, y1 = a.y + CARD_H / 2, y2 = b.y + CARD_H / 2, bend = 26 + Math.min(40, Math.abs(y2 - y1) / 6);
    return `M${x} ${y1} C${x - bend} ${y1} ${x - bend} ${y2} ${x - 2} ${y2}`;
  }
  const forward = b.x > a.x;
  const x1 = forward ? a.x + CARD_W : a.x, x2 = forward ? b.x - 2 : b.x + CARD_W + 2;
  const y1 = a.y + CARD_H / 2, y2 = b.y + CARD_H / 2, dx = Math.max(30, Math.abs(x2 - x1) / 2) * (forward ? 1 : -1);
  return `M${x1} ${y1} C${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}`;
}

/** Everything a concept needs (all prerequisites, transitively) and everything that builds on it. */
export function related(id: number, edges: GraphEdge[]): { before: Set<number>; after: Set<number> } {
  const walk = (start: number, next: (n: number) => number[]) => {
    const seen = new Set<number>();
    const stack = [start];
    while (stack.length) for (const n of next(stack.pop()!)) if (!seen.has(n)) { seen.add(n); stack.push(n); }
    return seen;
  };
  return {
    before: walk(id, (n) => edges.filter((e) => e.dst === n).map((e) => e.src)),
    after: walk(id, (n) => edges.filter((e) => e.src === n).map((e) => e.dst)),
  };
}

/** A stable colour per topic (golden-angle hues), shared by the card stripe and the column heading. */
export const topicHue = (i: number): number => (i < 0 ? 220 : (200 + i * 137.508) % 360);
