// Course-map colours. Mastery (0..1) runs red -> green; without a student, nodes are neutral and a concept with
// tags waiting for review gets a warning outline.
import type { GraphNode } from "./api";

export function masteryColor(m: number | null): string {
  if (m === null) return "#a8a29e";
  const t = Math.min(1, Math.max(0, m));
  const hue = Math.round(t * 120); // 0 = red, 120 = green
  return `hsl(${hue}, 65%, 45%)`;
}

export function nodeStatus(n: Pick<GraphNode, "tagged_units" | "review_units">): "ok" | "review" | "untagged" {
  if (n.tagged_units === 0) return "untagged";
  return n.review_units > 0 ? "review" : "ok";
}

export const STATUS_LABEL = { ok: "all tags accepted", review: "tags need review", untagged: "no accepted tags" } as const;
