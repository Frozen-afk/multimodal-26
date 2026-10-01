// Pure helpers for the taxonomy review screen (tested in reviewLogic.test.ts). They mirror the rules of
// backend/app/taxonomy_review.py so that obvious mistakes are caught before a request is sent; the server still decides.
import type { ReviewEdit } from "./api";

/** Concepts a structural edit changes (tag decisions change none). */
export function touchedIds(e: ReviewEdit): number[] {
  switch (e.op) {
    case "rename": case "split": case "delete": return [e.concept_id];
    case "merge": return e.concept_ids;
    case "tag": return [];
  }
}

export type Added = { ok: true; edits: ReviewEdit[] } | { ok: false; error: string };

/** Add an edit to the pending list. One structural edit per concept; one decision per (unit, concept) tag. */
export function addEdit(edits: ReviewEdit[], e: ReviewEdit, names: Map<number, string> = new Map()): Added {
  if (e.op === "tag") {
    if (edits.some((x) => x.op === "tag" && x.unit_id === e.unit_id && x.concept_id === e.concept_id)) {
      return { ok: false, error: "That tag already has a decision." };
    }
  } else {
    const busy = touchedIds(e).find((id) => edits.some((x) => touchedIds(x).includes(id)));
    if (busy !== undefined) return { ok: false, error: `${names.get(busy) ?? `Concept ${busy}`} already has a pending edit.` };
  }
  return { ok: true, edits: [...edits, e] };
}

export function removeEdit(edits: ReviewEdit[], index: number): ReviewEdit[] {
  return edits.filter((_, i) => i !== index);
}

/** Why a merge cannot be queued, or null. */
export function mergeProblem(ids: number[]): string | null {
  return new Set(ids).size < 2 ? "Select at least two concepts to merge." : null;
}

/** Why a split cannot be queued, or null: every accepted unit goes to exactly one named part. */
export function splitProblem(parts: { name: string; unit_ids: number[] }[], accepted: number[]): string | null {
  if (parts.length < 2) return "A split needs at least two parts.";
  const names = parts.map((p) => p.name.trim().toLowerCase());
  if (names.some((n) => !n)) return "Every part needs a name.";
  if (new Set(names).size !== names.length) return "Part names must differ.";
  if (parts.some((p) => p.unit_ids.length === 0)) return "Every part needs at least one unit.";
  const given = parts.flatMap((p) => p.unit_ids);
  if (new Set(given).size !== given.length) return "A unit can belong to one part only.";
  const want = new Set(accepted);
  if (given.length !== want.size || given.some((u) => !want.has(u))) return `Assign each of the ${want.size} accepted units to a part.`;
  return null;
}

export function describeEdit(e: ReviewEdit, names: Map<number, string>): string {
  const n = (id: number) => names.get(id) ?? `#${id}`;
  switch (e.op) {
    case "rename": return `Rename ${n(e.concept_id)} to "${e.name}"`;
    case "merge": return `Merge ${e.concept_ids.map(n).join(" + ")} into "${e.name || n(e.concept_ids[0])}"`;
    case "split": return `Split ${n(e.concept_id)} into ${e.parts.map((p) => `"${p.name}" (${p.unit_ids.length})`).join(", ")}`;
    case "delete": return `Delete ${n(e.concept_id)}`;
    case "tag": return `${e.decision === "accept" ? "Accept" : "Reject"} the tag of unit ${e.unit_id} for ${n(e.concept_id)}`;
  }
}

export const MIGRATION_TEXT = {
  same: "kept", renamed: "renamed", merged: "merged", split: "split", dropped: "dropped (no state carried)", new: "new",
} as const;
