// Pure helpers for the Quiz and Report screens (tested in quizLogic.test.ts).
import type { AttemptBody, Question, QType, Scope } from "./api";

export interface Input { choice: number | null; value: string; text: string }
export type Built = { ok: true; body: AttemptBody } | { ok: false; error: string };

/** The response body for a question, or why the input cannot be sent yet. Mirrors backend/app/assessment/grading.py. */
export function buildResponse(q: Pick<Question, "type" | "options">, input: Input): Built {
  if (q.type === "mcq") {
    if (input.choice === null) return { ok: false, error: "Choose one option." };
    if (!q.options || input.choice < 0 || input.choice >= q.options.length) return { ok: false, error: "That option does not exist." };
    return { ok: true, body: { choice: input.choice } };
  }
  if (q.type === "numeric") {
    const v = Number(input.value.trim().replace(/,/g, ""));
    if (input.value.trim() === "" || !Number.isFinite(v)) return { ok: false, error: "Enter a number." };
    return { ok: true, body: { value: v } };
  }
  const text = input.text.trim();
  return text ? { ok: true, body: { text } } : { ok: false, error: "Write an answer." };
}

export type ScopeMode = "course" | "topics" | "concepts" | "sources";

/** The scope object of POST /assessments. An empty selection is the whole course. */
export function buildScope(mode: ScopeMode, ids: number[]): Scope {
  if (mode === "course" || ids.length === 0) return {};
  const key = { topics: "topic_ids", concepts: "concept_ids", sources: "source_ids" }[mode] as keyof Scope;
  return { [key]: [...ids].sort((a, b) => a - b) };
}

export function toggle(ids: number[], id: number): number[] {
  return ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id];
}

export const LEVEL_LABEL: Record<number, string> = {
  0: "unverified", 1: "self-checked", 2: "cross-model verified", 3: "cross-family verified",
};
export const levelLabel = (level: number): string => LEVEL_LABEL[level] ?? `level ${level}`;

export function percent(x: number): string {
  return `${Math.round(Math.min(1, Math.max(0, x)) * 100)}%`;
}

export function typeMix(selected: Record<QType, boolean>): QType[] | undefined {
  const on = (Object.keys(selected) as QType[]).filter((t) => selected[t]);
  return on.length === 0 || on.length === 3 ? undefined : on;
}
