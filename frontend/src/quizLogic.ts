// Pure helpers for the Quiz and Report screens (tested in quizLogic.test.ts).
import type { AskType, AttemptBody, Generation, Question, QuestionCounts, QType, Scope } from "./api";

export interface Input { choice: number | null; choices: number[]; value: string; text: string }
export type Built = { ok: true; body: AttemptBody } | { ok: false; error: string };

/** The response body for a question, or why the input cannot be sent yet. Mirrors backend/app/assessment/grading.py. */
export function buildResponse(q: Pick<Question, "type" | "options">, input: Input): Built {
  if (q.type === "mcq") {
    if (input.choice === null) return { ok: false, error: "Choose one option." };
    if (!q.options || input.choice < 0 || input.choice >= q.options.length) return { ok: false, error: "That option does not exist." };
    return { ok: true, body: { choice: input.choice } };
  }
  if (q.type === "msq") {
    if (input.choices.length === 0) return { ok: false, error: "Choose every correct option (at least one)." };
    if (!q.options || input.choices.some((c) => c < 0 || c >= q.options!.length)) return { ok: false, error: "That option does not exist." };
    return { ok: true, body: { choices: [...new Set(input.choices)].sort((a, b) => a - b) } };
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

// --- Question types and counts (POST /assessments `counts`) ---

/** The question counts a student can pick per type. Mirrors models.py COUNT_CHOICES. */
export const COUNT_CHOICES = [0, 2, 4, 6, 8, 10] as const;
export const ASK_TYPES: AskType[] = ["mcq", "msq", "numeric"];
export const NO_COUNTS: QuestionCounts = { mcq: 0, msq: 0, numeric: 0 };

export const TYPE_INFO: Record<QType, { short: string; long: string; hint: string }> = {
  mcq: { short: "SCQ", long: "Single correct", hint: "Exactly one option is right." },
  msq: { short: "MCQ", long: "Multiple correct", hint: "Two or more options are right. Each right mark earns part of the mark; any wrong mark scores 0." },
  numeric: { short: "Numerical", long: "Numerical answer", hint: "Work out a number using the formulas in your material." },
  short: { short: "Written", long: "Written answer", hint: "Answer in a few sentences." },
};

export const totalCount = (c: QuestionCounts): number => c.mcq + c.msq + c.numeric;

/** "2 SCQ, 4 MCQ and 2 Numerical" for the non-zero counts, or "" when all are zero. */
export function describeCounts(c: QuestionCounts): string {
  const parts = ASK_TYPES.filter((t) => c[t] > 0).map((t) => `${c[t]} ${TYPE_INFO[t].short}`);
  return parts.length <= 1 ? parts.join("") : `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
}

/** Questions the assessment will hold once writing ends, as far as is known now (requested minus known missing). */
export function expectedTotal(g: Generation): number {
  return Math.max(totalCount(g.ready), totalCount(g.requested) - totalCount(g.missing));
}

/** Share of the expected questions that are ready, 0..1 (1 once writing is over). */
export function readyShare(g: Generation): number {
  if (g.status !== "writing") return 1;
  const want = expectedTotal(g);
  return want === 0 ? 1 : Math.min(1, totalCount(g.ready) / want);
}

/** What to tell the student about questions that will not come, or null. */
export function missingNote(g: Generation): string | null {
  const missing = describeCounts(g.missing);
  if (g.status === "stopped") {
    return `Writing questions stopped${missing ? ` before ${missing} could be made` : ""}. You can answer the ones that are ready.`;
  }
  if (!missing) return null;
  const numericOnly = ASK_TYPES.every((t) => t === "numeric" || g.missing[t] === 0);
  return numericOnly
    ? `${missing} could not be written: the chosen material has no formulas to calculate with.`
    : `${missing} could not be written and checked from the chosen material.`;
}

/** Questions in `incoming` that are not in `have` yet, appended in server order (the server only ever adds). */
export function mergeQuestions(have: Question[], incoming: Question[]): Question[] {
  const seen = new Set(have.map((q) => q.attempt_id));
  return [...have, ...incoming.filter((q) => !seen.has(q.attempt_id))];
}
