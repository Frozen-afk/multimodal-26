// Pure helpers for the Quiz and Report screens (tested in quizLogic.test.ts).
import type { AskType, AssessmentSummary, AttemptBody, ConceptState, Generation, Question, QuestionCounts, QType, Scope } from "./api";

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

const REASON_TEXT: Record<string, string> = {
  no_formulas: "the chosen material has no formulas to calculate with",
  no_material: "the chosen material has nothing these questions can be written from",
  not_configured: "this server's question checker is set to an older version (PROMPT_VERSIONS blind_answer must be 2)",
  not_verified: "every attempt failed the check against your material, so none is shown",
};

/** What to tell the student about questions that will not come, or null. One sentence per reason. */
export function missingNote(g: Generation): string | null {
  const missing = describeCounts(g.missing);
  if (g.status === "stopped") {
    return `Writing questions stopped${missing ? ` before ${missing} could be made` : ""}. You can answer the ones that are ready.`;
  }
  if (!missing) return null;
  const byReason = new Map<string, QuestionCounts>();
  for (const t of ASK_TYPES) {
    if (g.missing[t] === 0) continue;
    const reason = g.reasons?.[t] ?? (t === "numeric" ? "no_formulas" : "not_verified");
    const c = byReason.get(reason) ?? { ...NO_COUNTS };
    c[t] = g.missing[t];
    byReason.set(reason, c);
  }
  return [...byReason].map(([reason, c]) => `${describeCounts(c)} could not be made: ${REASON_TEXT[reason] ?? reason}.`).join(" ");
}

// --- Mastery and confidence, in words ---

/** How settled the mastery estimate is. Confidence is 1 - variance / starting variance: it grows with each answer. */
export function confidenceLabel(confidence: number): "low" | "medium" | "high" {
  return confidence < 0.34 ? "low" : confidence < 0.67 ? "medium" : "high";
}

/** "Gradient descent: mastery 42% → 58%" and "confidence low · based on 1 answer" for the feedback of one concept. */
export function masteryLine(m: ConceptState): { title: string; detail: string; up: boolean | null } {
  const name = m.name ?? "This concept";
  const change = m.mastery_before != null ? `${percent(m.mastery_before)} → ${percent(m.mastery)}` : percent(m.mastery);
  const n = m.answers ?? null;
  const basis = n == null ? "" : ` · based on ${n} answer${n === 1 ? "" : "s"}`;
  const up = m.mastery_before == null ? null : m.mastery >= m.mastery_before;
  return { title: `${name}: mastery ${change}`, detail: `confidence ${confidenceLabel(m.confidence)} (${percent(m.confidence)})${basis}`, up };
}

// --- Past quizzes ---

export const KIND_TITLE: Record<AssessmentSummary["kind"], string> = { quiz: "Quiz", exam: "Exam", diagnostic: "Diagnostic" };

/** "4 SCQ and 2 MCQ" from what the assessment holds (falls back to the question count). */
export function summaryTypes(a: AssessmentSummary): string {
  const counts: QuestionCounts = { mcq: a.types.mcq ?? 0, msq: a.types.msq ?? 0, numeric: a.types.numeric ?? 0 };
  return describeCounts(counts) || `${a.total} question${a.total === 1 ? "" : "s"}`;
}

/** Where the student stands with a past assessment. */
export function summaryStatus(a: AssessmentSummary): { label: string; canResume: boolean } {
  if (a.finished_at) return { label: `Score ${percent(a.score ?? 0)}`, canResume: false };
  if (a.total === 0 && a.writing) return { label: "Questions being written", canResume: true };
  return { label: `${a.answered} of ${a.total} answered${a.writing ? " · more being written" : ""}`, canResume: true };
}

/** Questions in `incoming` that are not in `have` yet, appended in server order (the server only ever adds). */
export function mergeQuestions(have: Question[], incoming: Question[]): Question[] {
  const seen = new Set(have.map((q) => q.attempt_id));
  return [...have, ...incoming.filter((q) => !seen.has(q.attempt_id))];
}
