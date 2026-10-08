// Pure helpers for the Dashboard and Flashcards screens (tested in dashboardLogic.test.ts).
import type { ExamPlan, ScheduleItem } from "./api";

export const STATUS_TEXT: Record<ScheduleItem["status"], string> = {
  new: "not studied yet", review: "due for review", overdue: "overdue",
};

/** Schedule items grouped by day, days ascending, the backend's order kept inside a day. */
export function groupByDay(items: ScheduleItem[]): { day: string; items: ScheduleItem[] }[] {
  const days = new Map<string, ScheduleItem[]>();
  for (const it of items) days.set(it.day, [...(days.get(it.day) ?? []), it]);
  return [...days.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([day, list]) => ({ day, items: list }));
}

const DAY_MS = 86_400_000;
const midnight = (d: Date) => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());

/** "never practiced", "due today", "due in 3 days" or "overdue by 2 days" (whole calendar days, local time). */
export function dueLabel(due: string | null, now: Date): string {
  if (due === null) return "never practiced";
  const days = Math.round((midnight(new Date(due)) - midnight(now)) / DAY_MS);
  if (days === 0) return "due today";
  if (days > 0) return `due in ${days} day${days === 1 ? "" : "s"}`;
  return `overdue by ${-days} day${days === -1 ? "" : "s"}`;
}

/** One line about the exam plan, or null without an exam date. Says so when the plan cannot fit. */
export function planMessage(plan: ExamPlan | null): string | null {
  if (plan === null) return null;
  const head = `Exam ${plan.exam_date}: ${plan.days_left} day${plan.days_left === 1 ? "" : "s"} left, ` +
    `${plan.scheduled} concepts, at most ${plan.per_day_cap} a day (${plan.daily_minutes} min).`;
  if (!plan.over_capacity) return head;
  return plan.days_left === 0
    ? `${head} The exam date has passed or is today: everything is due today.`
    : `${head} That is not enough time: the last day carries the overflow. Add minutes per day or study the weakest concepts first.`;
}

/** Cards shown as "n of total", clamped. */
export function cardPosition(index: number, total: number): string {
  return total === 0 ? "no cards" : `${Math.min(Math.max(index, 0), total - 1) + 1} of ${total}`;
}
