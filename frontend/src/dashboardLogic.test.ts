import { describe, expect, it } from "vitest";
import type { ExamPlan, ScheduleItem } from "./api";
import { cardPosition, dueLabel, groupByDay, planMessage } from "./dashboardLogic";

const item = (name: string, day: string): ScheduleItem => ({ concept_id: 1, name, day, status: "new", mastery: 0.5 });

describe("groupByDay", () => {
  it("sorts the days and keeps the order inside a day", () => {
    const g = groupByDay([item("c", "2026-10-03"), item("a", "2026-10-02"), item("b", "2026-10-02")]);
    expect(g.map((x) => x.day)).toEqual(["2026-10-02", "2026-10-03"]);
    expect(g[0]!.items.map((i) => i.name)).toEqual(["a", "b"]);
  });
  it("is empty for an empty schedule", () => expect(groupByDay([])).toEqual([]));
});

describe("dueLabel", () => {
  const now = new Date(2026, 9, 10, 15, 0);
  it("counts whole calendar days", () => {
    expect(dueLabel(null, now)).toBe("never practiced");
    expect(dueLabel(new Date(2026, 9, 10, 1, 0).toISOString(), now)).toBe("due today");
    expect(dueLabel(new Date(2026, 9, 11, 23, 0).toISOString(), now)).toBe("due in 1 day");
    expect(dueLabel(new Date(2026, 9, 13, 8, 0).toISOString(), now)).toBe("due in 3 days");
    expect(dueLabel(new Date(2026, 9, 9, 23, 0).toISOString(), now)).toBe("overdue by 1 day");
    expect(dueLabel(new Date(2026, 9, 5, 9, 0).toISOString(), now)).toBe("overdue by 5 days");
  });
});

describe("planMessage", () => {
  const plan: ExamPlan = { exam_date: "2026-12-01", days_left: 10, daily_minutes: 60, per_day_cap: 15, scheduled: 40, over_capacity: false };
  it("is null without an exam date", () => expect(planMessage(null)).toBeNull());
  it("states the plan, and says so when it does not fit", () => {
    expect(planMessage(plan)).toContain("10 days left");
    expect(planMessage(plan)).not.toContain("not enough time");
    expect(planMessage({ ...plan, over_capacity: true })).toContain("not enough time");
    expect(planMessage({ ...plan, days_left: 0, over_capacity: true })).toContain("due today");
    expect(planMessage({ ...plan, days_left: 1 })).toContain("1 day left");
  });
});

describe("cardPosition", () => {
  it("clamps and handles no cards", () => {
    expect(cardPosition(0, 3)).toBe("1 of 3");
    expect(cardPosition(9, 3)).toBe("3 of 3");
    expect(cardPosition(0, 0)).toBe("no cards");
  });
});
