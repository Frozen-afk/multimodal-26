import { describe, expect, it } from "vitest";
import { passwordProblem, passwordStrength, refreshDelay, safeNext, usernameProblem, validateRegister } from "./authLogic";

const form = { username: "asha_1", displayName: "Asha", password: "correct-horse-1", confirm: "correct-horse-1" };

describe("registration rules (mirror the backend)", () => {
  it("accepts a valid form", () => {
    expect(validateRegister(form)).toEqual({});
  });
  it("rejects bad usernames", () => {
    expect(usernameProblem("ab")).not.toBeNull();
    expect(usernameProblem("a b c")).not.toBeNull();
    expect(usernameProblem("a".repeat(51))).not.toBeNull();
    expect(usernameProblem("ok_name9")).toBeNull();
  });
  it("rejects weak passwords", () => {
    expect(passwordProblem("short1")).toMatch(/8/);
    expect(passwordProblem("onlyletters")).toMatch(/digit/);
    expect(passwordProblem("12345678")).toMatch(/letter/);
    expect(passwordProblem("x1".repeat(40))).toMatch(/72/);
    expect(passwordProblem("é1".repeat(30))).toMatch(/72/);           // 90 bytes in UTF-8, though only 60 characters
    expect(passwordProblem("Asha12345", "asha12345")).toMatch(/username/);
  });
  it("reports mismatch, blanks and an empty display name", () => {
    expect(validateRegister({ ...form, confirm: "other-12345" }).confirm).toMatch(/match/);
    expect(validateRegister({ ...form, displayName: "   " }).displayName).toBeTruthy();
    expect(Object.keys(validateRegister({ username: "", displayName: "", password: "", confirm: "" })).sort())
      .toEqual(["confirm", "displayName", "password", "username"]);
  });
  it("rates strength from 0 to 4", () => {
    expect(passwordStrength("")).toBe(0);
    expect(passwordStrength("abc")).toBeLessThanOrEqual(1);
    expect(passwordStrength("Correct-Horse-Battery-9")).toBe(4);
  });
});

describe("safeNext (no open redirect)", () => {
  it("keeps same-origin paths", () => {
    expect(safeNext("/dashboard")).toBe("/dashboard");
    expect(safeNext("/report/3?x=1")).toBe("/report/3?x=1");
  });
  it("falls back to the library for anything else", () => {
    for (const bad of [null, "", "https://evil.example", "//evil.example", "/\\evil.example", "javascript:alert(1)",
                       "/login", "/register?next=/x"]) {
      expect(safeNext(bad)).toBe("/");
    }
  });
});

describe("refreshDelay", () => {
  it("renews a minute early, but not in a tight loop", () => {
    expect(refreshDelay(1800)).toBe(1740_000);
    expect(refreshDelay(30)).toBe(10_000);
  });
});
