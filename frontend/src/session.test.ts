import { afterEach, beforeEach, expect, test, vi } from "vitest";

// Each test loads a fresh copy of the module: one copy with its own sessionStorage is one browser tab.

const user = (id: number) => ({ id, username: `u${id}`, display_name: `U${id}`, student_id: id, course_id: null,
                                voice_language: "auto" as const });
const auth = (id: number, n: number) => ({ access_token: `access-${id}-${n}`, token_type: "bearer", expires_in: 1800,
  refresh_token: `refresh-${id}-${n}`, media_token: `media-${id}-${n}`, media_expires_in: 86400, user: user(id) });

let calls: { path: string; body: unknown }[];
let replies: Response[];

function storage(): Storage {
  const m = new Map<string, string>();
  return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => void m.set(k, v), removeItem: (k) => void m.delete(k),
           clear: () => m.clear(), key: () => null, get length() { return m.size; } };
}

async function tab(tabStorage = storage()) {
  vi.stubGlobal("sessionStorage", tabStorage);
  vi.resetModules();
  return { storage: tabStorage, session: await import("./session"), api: await import("./api") };
}

const ok = (body: unknown) => new Response(JSON.stringify(body), { status: 200 });

beforeEach(() => {
  calls = [];
  replies = [];
  vi.stubGlobal("BroadcastChannel", undefined);
  vi.stubGlobal("fetch", vi.fn(async (path: string, init: RequestInit) => {
    calls.push({ path, body: init.body ? JSON.parse(init.body as string) : undefined });
    return replies.shift() ?? new Response("{}", { status: 500 });
  }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

test("a new tab starts signed out without asking the server", async () => {
  const { session } = await tab();
  expect(await session.refresh()).toBe(false);
  expect(session.session.get()).toEqual({ status: "anonymous" });
  expect(calls).toEqual([]);
});

test("signing in keeps the refresh token in this tab, and a reload restores the same account", async () => {
  const first = await tab();
  replies.push(ok(auth(1, 0)));
  await first.session.login("u1", "pw");
  expect(first.storage.getItem("refresh_token")).toBe("refresh-1-0");
  expect(first.session.session.token()).toBe("access-1-0");

  const reloaded = await tab(first.storage);   // same tab storage, fresh page
  replies.push(ok(auth(1, 1)));
  expect(await reloaded.session.refresh()).toBe(true);
  expect(calls.at(-1)).toEqual({ path: "/api/auth/refresh", body: { refresh_token: "refresh-1-0" } });
  expect(reloaded.storage.getItem("refresh_token")).toBe("refresh-1-1");   // rotated
  expect(reloaded.session.session.get()).toMatchObject({ status: "signed-in", user: { id: 1 } });
});

test("two tabs hold two accounts", async () => {
  const a = await tab();
  replies.push(ok(auth(1, 0)));
  await a.session.login("u1", "pw");
  const b = await tab();
  replies.push(ok(auth(2, 0)));
  await b.session.login("u2", "pw");
  expect(a.session.session.get()).toMatchObject({ user: { id: 1 } });
  expect(b.session.session.get()).toMatchObject({ user: { id: 2 } });
  expect([a.storage.getItem("refresh_token"), b.storage.getItem("refresh_token")]).toEqual(["refresh-1-0", "refresh-2-0"]);
});

test("media URLs carry the media token, which stays the same across renewals until half its life is gone", async () => {
  vi.useFakeTimers();
  const { session, api } = await tab();
  expect(api.api.imageUrl(5)).toBe("/api/units/5/image");   // signed out: no token
  replies.push(ok(auth(1, 0)));
  await session.login("u1", "pw");
  expect(api.api.fileUrl(3)).toBe("/api/sources/3/file?media_token=media-1-0");
  expect(api.mediaUrl("/api/x?a=1")).toBe("/api/x?a=1&media_token=media-1-0");
  replies.push(ok(auth(1, 1)));
  await session.refresh();
  expect(api.api.imageUrl(5)).toBe("/api/units/5/image?media_token=media-1-0");   // a playing video keeps its URL
  vi.setSystemTime(Date.now() + 12 * 3600 * 1000);   // half of the 24 h media lifetime
  replies.push(ok(auth(1, 2)));
  await session.refresh();
  expect(api.api.imageUrl(5)).toBe("/api/units/5/image?media_token=media-1-2");
});

test("a rejected refresh token signs the tab out and is forgotten", async () => {
  const { session, storage: s } = await tab();
  replies.push(ok(auth(1, 0)));
  await session.login("u1", "pw");
  replies.push(new Response(JSON.stringify({ detail: "session revoked" }), { status: 401 }));
  expect(await session.refresh()).toBe(false);
  expect(session.session.get()).toEqual({ status: "anonymous" });
  expect(s.getItem("refresh_token")).toBeNull();
});

test("a server error keeps the stored token so a later renewal can still succeed", async () => {
  const { session, storage: s } = await tab();
  replies.push(ok(auth(1, 0)));
  await session.login("u1", "pw");
  replies.push(new Response("{}", { status: 502 }));
  expect(await session.refresh()).toBe(false);
  expect(session.session.get()).toMatchObject({ status: "signed-in" });
  expect(s.getItem("refresh_token")).toBe("refresh-1-0");
});

test("logging out sends this tab's token and forgets it", async () => {
  const { session, storage: s } = await tab();
  replies.push(ok(auth(1, 0)));
  await session.login("u1", "pw");
  replies.push(ok({ ok: true }));
  await session.logout();
  expect(calls.at(-1)).toEqual({ path: "/api/auth/logout", body: { refresh_token: "refresh-1-0" } });
  expect(session.session.get()).toEqual({ status: "anonymous" });
  expect(s.getItem("refresh_token")).toBeNull();
});
