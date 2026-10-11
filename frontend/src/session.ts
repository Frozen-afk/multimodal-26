// The signed-in session of this tab. Each tab signs in on its own, so two tabs of one browser can hold two accounts.
// The access token lives in memory only; the refresh token is kept in sessionStorage, which belongs to this tab alone:
// it survives a reload of the tab (one refresh call restores the session) but a new tab starts signed out. Unlike the
// httpOnly cookie used before, script running in the page could read it, so the page must stay free of injected script.
// Media URLs (<img>, <video>, pdf.js, downloads) cannot send a header: they carry a read-only media token instead.
// Tabs tell each other about sign-out, which ends every session of that user, through a BroadcastChannel.

import { refreshDelay } from "./authLogic";

export interface User {
  id: number; username: string; display_name: string; student_id: number | null;
  course_id: number | null; voice_language: "auto" | "en" | "hi";   // workspace preferences, kept by the server
}
interface AuthResponse {
  access_token: string; token_type: string; expires_in: number; refresh_token: string;
  media_token: string; media_expires_in: number; user: User;
}

export type SessionState = { status: "loading" } | { status: "anonymous" } | { status: "signed-in"; user: User };

const REFRESH_KEY = "refresh_token";

let state: SessionState = { status: "loading" };
let accessToken: string | null = null;
let mediaToken: string | null = null;
let mediaRenewAt = 0;
let renewAt = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let inflight: Promise<boolean> | null = null;
const listeners = new Set<() => void>();
const channel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("auth");

type TabMessage = { type: "signed-out"; userId: number };

channel?.addEventListener("message", (e: MessageEvent<TabMessage>) => {
  // Signing out revokes every session of that user on the server; tabs of other users are not affected.
  if (e.data?.type === "signed-out" && state.status === "signed-in" && state.user.id === e.data.userId) forget();
});

function stored(): string | null {
  try { return sessionStorage.getItem(REFRESH_KEY); } catch { return null; }
}

function store(token: string | null): void {
  try {
    if (token) sessionStorage.setItem(REFRESH_KEY, token);
    else sessionStorage.removeItem(REFRESH_KEY);
  } catch { /* storage blocked: the session lasts until this page is reloaded */ }
}

function set(next: SessionState) {
  state = next;
  listeners.forEach((l) => l());
}

function clear() {
  accessToken = null;
  mediaToken = null;
  clearTimeout(timer);
  set({ status: "anonymous" });
}

/** Signed out for good: the stored refresh token is dropped too. */
function forget() {
  store(null);
  clear();
}

function accept(r: AuthResponse) {
  const sameUser = state.status === "signed-in" && state.user.id === r.user.id;
  store(r.refresh_token);
  accessToken = r.access_token;
  // Keep the media token while it has at least half its life left, so the URL of a playing video or an open PDF does
  // not change under it on every renewal.
  if (!mediaToken || !sameUser || Date.now() >= mediaRenewAt) {
    mediaToken = r.media_token;
    mediaRenewAt = Date.now() + r.media_expires_in * 500;
  }
  clearTimeout(timer);
  const delay = refreshDelay(r.expires_in);
  renewAt = Date.now() + delay;
  timer = setTimeout(() => void refresh(), delay);
  set({ status: "signed-in", user: r.user });
}

export const session = {
  get: (): SessionState => state,
  token: (): string | null => accessToken,
  mediaToken: (): string | null => mediaToken,
  subscribe(l: () => void): () => void {
    listeners.add(l);
    return () => { listeners.delete(l); };
  },
};

export class AuthFailure extends Error {
  constructor(public status: number, message: string, public retryAfter: number | null = null) { super(message); }
}

async function post(path: string, body?: unknown): Promise<Response> {
  return fetch(`/api/auth/${path}`, {
    method: "POST", credentials: "omit",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

async function detail(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg?: string }) => d.msg ?? "").filter(Boolean).join("; ");
  } catch { /* non-JSON error body */ }
  return res.statusText || "request failed";
}

async function signIn(path: "login" | "register", body: unknown): Promise<User> {
  let res: Response;
  try { res = await post(path, body); } catch { throw new AuthFailure(0, "Cannot reach the server. Check your connection."); }
  if (!res.ok) {
    const retry = Number(res.headers.get("Retry-After"));
    throw new AuthFailure(res.status, await detail(res), Number.isFinite(retry) && retry > 0 ? retry : null);
  }
  const data = (await res.json()) as AuthResponse;
  accept(data);
  return data.user;
}

/** Renew the access token from this tab's refresh token. Concurrent callers share one request. False = signed out. */
export function refresh(): Promise<boolean> {
  inflight ??= (async () => {
    const token = stored();
    if (!token) { clear(); return false; }
    try {
      const res = await post("refresh", { refresh_token: token });
      if (res.ok) { accept((await res.json()) as AuthResponse); return true; }
      if (res.status === 401 || res.status === 422) forget();
      else if (state.status === "loading") clear();   // server error on first load: show the sign-in page
      return false;
    } catch {
      if (state.status === "loading") clear();          // offline on first load
      return false;
    } finally { inflight = null; }
  })();
  return inflight;
}

export const login = (username: string, password: string) => signIn("login", { username, password });

export const register = (f: { username: string; displayName: string; password: string; confirm: string }) =>
  signIn("register", { username: f.username, display_name: f.displayName.trim(), password: f.password,
                       confirm_password: f.confirm });

/** The signed-in user as the server now returns it (after a preference change). */
export function updateUser(user: User): void {
  if (state.status === "signed-in" && state.user.id === user.id) set({ status: "signed-in", user });
}

/** Ends every session of this user on the server (all tabs and devices), then this tab and the user's other tabs. */
export async function logout(): Promise<void> {
  const token = stored();
  const userId = state.status === "signed-in" ? state.user.id : null;
  if (token) try { await post("logout", { refresh_token: token }); } catch { /* signed out locally regardless */ }
  forget();
  if (userId !== null) channel?.postMessage({ type: "signed-out", userId } satisfies TabMessage);
}

/** A sleeping or throttled tab may have missed the renewal timer: renew now if it is due. */
export function resumeIfStale(): void {
  if (state.status === "signed-in" && Date.now() >= renewAt) void refresh();
}
