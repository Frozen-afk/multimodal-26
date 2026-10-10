// The signed-in session. The access token lives in memory only (never in storage, so injected script on another load
// cannot pick it up later); the refresh token is an httpOnly cookie the browser sends to /api/auth/* alone. On a reload
// the session is restored with one refresh call. Tabs tell each other about sign-out through a BroadcastChannel.

import { refreshDelay } from "./authLogic";

export interface User {
  id: number; username: string; display_name: string; student_id: number | null;
  course_id: number | null; voice_language: "auto" | "en" | "hi";   // workspace preferences, kept by the server
}
interface AuthResponse { access_token: string; token_type: string; expires_in: number; user: User }

export type SessionState = { status: "loading" } | { status: "anonymous" } | { status: "signed-in"; user: User };

// Cookie-authenticated auth calls carry this header: a cross-site form cannot send it (backend _require_xhr).
const XHR = { "X-Requested-With": "XMLHttpRequest" };

let state: SessionState = { status: "loading" };
let accessToken: string | null = null;
let renewAt = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let inflight: Promise<boolean> | null = null;
const listeners = new Set<() => void>();
const channel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("auth");

channel?.addEventListener("message", (e) => {
  if (e.data === "signed-out") clear();
  else if (e.data === "signed-in" && state.status !== "signed-in") void refresh();
});

function set(next: SessionState) {
  state = next;
  listeners.forEach((l) => l());
}

function clear() {
  accessToken = null;
  clearTimeout(timer);
  set({ status: "anonymous" });
}

function accept(r: AuthResponse) {
  accessToken = r.access_token;
  clearTimeout(timer);
  const delay = refreshDelay(r.expires_in);
  renewAt = Date.now() + delay;
  timer = setTimeout(() => void refresh(), delay);   // also keeps the media cookie fresh
  set({ status: "signed-in", user: r.user });
}

export const session = {
  get: (): SessionState => state,
  token: (): string | null => accessToken,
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
    method: "POST", credentials: "same-origin",
    headers: body === undefined ? XHR : { ...XHR, "Content-Type": "application/json" },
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
  channel?.postMessage("signed-in");
  return data.user;
}

/** Renew the access token from the refresh cookie. Concurrent callers share one request. False = signed out. */
export function refresh(): Promise<boolean> {
  inflight ??= (async () => {
    try {
      const res = await post("refresh");
      if (res.ok) { accept((await res.json()) as AuthResponse); return true; }
      if (res.status === 401 || res.status === 403) clear();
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

/** Ends every session of this user on the server, then this tab and the other open tabs. */
/** The signed-in user as the server now returns it (after a preference change). */
export function updateUser(user: User): void {
  if (state.status === "signed-in" && state.user.id === user.id) set({ status: "signed-in", user });
}

export async function logout(): Promise<void> {
  try { await post("logout"); } catch { /* signed out locally regardless */ }
  clear();
  channel?.postMessage("signed-out");
}

/** A sleeping or throttled tab may have missed the renewal timer: renew now if it is due. */
export function resumeIfStale(): void {
  if (state.status === "signed-in" && Date.now() >= renewAt) void refresh();
}
