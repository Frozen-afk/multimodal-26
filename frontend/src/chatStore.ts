// The tutor conversation of the signed-in account, per course. The server keeps it (chat_messages, GET
// /courses/{id}/chat): nothing is written to browser storage. This module holds the copy the chat page shows, outside
// the Chat component, so leaving the page keeps the draft and source choice, and a question still running when the page
// is left gets its answer here when it lands. A reload or another device loads the conversation from the server again;
// a question the server is still answering then shows as pending until `refresh` finds its answer.

import { api, type Answer, type ChatTurn, type Course } from "./api";

export type Mode = "brief" | "deep";
/** One question and its answer. `sources` is the scope it was asked in: empty = all of the course's material. */
export interface Turn {
  id: number; q: string; mode: Mode; sources: { id: number; filename: string }[]; a?: Answer; error?: string;
  saved?: boolean;   // from the server (its id is the server's); a pending saved turn is answered by another request
}
/** `sourceIds` is the scope the next question is asked in: empty = all sources. */
export interface Conversation {
  status: "loading" | "ready" | "failed"; turns: Turn[]; draft: string; voiceId: number | null; mode: Mode; sourceIds: number[];
}

export const EMPTY: Conversation = { status: "loading", turns: [], draft: "", voiceId: null, mode: "brief", sourceIds: [] };

export const chatKey = (userId: number, courseId: number): string => `${userId}:${courseId}`;

export const pending = (t: Turn): boolean => !t.a && !t.error;

/** A turn as the server saved it. */
export function fromServer(t: ChatTurn): Turn {
  const turn: Turn = { id: t.id, q: t.question, mode: t.response_mode, sources: t.sources, saved: true };
  if (t.status === "answered" && t.answer) turn.a = t.answer;
  else if (t.status !== "pending") turn.error = t.error ?? "This question has no answer. Ask it again.";
  return turn;
}

/** True while a saved question is still being answered by the server: the page polls `refresh` until it is not. */
export const waitingOnServer = (c: Conversation): boolean => c.turns.some((t) => t.saved && pending(t));

/** The ready sources the next question is scoped to. A chosen source that was removed (or is not ready) is ignored;
 *  if none of the chosen ones is left, the question goes to all sources (an empty list). */
export function activeSources(sourceIds: number[], course: Course | null): { id: number; filename: string }[] {
  if (!course) return [];
  return course.sources.filter((s) => s.state === "ready" && sourceIds.includes(s.id)).map(({ id, filename }) => ({ id, filename }));
}

export function scopeLabel(sources: { filename: string }[]): string {
  return sources.length === 0 ? "Whole course" : sources.length === 1 ? sources[0].filename : `${sources.length} materials`;
}

const cache = new Map<string, Conversation>();
const listeners = new Set<() => void>();
let nextId = -1;   // turns asked in this page load; negative, so they never meet a server id

export const chatStore = {
  subscribe(l: () => void): () => void {
    listeners.add(l);
    return () => { listeners.delete(l); };
  },
  get(key: string): Conversation {
    return cache.get(key) ?? EMPTY;
  },
  update(key: string, f: (c: Conversation) => Conversation): void {
    cache.set(key, f(chatStore.get(key)));
    listeners.forEach((l) => l());
  },
  /** Fetch the saved conversation once per page load (again after a failure). The next question is asked about the
   *  sources the last one was. */
  async load(key: string, courseId: number, fetch = api.chatHistory): Promise<void> {
    const c = cache.get(key);
    if (c && c.status !== "failed") return;
    chatStore.update(key, (x) => ({ ...x, status: "loading" }));
    try {
      const saved = (await fetch(courseId)).map(fromServer);
      const last = saved.at(-1)?.sources.map((s) => s.id) ?? [];
      chatStore.update(key, (x) => ({ ...x, status: "ready", turns: saved, sourceIds: c ? x.sourceIds : last }));
    } catch {
      chatStore.update(key, (x) => ({ ...x, status: "failed" }));
    }
  },
  /** Fetch the saved conversation again, for a question the server was still answering. The server has every
   *  question (each is saved before it is answered), so its list replaces this one. */
  async refresh(key: string, courseId: number, fetch = api.chatHistory): Promise<void> {
    if (chatStore.get(key).status !== "ready") return;
    let saved: Turn[];
    try { saved = (await fetch(courseId)).map(fromServer); } catch { return; }   // try again on the next tick
    chatStore.update(key, (c) => ({ ...c, turns: saved }));
  },
  /** Append a pending turn and return its id; `settle` fills it in later, even if the chat page is no longer shown. */
  start(key: string, turn: Omit<Turn, "id">): number {
    const id = nextId--;
    chatStore.update(key, (c) => ({ ...c, turns: [...c.turns, { ...turn, id }] }));
    return id;
  },
  settle(key: string, id: number, result: { a: Answer } | { error: string }): void {
    chatStore.update(key, (c) => ({ ...c, turns: c.turns.map((t) => (t.id === id ? { ...t, ...result } : t)) }));
  },
  /** Start over: the server forgets the conversation (also as tutor history), then the page does. */
  async clear(key: string, courseId: number, send = api.clearChat): Promise<void> {
    await send(courseId);
    chatStore.update(key, (c) => ({ ...c, turns: [] }));
  },
  /** Drop an account's in-memory copies (on sign-out). The server copy stays. */
  forget(userId: number): void {
    for (const k of [...cache.keys()]) if (k.startsWith(`${userId}:`)) cache.delete(k);
    listeners.forEach((l) => l());
  },
};
