import { describe, expect, it } from "vitest";
import type { Answer, ChatTurn, Course, Source } from "./api";
import { activeSources, chatKey, chatStore, fromServer, scopeLabel, waitingOnServer } from "./chatStore";

const answer = { refused: false, claims: [], citations: [] } as unknown as Answer;
const src = (id: number, state: Source["state"] = "ready"): Source => ({ id, kind: "pdf", filename: `s${id}.pdf`, state, job: null });
const course = (sources: Source[]) => ({ id: 1, sources }) as unknown as Course;
const saved = (id: number, status: ChatTurn["status"] = "answered", error: string | null = null): ChatTurn =>
  ({ id, question: `q${id}`, response_mode: "deep", sources: [{ id: 2, filename: "s2.pdf" }], status,
     answer: status === "answered" ? answer : null, error });

describe("the saved conversation", () => {
  it("is shown as the server kept it", () => {
    expect(fromServer(saved(5))).toEqual({ id: 5, q: "q5", mode: "deep", sources: [{ id: 2, filename: "s2.pdf" }], a: answer, saved: true });
    expect(fromServer(saved(6, "failed", "interrupted")).error).toBe("interrupted");
    const p = fromServer(saved(7, "pending"));
    expect(p.a ?? p.error).toBeUndefined();
  });

  it("restores the sources the last question was asked about", async () => {
    const key = chatKey(9, 1);
    await chatStore.load(key, 1, async () => [saved(1)]);
    expect(chatStore.get(key).sourceIds).toEqual([2]);
  });

  it("shows a question asked before a reload as pending until the server has answered it", async () => {
    const key = chatKey(9, 2);
    await chatStore.load(key, 2, async () => [saved(1), saved(2, "pending")]);
    expect(waitingOnServer(chatStore.get(key))).toBe(true);
    await chatStore.refresh(key, 2, async () => { throw new Error("down"); });   // an outage keeps waiting
    expect(waitingOnServer(chatStore.get(key))).toBe(true);
    await chatStore.refresh(key, 2, async () => [saved(1), saved(2)]);
    expect(waitingOnServer(chatStore.get(key))).toBe(false);
    expect(chatStore.get(key).turns[1].a).toBe(answer);
  });

  it("is fetched once per page load, and again after a failure", async () => {
    const key = chatKey(1, 1);
    let calls = 0;
    const fail = async () => { calls++; throw new Error("down"); };
    await chatStore.load(key, 1, fail);
    expect(chatStore.get(key).status).toBe("failed");
    const ok = async () => { calls++; return [saved(1), saved(2)]; };
    await chatStore.load(key, 1, ok);
    await chatStore.load(key, 1, ok);
    expect(calls).toBe(2);
    expect(chatStore.get(key)).toMatchObject({ status: "ready", turns: [{ id: 1 }, { id: 2 }] });
  });

  it("keeps an answer that lands while the chat page is not shown, and the draft and scope", async () => {
    const key = chatKey(1, 2);
    await chatStore.load(key, 2, async () => []);
    chatStore.update(key, (c) => ({ ...c, draft: "half a question", sourceIds: [3] }));
    const id = chatStore.start(key, { q: "why?", mode: "brief", sources: [] });
    expect(id).toBeLessThan(0);
    chatStore.settle(key, id, { a: answer });
    expect(chatStore.get(key)).toMatchObject({ draft: "half a question", sourceIds: [3], turns: [{ q: "why?", a: answer }] });
  });

  it("is cleared on the server before the page", async () => {
    const key = chatKey(1, 3);
    await chatStore.load(key, 3, async () => [saved(1)]);
    await expect(chatStore.clear(key, 3, async () => { throw new Error("down"); })).rejects.toThrow("down");
    expect(chatStore.get(key).turns).toHaveLength(1);
    const sent: number[] = [];
    await chatStore.clear(key, 3, async (cid) => { sent.push(cid); });
    expect(sent).toEqual([3]);
    expect(chatStore.get(key).turns).toEqual([]);
  });

  it("keeps each account's and course's copy apart and drops an account's on sign-out", async () => {
    await chatStore.load(chatKey(2, 1), 1, async () => [saved(1)]);
    await chatStore.load(chatKey(3, 1), 1, async () => [saved(9)]);
    expect(chatStore.get(chatKey(2, 2)).turns).toEqual([]);
    chatStore.forget(2);
    expect(chatStore.get(chatKey(2, 1)).status).toBe("loading");   // fetched again from the server next time
    expect(chatStore.get(chatKey(3, 1)).turns[0].id).toBe(9);
  });

  it("never touches browser storage", async () => {
    const before = typeof localStorage === "undefined" ? 0 : localStorage.length;
    await chatStore.load(chatKey(4, 1), 1, async () => [saved(1)]);
    chatStore.update(chatKey(4, 1), (c) => ({ ...c, draft: "x" }));
    expect(typeof localStorage === "undefined" ? 0 : localStorage.length).toBe(before);
  });
});

describe("source scope", () => {
  it("keeps only chosen sources that are still ready", () => {
    const c = course([src(1), src(2), src(3, "retired"), src(4, "processing")]);
    expect(activeSources([2, 3, 4, 99], c)).toEqual([{ id: 2, filename: "s2.pdf" }]);
    expect(activeSources([3], c)).toEqual([]);   // nothing left: ask all sources
    expect(activeSources([1], null)).toEqual([]);
  });

  it("labels the scope", () => {
    expect(scopeLabel([])).toBe("Whole course");
    expect(scopeLabel([{ filename: "a.pdf" }])).toBe("a.pdf");
    expect(scopeLabel([{ filename: "a.pdf" }, { filename: "b.pdf" }])).toBe("2 materials");
  });
});
