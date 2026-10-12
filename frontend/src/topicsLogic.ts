// Pure helpers of the Topics page (tested in topicsLogic.test.ts).
import type { Answer, Citation, Claim, TopicNode, TopicPlace, TopicsOut } from "./api";
import { fmtTime } from "./citation";

/** The sentences of a summary in reading order, split by provenance: course sentences (with the citations they rest on,
 *  numbered as in the answer) and general-knowledge sentences, which passed the fact check but are not course material. */
export function summaryParts(a: Answer): { course: { claim: Claim; cites: { c: Citation; n: number }[] }[]; extra: Claim[] } {
  const byId = new Map(a.citations.map((c, i) => [c.unit_id, { c, n: i + 1 }]));
  const course = a.claims.filter((c) => c.kind === "source")
    .map((claim) => ({ claim, cites: claim.citation_ids.map((u) => byId.get(u)).filter((x) => x != null) }));
  return { course, extra: a.claims.filter((c) => c.kind === "outside") };
}

/** "pages 3, 5, 7" / "slides 2–4" / "from 3:12": where a concept is in one file. Runs of pages are joined. */
export function placeLabel(p: TopicPlace): string {
  if (p.kind === "video") return p.t_start != null ? `from ${fmtTime(p.t_start)}` : "video";
  if (p.pages.length === 0) return "";
  const runs: string[] = [];
  let start = p.pages[0], prev = p.pages[0];
  for (const n of [...p.pages.slice(1), Number.NaN]) {
    if (n === prev + 1) { prev = n; continue; }
    runs.push(start === prev ? String(start) : `${start}–${prev}`);
    start = prev = n;
  }
  const word = p.kind === "pptx" ? "slide" : "page";
  return `${word}${p.pages.length === 1 ? "" : "s"} ${runs.join(", ")}`;
}

/** Topics whose name or any concept name (or alias in the definition) matches `q`; a matching topic keeps all its
 *  concepts, otherwise only the matching ones. An empty query keeps everything. */
export function filterTopics(topics: TopicNode[], q: string): TopicNode[] {
  const needle = q.trim().toLowerCase();
  if (!needle) return topics;
  const hit = (s: string) => s.toLowerCase().includes(needle);
  return topics.flatMap((t) => {
    if (hit(t.name)) return [t];
    const concepts = t.concepts.filter((c) => hit(c.name) || hit(c.definition));
    return concepts.length ? [{ ...t, concepts }] : [];
  });
}

/** "12 of 40 summaries written" while the job runs. */
export function writingLabel(t: TopicsOut): string {
  const total = t.topics.reduce((n, x) => n + (x.id === 0 ? 0 : 1) + x.concepts.length, 0);
  return `${Math.round(t.progress * total)} of ${total} summaries written`;
}

/** The question the "Ask about this" button puts in the tutor's box. */
export const askAbout = (name: string): string => `Explain ${name} in detail, with an example.`;
