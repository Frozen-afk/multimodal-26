// How a tutor answer is laid out. Pure, so the provenance rules are tested without a browser.
import type { Answer, Citation, Claim, SectionType } from "./api";

export interface Section { heading: string; claims: Claim[] }

/** Consecutive claims under the same heading form one section; "" = no heading. Order is never changed. */
export function sections(claims: Claim[]): Section[] {
  const out: Section[] = [];
  for (const c of claims) {
    const heading = c.section ?? "";
    const last = out[out.length - 1];
    if (last && last.heading === heading) last.claims.push(c);
    else out.push({ heading, claims: [c] });
  }
  return out;
}

export interface Layout {
  course: Claim[];      // "From your course material": verified, cited
  extra: Claim[];       // "Additional explanation": general knowledge next to course claims, never cited
  beyond: Claim[];      // "Outside course scope": the course does not cover the question; general knowledge only
  offTopic: boolean;    // refused as outside the course
}

/** Where each claim goes. A claim is shown in exactly one block, chosen by its kind and the answer's category. */
export function layout(a: Answer): Layout {
  const outside = a.claims.filter((c) => c.kind === "outside");
  const related = a.category === "course_related";
  return {
    course: a.claims.filter((c) => c.kind === "source"),
    extra: related ? [] : outside,
    beyond: related ? outside : [],
    offTopic: a.refused && a.category === "off_topic",
  };
}

/** Label for a block of general-knowledge claims: every claim of an enriched answer passed a separate model check;
 *  a strict answer's outside claims (level 0) did not, and the label does not say so. */
export function checked(claims: Claim[]): string {
  const level = Math.min(...claims.map((c) => c.verification_level));
  return claims.length > 0 && level > 0 ? ` and checked by a second model (verification level ${level})` : "";
}

/** Heading of each lesson part. The part is typed by the backend; the wording is the frontend's. */
export const SECTION_LABELS: Record<SectionType, string> = {
  direct_answer: "Short answer", prerequisite_bridge: "What you need first", intuition: "The idea", core_explanation: "Explanation",
  working_steps: "Step by step", examples: "Example", equations: "Equations", diagram_walkthroughs: "Reading the diagram",
  comparisons: "Compared with", limitations: "Limits", common_confusions: "Common confusions", exam_summary: "For the exam",
  next_topics: "What to study next",
};

/** The claims of one block as connected prose: one paragraph, or a numbered list for working steps (`start` = steps
 *  already shown in the part). The claim texts are joined, never rewritten. */
export function prose(type: SectionType, texts: string[], start = 0): string {
  return type === "working_steps" ? texts.map((t, i) => `${start + i + 1}. ${t}`).join("\n") : texts.join(" ");
}

/** Course figures of the answer that no walkthrough already shows next to its explanation. */
export function otherDiagrams(a: Answer): Citation[] {
  const walked = new Set((a.lesson?.sections ?? []).flatMap((s) => s.diagrams.map((d) => d.figure.unit_id)));
  return a.diagrams.filter((d) => !walked.has(d.unit_id));
}
