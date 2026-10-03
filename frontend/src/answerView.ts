// How a tutor answer is laid out. Pure, so the provenance rules are tested without a browser.
import type { Answer, Claim } from "./api";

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
