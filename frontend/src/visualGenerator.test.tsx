import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import type { Answer } from "./api";
import { VisualGenerator } from "./Chat";

const answer: Answer = {
  answer_id: 8, refused: false, refusal_reason: null, outside_knowledge_enabled: true,
  category: "course_supported", verification_level: 3,
  claims: [{ text: "Points form clusters.", kind: "source", citation_ids: [4], section: "core_explanation",
             verification_level: 3, original_text: null }],
  citations: [], nearest: [], diagrams: [], lesson: null, translated_to: null,
  translation_failed: false, micro_check: null, visual_available: true,
};

test("visual generation is offered only for a supported answer with a configured local model", () => {
  const show = (a: Answer) => renderToStaticMarkup(<VisualGenerator a={a} onOpen={() => {}} />);
  expect(show(answer)).toContain("Generate visual");
  expect(show({ ...answer, visual_available: false })).toBe("");
  expect(show({ ...answer, claims: [] })).toBe("");
  expect(show({ ...answer, answer_id: null })).toBe("");
});
