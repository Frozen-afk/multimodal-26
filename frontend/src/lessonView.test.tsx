import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { otherDiagrams, prose, SECTION_LABELS } from "./answerView";
import type { Answer, Citation, Claim, LessonSection, MathBlock } from "./api";
import { LessonView, mathHtml, MathView } from "./Lesson";

const claim = (kind: Claim["kind"], text: string, citation_ids: number[] = [], section = "core_explanation"): Claim =>
  ({ text, kind, section, citation_ids, verification_level: 3, original_text: null });
const cite = (unit_id: number, over: Partial<Citation> = {}): Citation => ({
  unit_id, origin: "source", modality: "text", image_kind: null, source_id: 1, source_kind: "pdf", filename: "notes.pdf", page: unit_id,
  bbox: [0, 0, 1, 1], t_start: null, t_end: null, excerpt: "excerpt", linked: [], ...over,
});
const part = (type: LessonSection["type"], over: Partial<LessonSection> = {}): LessonSection =>
  ({ type, blocks: [], equations: [], diagrams: [], repaired: false, ...over });
const answer = (over: Partial<Answer>): Answer => ({
  answer_id: 1, refused: false, refusal_reason: null, outside_knowledge_enabled: true, category: "course_supported",
  verification_level: 3, claims: [], citations: [], nearest: [], diagrams: [], lesson: null, translated_to: null,
  translation_failed: false, micro_check: null, ...over,
});
const math = (latex: string | null, over: Partial<MathBlock> = {}): MathBlock =>
  ({ claim: 0, latex, mode: "display", explanation: "In words: it shrinks.", symbols: [], status: "valid", repair_run_id: null, ...over });
const show = (a: Answer, english = false) => renderToStaticMarkup(<LessonView a={a} english={english} onOpen={() => {}} />);
const mathOut = (m: MathBlock) => renderToStaticMarkup(<MathView m={m} />);

test("a broad lesson reads as connected sections with provenance kept apart and citations kept", () => {
  const a = answer({
    claims: [claim("source", "It is a method.", [7], "direct_answer"), claim("source", "It starts from a guess.", [7]),
             claim("source", "Then it improves the guess.", [9]), claim("outside", "This idea is old."), claim("outside", "Many fields use it."),
             claim("outside", "Do not confuse it with search.", [], "common_confusions")],
    citations: [cite(7), cite(9)],
    lesson: { repair_run_id: null, sections: [
      part("direct_answer", { blocks: [{ kind: "source", claims: [0] }] }),
      part("core_explanation", { blocks: [{ kind: "source", claims: [1, 2] }, { kind: "outside", claims: [3, 4] }] }),
      part("common_confusions", { blocks: [{ kind: "outside", claims: [5] }] })] },
  });
  const out = show(a);
  const order = ["Short answer", "Explanation", "Common confusions"].map((h) => out.indexOf(`<h3>${h}</h3>`));
  expect(order.every((i) => i >= 0) && order[0] < order[1] && order[1] < order[2]).toBe(true);
  // the claims of a block are one paragraph, not one box per sentence
  expect(out).toContain("<p>It starts from a guess. Then it improves the guess.</p>");
  expect(out).toContain("<p>This idea is old. Many fields use it.</p>");
  // additional knowledge is labelled and separate; it carries no chip, and the course prose keeps both of its chips
  const [course, extra] = out.split("<h3>Explanation</h3>")[1].split("<h3>Common confusions</h3>")[0].split('class="extra"');
  expect(course).toContain("[1] notes.pdf page 7");
  expect(course).toContain("[2] notes.pdf page 9");
  expect(extra).toContain("Additional knowledge, not from your course material and checked by a second model (verification level 3)");
  expect(extra).not.toContain("chip");
  expect(out.match(/class="extra"/g)?.length).toBe(2);
  expect(out).toContain('aria-label="Open notes.pdf page 7"');                    // citation navigation
});

test("a narrow answer is one short section: no empty parts, no additional-knowledge box", () => {
  const out = show(answer({
    claims: [claim("source", "It is 42.", [7], "direct_answer")], citations: [cite(7)],
    lesson: { repair_run_id: null, sections: [part("direct_answer", { blocks: [{ kind: "source", claims: [0] }] })] },
  }));
  expect(out.match(/<h3>/g)?.length).toBe(1);
  expect(out).toContain("<p>It is 42.</p>");
  expect(out).not.toMatch(/class="extra"|Outside course scope|class="math|class="walk"/);
  expect(show(answer({ lesson: null }))).toBe("");
  expect(Object.keys(SECTION_LABELS)).toHaveLength(13);
});

test("working steps are a numbered list that keeps counting across provenance blocks", () => {
  expect(prose("working_steps", ["Guess.", "Check."])).toBe("1. Guess.\n2. Check.");
  expect(prose("working_steps", ["Repeat."], 2)).toBe("3. Repeat.");
  expect(prose("intuition", ["A.", "B."])).toBe("A. B.");
  const out = show(answer({
    claims: [claim("source", "Guess.", [7]), claim("source", "Check.", [7]), claim("outside", "Repeat.")], citations: [cite(7)],
    lesson: { repair_run_id: null, sections: [part("working_steps", { blocks: [{ kind: "source", claims: [0, 1] }, { kind: "outside", claims: [2] }] })] },
  }));
  expect(out).toMatch(/<ol>\s*<li>Guess\.<\/li>\s*<li>Check\.<\/li>\s*<\/ol>/);
  expect(out).toMatch(/<ol start="3">\s*<li>Repeat\.<\/li>/);
});

test("a typed math block from the API renders with every backslash intact", () => {
  // The block exactly as the backend test `test_latex_block_survives_json_storage_and_the_api` receives it from POST /chat.
  const wire = '{"claim":0,"latex":"\\\\theta \\\\leftarrow \\\\theta - \\\\eta \\\\nabla L \\\\neq \\\\frac{\\\\alpha}{2} \\\\times \\\\beta","mode":"display",'
    + '"explanation":"Move against\\nthe slope.","symbols":[{"symbol":"\\\\theta","meaning":"the weights"},{"symbol":"\\\\nabla L","meaning":"the slope"}],'
    + '"status":"valid","repair_run_id":null}';
  const m: MathBlock = JSON.parse(wire);
  expect(m.latex).toBe("\\theta \\leftarrow \\theta - \\eta \\nabla L \\neq \\frac{\\alpha}{2} \\times \\beta");
  const out = mathOut(m);
  for (const glyph of ["θ", "←", "η", "∇", "≠", "α", "×", "β"]) expect(out).toContain(glyph);
  expect(out).toContain("katex-display");
  expect(out).not.toContain("katex-error");
  expect(out).toMatch(/Move against\s+the slope\./);
  expect(out).toMatch(/<dt>.*θ.*<\/dt><dd>the weights<\/dd>/);
  expect(out).toMatch(/<dt>.*∇.*<\/dt><dd>the slope<\/dd>/);
  expect(mathOut({ ...m, mode: "inline" })).not.toContain("katex-display");
});

test("a formula that cannot be shown falls back to its plain-language explanation", () => {
  // the server found no valid LaTeX (status fallback), or sent it unchecked and KaTeX rejects it here
  for (const m of [math(null, { status: "fallback" }), math("\\frac{a}{", { status: "unchecked" }), math("\\notacommand{x}"), math("$x$")]) {
    const out = mathOut(m);
    expect(out).toContain("In words: it shrinks.");
    expect(out).not.toMatch(/katex|frac|notacommand|\$x\$/);
  }
  expect(mathHtml("\\frac{a}{", true)).toBeNull();
  expect(mathHtml("x^2", false)).toContain("<msup>");
  // a symbol KaTeX cannot parse is shown as text, next to its meaning
  expect(mathOut(math("x", { symbols: [{ symbol: "\\frac{", meaning: "broken" }] }))).toContain("<dt>\\frac{</dt><dd>broken</dd>");
});

test("a diagram walkthrough sits beside its course figure, which is not listed twice", () => {
  const fig = cite(5, { origin: "derived", modality: "figure", image_kind: "figure", page: 2, excerpt: "A model's caption of the image." });
  const a = answer({
    claims: [claim("source", "walkthrough text", [5, 6], "diagram_walkthroughs")], citations: [fig, cite(6)], diagrams: [fig, cite(8, { origin: "derived", image_kind: "slide" })],
    lesson: { repair_run_id: null, sections: [part("diagram_walkthroughs", { diagrams: [{
      claim: 0, figure: fig, components: [{ label: "Encoder", role: "reads the input" }], flow: ["Input enters on the left.", "Output leaves on the right."],
      takeaway: "Follow the arrows from left to right." }] })] },
  });
  const out = show(a);
  expect(out).toContain("<h3>Reading the diagram</h3>");
  expect(out).toMatch(/class="walk"><figure class="diagram">.*<img src="\/api\/units\/5\/image"/);
  expect(out).toContain('aria-label="Open notes.pdf page 2"');
  expect(out).toContain("<dt>Encoder</dt><dd>reads the input</dd>");
  expect(out).toMatch(/<ol><li>Input enters on the left\.<\/li><li>Output leaves on the right\.<\/li><\/ol>/);
  expect(out).toContain("<strong>Takeaway:</strong> Follow the arrows from left to right.");
  expect(out).not.toContain("A model&#x27;s caption of the image.");              // the walkthrough replaces the caption, it does not repeat it
  expect(out).toContain("[1] notes.pdf page 2 · AI description of figure");        // the chip says what the unit is
  expect(out).toContain("[2] notes.pdf page 6");
  expect(otherDiagrams(a).map((d) => d.unit_id)).toEqual([8]);
});

test("a lesson the course does not back is one outside-scope box", () => {
  const out = show(answer({
    category: "course_related", claims: [claim("outside", "General fact.", [], "direct_answer"), claim("outside", "eq", [], "equations")],
    lesson: { repair_run_id: null, sections: [part("direct_answer", { blocks: [{ kind: "outside", claims: [0] }] }),
                                              part("equations", { equations: [math("x^2", { claim: 1 })] })] },
  }));
  expect(out).toContain("Outside course scope");
  expect(out).toContain("general knowledge and checked by a second model (verification level 3), beyond your course");
  expect(out).not.toMatch(/class="extra"|class="chip/);
  expect(out).toContain("<msup>");
});

test("model text is never markup: prose, formulas, explanations, labels and steps", () => {
  const evil = '<script>alert(1)</script><img src=x onerror=alert(1)>';
  const fig = cite(5, { origin: "derived", image_kind: "figure" });
  const out = show(answer({
    claims: [claim("source", `ok ${evil} ![d](https://x/y.png) [l](javascript:alert(1))`, [], "direct_answer"), claim("outside", "e", [], "equations"),
             claim("outside", "e", [], "equations"), claim("source", "w", [5], "diagram_walkthroughs")],
    citations: [fig],
    lesson: { repair_run_id: null, sections: [
      part("direct_answer", { blocks: [{ kind: "source", claims: [0] }] }),
      part("equations", { equations: [
        math(`\\text{${evil}} \\href{javascript:alert(1)}{x}`, { claim: 1, explanation: evil, symbols: [{ symbol: evil, meaning: evil }] }),
        math(`\\text{${evil}}`, { claim: 2 })] }),
      part("diagram_walkthroughs", { diagrams: [{ claim: 3, figure: fig, components: [{ label: evil, role: evil }], flow: [evil], takeaway: evil }] })] },
  }));
  expect(out).not.toMatch(/<script|onerror=alert\(1\)>|href="javascript|<img src="?x/i);
  expect(out.match(/<img /g)?.length).toBe(1);                                    // the course figure served by the app, nothing else
  expect(out).toContain("&lt;script&gt;");
});

test("a translated lesson shows the grounded English text on request", () => {
  const a = answer({
    translated_to: "hi", claims: [{ ...claim("source", "हिंदी पाठ", [], "direct_answer"), original_text: "English text." }],
    lesson: { repair_run_id: null, sections: [part("direct_answer", { blocks: [{ kind: "source", claims: [0] }] })] },
  });
  expect(show(a)).toContain("हिंदी पाठ");
  expect(show(a, true)).toContain("English text.");
});
