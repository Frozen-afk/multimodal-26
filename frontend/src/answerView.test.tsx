import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { checked, layout, sections } from "./answerView";
import type { Answer, Claim } from "./api";
import { Markdown } from "./Markdown";

const claim = (kind: Claim["kind"], section = "", text = "t"): Claim => ({ text, kind, section, citation_ids: [], verification_level: 3, original_text: null });
const answer = (over: Partial<Answer>): Answer => ({
  answer_id: 1, refused: false, refusal_reason: null, outside_knowledge_enabled: true, category: "course_supported",
  verification_level: 3, claims: [], citations: [], nearest: [], diagrams: [], lesson: null, translated_to: null, translation_failed: false,
  micro_check: null, ...over,
});
const html = (text: string) => renderToStaticMarkup(<Markdown text={text} />);

test("consecutive claims with one heading form one section, in order", () => {
  const s = sections([claim("source", "Definition", "a"), claim("source", "Definition", "b"), claim("source", "", "c"),
                      claim("source", "Definition", "d")]);
  expect(s.map((x) => [x.heading, x.claims.map((c) => c.text)])).toEqual([["Definition", ["a", "b"]], ["", ["c"]], ["Definition", ["d"]]]);
  expect(sections([])).toEqual([]);
});

test("course claims and enrichment never share a block", () => {
  const mixed = layout(answer({ category: "course_mentioned", claims: [claim("source"), claim("outside")] }));
  expect([mixed.course.length, mixed.extra.length, mixed.beyond.length, mixed.offTopic]).toEqual([1, 1, 0, false]);
  const related = layout(answer({ category: "course_related", claims: [claim("outside"), claim("outside")] }));
  expect([related.course.length, related.extra.length, related.beyond.length]).toEqual([0, 0, 2]);
  expect(layout(answer({ refused: true, category: "off_topic" })).offTopic).toBe(true);
  // a strict answer (no category) keeps its outside claims next to the course claims
  expect(layout(answer({ category: null, claims: [claim("source"), claim("outside")] })).extra.length).toBe(1);
  expect(layout(answer({ refused: true, category: null })).offTopic).toBe(false);
});

test("inline and display math render with KaTeX", () => {
  const inline = html("The update is $\\theta \\leftarrow \\theta - \\eta g$ per step.");
  expect(inline).toContain('class="katex"');
  expect(inline).not.toContain("katex-display");
  expect(html("$$\n\\frac{a}{b} = \\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}\n$$")).toContain("katex-display");
  expect(html("**Steps**\n\n1. one\n2. two")).toMatch(/<strong>Steps<\/strong>[\s\S]*<ol>/);
});

test("unsafe HTML, scripts, images and javascript links are not rendered", () => {
  const out = html('<script>alert(1)</script><img src=x onerror=alert(1)>\n\nok <b onclick="x()">bold</b>\n\n![d](https://x/y.png)\n\n[l](javascript:alert(1))');
  expect(out).not.toMatch(/script|<img|<b |onerror|onclick|href="javascript/i);
  expect(out).toContain("ok bold");
});

test("LaTeX from the API renders with its backslashes: nabla, neq, nu", () => {
  // The claim text exactly as the backend test `test_latex_survives_parsing_storage_and_the_api` receives it from POST /chat.
  const wire = '{"text":"Line one.\\nNext: $\\\\nabla L \\\\neq 0$, $\\\\nu$, $\\\\theta$, $\\\\rho$ and $$\\\\frac{\\\\alpha}{2} \\\\times \\\\beta$$\\tend"}';
  const text: string = JSON.parse(wire).text;
  expect(text).toContain("$\\nabla L \\neq 0$");
  const out = html(text);
  for (const glyph of ["∇", "≠", "ν", "θ", "ρ", "α", "×", "β"]) expect(out).toContain(glyph);
  expect(out).not.toContain("katex-error");
  expect(out).toMatch(/Line one\.\s+Next:/);
  // a backslash lost before the renderer would show as text, not as a symbol: the renderer repairs nothing
  expect(html("$\nabla$ and abla")).not.toContain("∇");
});

test("malformed math is shown as its source and the rest of the answer still renders", () => {
  for (const bad of ["$\\frac{$", "$\\notacommand{x}$", "$$\\begin{pmatrix} 1 & 2$$", "$x^$", "$$\\left( x$$"]) {
    const out = html(`before ${bad} after $x^2$ **end**`);
    expect(out).toContain("before");
    expect(out).toContain("<strong>end</strong>");
    expect(out).not.toMatch(/<script|onerror/i);
  }
  const out = html("before $\\frac{$ after $y^2$");
  expect(out).toContain("katex-error");
  expect(out).toContain("\\frac{");                 // the source text, readable
  expect(out).toContain("<msup>");                   // the valid formula next to it still renders
  // unbalanced delimiters and a formula with HTML in it are text, never markup
  expect(html("costs $5 and an open $$ block")).toContain("costs");
  expect(html("$\\text{<img src=x onerror=alert(1)>}$ $\\href{javascript:alert(1)}{x}$")).not.toMatch(/<img|href="javascript/i);
});

test("general-knowledge blocks say whether they were checked", () => {
  expect(checked([claim("outside"), { ...claim("outside"), verification_level: 2 }])).toContain("verification level 2");
  expect(checked([claim("outside"), { ...claim("outside"), verification_level: 0 }])).toBe("");
  expect(checked([])).toBe("");
});

test("a short answer is not padded: one claim, one section, no empty blocks", () => {
  const view = layout(answer({ claims: [claim("source", "", "Short answer.")] }));
  expect([view.course.length, view.extra.length, view.beyond.length]).toEqual([1, 0, 0]);
  expect(sections(view.course)).toEqual([{ heading: "", claims: view.course }]);
});
