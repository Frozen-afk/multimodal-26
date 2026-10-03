import { renderToStaticMarkup } from "react-dom/server";
import { expect, test, vi } from "vitest";
import { Markdown } from "./Markdown";

// A renderer plugin that throws stands in for any failure inside Markdown or KaTeX rendering.
vi.mock("rehype-katex", () => ({ default: () => () => { throw new Error("renderer broke"); } }));

test("a rendering failure falls back to plain escaped text instead of breaking the chat", () => {
  const out = renderToStaticMarkup(<div><Markdown text={"x < $\\nabla$ <script>alert(1)</script>"} /><p>next turn</p></div>);
  expect(out).toContain("md-raw");
  expect(out).toContain("\\nabla");
  expect(out).toContain("&lt;script&gt;");
  expect(out).not.toContain("<script>");
  expect(out).toContain("<p>next turn</p>");
});
