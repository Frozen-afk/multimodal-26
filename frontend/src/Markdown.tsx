import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";

/** Tutor text: Markdown with LaTeX ($...$ inline, $$...$$ display), rendered by KaTeX. Model output is untrusted:
 *  raw HTML is dropped (`skipHtml`), unsafe URLs are filtered by react-markdown, and images are dropped, so
 *  the only pictures in an answer are course figures the app itself shows.
 *  The text is rendered as it arrives: no character of it is rewritten here. A formula KaTeX cannot parse is shown as
 *  its source text (`.katex-error`), and if rendering fails altogether the whole block is shown as plain text, so one
 *  bad block never takes the answer or the chat down. `ReactMarkdown` is called as a function (it is synchronous and
 *  uses no hooks) so that a throw is caught here and not in the middle of React's render. */
export function Markdown({ text, lang }: { text: string; lang?: string }) {
  try {
    return (
      <div className="md" lang={lang}>
        {ReactMarkdown({ children: text, remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex], skipHtml: true, disallowedElements: ["img"] })}
      </div>
    );
  } catch {
    return <pre className="md md-raw" lang={lang}>{text}</pre>;
  }
}
