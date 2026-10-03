import katex from "katex";
import type { ReactNode } from "react";
import { checked, prose, SECTION_LABELS } from "./answerView";
import { api, type Answer, type Citation, type Claim, type DiagramWalkthrough, type MathBlock } from "./api";
import { aiLabel, locationLabel } from "./citation";
import { Markdown } from "./Markdown";

type Open = (c: Citation) => void;

export function Chip({ c, n, onOpen }: { c: Citation; n: number; onOpen: Open }) {
  const ai = aiLabel(c);
  return (
    <button className={`chip ${c.origin}`} onClick={() => onOpen(c)}
            aria-label={`Open ${c.filename} ${locationLabel(c)}${ai ? ` (${ai})` : ""}`}>
      [{n}] {c.filename}{locationLabel(c) ? ` ${locationLabel(c)}` : ""}{ai ? ` · ${ai}` : ""}
    </button>
  );
}

/** A course figure: the stored crop, slide render or video frame of a unit, with its source location. The caption is
 *  the model's description of that image and says so. */
export function Diagram({ c, onOpen, caption = true }: { c: Citation; onOpen: Open; caption?: boolean }) {
  const where = `${c.filename}${locationLabel(c) ? ` ${locationLabel(c)}` : ""}`;
  return (
    <figure className="diagram">
      <button className="imgbtn" onClick={() => onOpen(c)} aria-label={`Open ${where}`}>
        <img src={api.imageUrl(c.unit_id)} alt={`Course figure from ${where}`} loading="lazy" />
      </button>
      <figcaption>
        <strong>{where}</strong>
        {caption && <span className="badge ai">{aiLabel(c) ?? "From your course"}</span>}
        {caption && <span className="muted"> {c.excerpt}{c.excerpt.length >= 300 ? "…" : ""}</span>}
      </figcaption>
    </figure>
  );
}

/** KaTeX markup for raw LaTeX, or null when KaTeX cannot parse it. `trust` stays off, so the markup carries no link,
 *  image or script whatever the LaTeX says; text inside the formula is escaped by KaTeX. */
export function mathHtml(latex: string, display: boolean): string | null {
  try {
    return katex.renderToString(latex, { throwOnError: true, displayMode: display, strict: "ignore" });
  } catch {
    return null;
  }
}

/** A typed math block: the formula, what it says in plain words, and its symbols. The server validated the LaTeX with
 *  KaTeX; it is validated again here, and a formula that cannot be shown is replaced by its explanation, never by raw
 *  LaTeX or an error. */
export function MathView({ m }: { m: MathBlock }) {
  const html = m.latex == null ? null : mathHtml(m.latex, m.mode === "display");
  return (
    <div className={`math ${m.mode}`}>
      {html != null && <span className="formula" dangerouslySetInnerHTML={{ __html: html }} />}
      <span className="means">{m.explanation}</span>
      {m.symbols.length > 0 && (
        <dl className="symbols">
          {m.symbols.map((s, i) => {
            const sym = mathHtml(s.symbol, false);
            return (
              <div key={i}>
                {sym != null ? <dt dangerouslySetInnerHTML={{ __html: sym }} /> : <dt>{s.symbol}</dt>}
                <dd>{s.meaning}</dd>
              </div>
            );
          })}
        </dl>
      )}
    </div>
  );
}

function Walkthrough({ d, onOpen }: { d: DiagramWalkthrough; onOpen: Open }) {
  return (
    <div className="walk">
      <Diagram c={d.figure} onOpen={onOpen} caption={false} />
      <div className="walktext">
        {d.components.length > 0 && (
          <dl className="symbols">
            {d.components.map((c, i) => <div key={i}><dt>{c.label}</dt><dd>{c.role}</dd></div>)}
          </dl>
        )}
        {d.flow.length > 0 && <ol>{d.flow.map((f, i) => <li key={i}>{f}</li>)}</ol>}
        <p><strong>Takeaway:</strong> {d.takeaway}</p>
      </div>
    </div>
  );
}

/** A tutor lesson: parts in reading order, each as connected prose. Course-backed prose carries its citation chips;
 *  additional knowledge sits in its own labelled box inside the part and never has a chip. A lesson the course does
 *  not back at all (`course_related`) is one "Outside course scope" box. */
export function LessonView({ a, english, lang, onOpen }: { a: Answer; english: boolean; lang?: string; onOpen: Open }) {
  const lesson = a.lesson;
  if (!lesson) return null;
  const byId = new Map(a.citations.map((c, i) => [c.unit_id, { c, n: i + 1 }]));
  const beyond = a.category === "course_related";
  const text = (c: Claim) => (english ? (c.original_text ?? c.text) : c.text);
  /** One piece of the lesson with its provenance: chips for course material, a labelled box for additional knowledge. */
  const piece = (key: string, claims: Claim[], body: ReactNode) => {
    if (claims[0]?.kind === "outside" && !beyond) {
      return (
        <div key={key} className="extra" role="note">
          <span className="tag">Additional knowledge, not from your course material{checked(claims)}</span>
          {body}
        </div>
      );
    }
    const ids = [...new Set(claims.flatMap((c) => c.citation_ids))];
    return (
      <div key={key} className="claim">
        {body}
        {ids.map((id) => byId.get(id)).filter((x) => x != null).map(({ c, n }) => <Chip key={c.unit_id} c={c} n={n} onOpen={onOpen} />)}
      </div>
    );
  };
  return (
    <div className={beyond ? "block outside" : "block course"} role={beyond ? "note" : undefined}
         aria-label={beyond ? "Outside course scope" : "Lesson"}>
      {beyond && <h2>Outside course scope</h2>}
      {beyond && <p className="muted">Your uploaded material does not cover this. The lesson below is general knowledge{checked(a.claims)}, beyond your course, with no course citations.</p>}
      {lesson.sections.map((s) => {
        let steps = 0;
        return (
          <section key={s.type} className="section" aria-label={SECTION_LABELS[s.type]}>
            <h3>{SECTION_LABELS[s.type]}</h3>
            {s.blocks.map((b, i) => {
              const claims = b.claims.map((n) => a.claims[n]).filter((c) => c != null);
              const body = <Markdown text={prose(s.type, claims.map(text), steps)} lang={lang} />;
              steps += claims.length;
              return piece(`b${i}`, claims, body);
            })}
            {s.equations.map((m, i) => piece(`m${i}`, a.claims[m.claim] ? [a.claims[m.claim]] : [], <MathView m={m} />))}
            {s.diagrams.map((d, i) => piece(`d${i}`, a.claims[d.claim] ? [a.claims[d.claim]] : [], <Walkthrough d={d} onOpen={onOpen} />))}
          </section>
        );
      })}
    </div>
  );
}
