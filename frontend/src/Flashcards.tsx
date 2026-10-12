import { useEffect, useState } from "react";
import { api, type Citation, type Concept, type Flashcard } from "./api";
import { aiLabel, locationLabel } from "./citation";
import { CitationPanel } from "./CitationPanel";
import { cardPosition } from "./dashboardLogic";
import { NoCourse, PageHeading } from "./PageHeading";
import { levelLabel } from "./quizLogic";

/** Flashcards come only from verified, source-backed quiz questions (no model writes them). Flipping a card is not an
 *  observation: it never changes mastery; answer the question in a quiz for that. */
export function Flashcards({ courseId, studentId }: { courseId: number | null; studentId: number | null }) {
  const [cards, setCards] = useState<Flashcard[]>([]);
  const [topics, setTopics] = useState<Concept[]>([]);
  const [topic, setTopic] = useState<number | undefined>();
  const [index, setIndex] = useState(0);
  const [shown, setShown] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Citation | null>(null);

  useEffect(() => {
    if (courseId === null) return;
    api.taxonomy(courseId).then((t) => setTopics(t.concepts.filter((c) => c.kind === "topic"))).catch(() => setTopics([]));
  }, [courseId]);

  useEffect(() => {
    if (courseId === null || studentId === null) return;
    setIndex(0); setShown(false); setOpen(null);
    api.flashcards(studentId, courseId, topic).then((c) => { setCards(c); setError(null); })
      .catch((e: Error) => { setCards([]); setError(e.message); });
  }, [courseId, studentId, topic]);

  if (courseId === null) return <NoCourse what="Flashcards" />;
  if (studentId === null) return <p className="hint" role="status">Preparing your practice profile…</p>;
  const card = cards[index];
  const go = (d: number) => { setIndex((i) => Math.min(cards.length - 1, Math.max(0, i + d))); setShown(false); };

  return (
    <div className={`chat ${open ? "with-panel" : ""}`}>
      <section>
        <PageHeading title="Flashcards">Made from checked practice questions, weakest topics first. Flipping a card does not change your progress.</PageHeading>
        <label>Topic{" "}
          <select value={topic ?? ""} onChange={(e) => setTopic(e.target.value ? Number(e.target.value) : undefined)}>
            <option value="">All topics, weakest first</option>
            {topics.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
          </select>
        </label>
        {error && <p role="alert" className="error">{error}</p>}
        {!error && cards.length === 0 && <div className="empty-state"><h2>No cards yet</h2><p>Cards are made from checked practice questions. Take a quiz on this course and its questions become cards here.</p></div>}
        {card && (
          <article className="qcard flashcard" aria-label="Flashcard">
            <header className="qhead">
              <span className="badge">{card.concept}</span><span className="badge">{card.difficulty}</span>
              <span className="badge ready">{levelLabel(card.verification_level)}</span>
              <span className="muted">{cardPosition(index, cards.length)}</span>
            </header>
            <p className="stem" style={{ whiteSpace: "pre-line" }}>{card.front}</p>
            {shown ? (
              <div className="feedback">
                <p><strong>Answer:</strong> {card.back}</p>
                <p>{card.explanation}</p>
                {card.citations.map((c, i) => (
                  <button key={c.unit_id} className={`chip ${c.origin}`} onClick={() => setOpen(c)}
                          aria-label={`Open ${c.filename} ${locationLabel(c)}`}>
                    [{i + 1}] {c.filename} {locationLabel(c)}{aiLabel(c) ? ` · ${aiLabel(c)}` : ""}
                  </button>
                ))}
              </div>
            ) : <button className="primary" onClick={() => setShown(true)}>Show answer</button>}
            <p className="row">
              <button onClick={() => go(-1)} disabled={index === 0}>Previous</button>
              <button onClick={() => go(1)} disabled={index >= cards.length - 1}>Next</button>
            </p>
          </article>
        )}
      </section>
      {open && <CitationPanel citation={open} courseId={courseId} onClose={() => setOpen(null)} />}
    </div>
  );
}
