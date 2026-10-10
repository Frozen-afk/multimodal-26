import { forwardRef, useEffect, useId, useImperativeHandle, useRef, useState, useSyncExternalStore } from "react";
import { Link, useNavigate } from "react-router";
import type { Course } from "./api";
import { chatKey, chatStore, type Mode } from "./chatStore";
import { materialTitle } from "./courseLogic";
import { Icon } from "./Icon";

/** What a doubt is about. A page doubt is asked about its file, with the page named in the question. */
export type DoubtScope = { kind: "course" } | { kind: "source"; id: number } | { kind: "page"; id: number; page: number };

/** Handed to the tutor page in the navigation state: it asks the question as soon as the conversation is loaded. */
export interface AskRequest { question: string; sourceIds: number[]; mode: Mode }

export function askRequest(scope: DoubtScope, text: string, mode: Mode): AskRequest {
  const q = text.trim();
  if (scope.kind === "course") return { question: q, sourceIds: [], mode };
  return { question: scope.kind === "page" ? `About page ${scope.page}: ${q}` : q, sourceIds: [scope.id], mode };
}

const scopeKey = (s: DoubtScope): string => (s.kind === "course" ? "course" : `${s.kind}:${s.id}`);

export interface DoubtBoxHandle { focus: () => void }

/** Ask a doubt from the course page or the reader. `choices` are the scopes offered, in order; the tutor answers on
 *  the Ask a doubt page, where the conversation and its sources are. Recent doubts in the chosen scope are listed. */
export const DoubtBox = forwardRef<DoubtBoxHandle, {
  userId: number; course: Course; scope: DoubtScope; choices: DoubtScope[]; onScope: (s: DoubtScope) => void;
}>(function DoubtBox({ userId, course, scope, choices, onScope }, ref) {
  const [text, setText] = useState("");
  const [mode, setMode] = useState<Mode>("brief");
  const box = useRef<HTMLTextAreaElement>(null);
  const navigate = useNavigate();
  const id = useId();
  const key = chatKey(userId, course.id);
  const conv = useSyncExternalStore(chatStore.subscribe, () => chatStore.get(key));
  useEffect(() => { void chatStore.load(key, course.id); }, [key, course.id]);
  useImperativeHandle(ref, () => ({ focus: () => { box.current?.scrollIntoView({ block: "center", behavior: "smooth" }); box.current?.focus({ preventScroll: true }); } }));

  const ready = course.sources.filter((s) => s.state === "ready");
  const name = (sid: number) => materialTitle(course.sources.find((s) => s.id === sid)?.filename ?? "this file");
  const label = (s: DoubtScope) => (s.kind === "course" ? "Whole course" : s.kind === "page" ? `Page ${s.page}` : "This file");
  const current = scopeKey(scope);
  const scopedId = scope.kind === "course" ? null : scope.id;
  const recent = conv.turns.filter((t) => (scopedId == null ? t.sources.length === 0 : t.sources.some((s) => s.id === scopedId)) && t.a)
    .slice(-3).reverse();

  function send() {
    if (!text.trim() || !course.chat_ready) return;
    navigate("/chat", { state: { ask: askRequest(scope, text, mode) } });
  }

  const pickable = choices.length === 1 && choices[0].kind === "course";   // the course page: pick any ready file
  return (
    <section className="doubt-box" aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>Ask a doubt</h2>
      <fieldset className="scope">
        <legend>Ask about</legend>
        <div className="scope-options">
          {choices.map((c) => (
            <label key={scopeKey(c)} className={scopeKey(c) === current ? "on" : undefined}>
              <input type="radio" name={`${id}-scope`} checked={scopeKey(c) === current} onChange={() => onScope(c)} />
              <span>{label(c)}</span>
            </label>
          ))}
          {pickable && ready.length > 0 && (
            <label className={scope.kind !== "course" ? "on" : undefined}>
              <input type="radio" name={`${id}-scope`} checked={scope.kind !== "course"}
                     onChange={() => onScope({ kind: "source", id: ready[0].id })} />
              <span>One file</span>
            </label>
          )}
        </div>
        {pickable && scope.kind !== "course" && (
          <select aria-label="File to ask about" value={scope.id} onChange={(e) => onScope({ kind: "source", id: Number(e.target.value) })}>
            {ready.map((s) => <option key={s.id} value={s.id}>{materialTitle(s.filename)}</option>)}
          </select>
        )}
        <p className="scope-note">
          {scope.kind === "course" ? "The tutor searches every ready file in this course."
            : scope.kind === "page" ? `The tutor answers from ${name(scope.id)}, starting at page ${scope.page}.`
            : `The tutor answers from ${name(scope.id)} only.`}
        </p>
      </fieldset>
      <form onSubmit={(e) => { e.preventDefault(); send(); }}>
        <label className="sr-only" htmlFor={`${id}-q`}>Your doubt</label>
        <textarea id={`${id}-q`} ref={box} rows={4} value={text} maxLength={4000} onChange={(e) => setText(e.target.value)}
                  placeholder={scope.kind === "course" ? "What is confusing you in this course?" : "What is confusing you here?"}
                  onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
        <div className="composer-row">
          <ModeToggle mode={mode} onChange={setMode} />
          <button className="primary" disabled={!text.trim() || !course.chat_ready}><Icon name="send" size={16} /> Ask</button>
        </div>
        {!course.chat_ready && <p className="hint">The tutor opens as soon as one file has finished processing.</p>}
      </form>
      {recent.length > 0 && (
        <div className="recent">
          <h3>Recent doubts here</h3>
          <ul>{recent.map((t) => <li key={t.id}><Link to="/chat">{t.q}</Link></li>)}</ul>
        </div>
      )}
    </section>
  );
});

/** Brief or detailed explanation, as a two-way switch. */
export function ModeToggle({ mode, onChange }: { mode: Mode; onChange: (m: Mode) => void }) {
  const id = useId();
  return (
    <fieldset className="toggle">
      <legend className="sr-only">Explanation length</legend>
      {(["brief", "deep"] as Mode[]).map((m) => (
        <label key={m} className={mode === m ? "on" : undefined}>
          <input type="radio" name={`${id}-mode`} checked={mode === m} onChange={() => onChange(m)} />
          <span>{m === "brief" ? "Brief" : "Detailed"}</span>
        </label>
      ))}
    </fieldset>
  );
}
