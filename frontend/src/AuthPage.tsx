import { useId, useState, type FormEvent, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import {
  MAX_DISPLAY_NAME, passwordStrength, safeNext, validateRegister, type RegisterErrors, type RegisterForm,
} from "./authLogic";
import { AuthFailure, login, register } from "./session";

const STRENGTH = ["Too short", "Weak", "Fair", "Good", "Strong"] as const;

function failureMessage(e: unknown, mode: "login" | "register"): string {
  if (!(e instanceof AuthFailure)) return "Something went wrong. Please try again.";
  if (e.status === 429) {
    const mins = e.retryAfter ? Math.ceil(e.retryAfter / 60) : null;
    return mode === "login"
      ? `Too many failed attempts. Try again${mins ? ` in about ${mins} minute${mins === 1 ? "" : "s"}` : " later"}.`
      : "Too many accounts were created from this network. Try again later.";
  }
  if (e.status === 401) return "That username and password do not match.";
  if (e.status === 409) return "That username is already taken. Choose another, or sign in.";
  if (e.status === 0) return e.message;
  if (e.status >= 500) return "The server had a problem. Please try again in a moment.";
  return e.message.charAt(0).toUpperCase() + e.message.slice(1);
}

function Field({ label, error, hint, children }: {
  label: string; error?: string; hint?: ReactNode; children: (ids: { id: string; describedBy?: string }) => ReactNode;
}) {
  const id = useId();
  const msg = `${id}-msg`;
  return (
    <div className={`auth-field${error ? " invalid" : ""}`}>
      <label htmlFor={id}>{label}</label>
      {children({ id, describedBy: error || hint ? msg : undefined })}
      {error ? <p id={msg} className="field-msg error">{error}</p> : hint ? <p id={msg} className="field-msg muted">{hint}</p> : null}
    </div>
  );
}

function PasswordInput({ id, describedBy, value, onChange, autoComplete, invalid }: {
  id: string; describedBy?: string; value: string; onChange: (v: string) => void; autoComplete: string; invalid: boolean;
}) {
  const [shown, setShown] = useState(false);
  return (
    <div className="password-input">
      <input id={id} type={shown ? "text" : "password"} value={value} autoComplete={autoComplete} required
             aria-invalid={invalid} aria-describedby={describedBy} maxLength={128} spellCheck={false}
             onChange={(e) => onChange(e.target.value)} />
      <button type="button" className="reveal" aria-pressed={shown} aria-controls={id} onClick={() => setShown(!shown)}>
        {shown ? "Hide" : "Show"}
      </button>
    </div>
  );
}

function LoginForm() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  async function submit(e: FormEvent) {
    e.preventDefault();
    if (busy) return;
    setError(null);
    if (!username.trim() || !password) { setError("Enter your username and password."); return; }
    setBusy(true);
    try { await login(username.trim(), password); } catch (err) {
      setError(failureMessage(err, "login"));
      setPassword("");
    } finally { setBusy(false); }
  }
  return (
    <form className="auth-form" onSubmit={submit} noValidate aria-busy={busy}>
      {error && <p className="auth-alert" role="alert">{error}</p>}
      <Field label="Username">{({ id }) =>
        <input id={id} value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required
               autoCapitalize="none" spellCheck={false} maxLength={50} autoFocus />}
      </Field>
      <Field label="Password">{({ id, describedBy }) =>
        <PasswordInput id={id} describedBy={describedBy} value={password} onChange={setPassword}
                       autoComplete="current-password" invalid={false} />}
      </Field>
      <button disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
    </form>
  );
}

function RegisterFormView() {
  const [f, setF] = useState<RegisterForm>({ username: "", displayName: "", password: "", confirm: "" });
  const [touched, setTouched] = useState<Partial<Record<keyof RegisterForm, boolean>>>({});
  const [submitted, setSubmitted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const errors: RegisterErrors = validateRegister(f);
  const show = (k: keyof RegisterForm) => (submitted || touched[k] ? errors[k] : undefined);
  const update = (k: keyof RegisterForm) => (v: string) => setF((cur) => ({ ...cur, [k]: v }));
  const blur = (k: keyof RegisterForm) => () => setTouched((t) => ({ ...t, [k]: true }));
  const strength = passwordStrength(f.password);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (busy) return;
    setSubmitted(true); setError(null);
    if (Object.keys(errors).length) return;
    setBusy(true);
    try { await register(f); } catch (err) { setError(failureMessage(err, "register")); } finally { setBusy(false); }
  }
  return (
    <form className="auth-form" onSubmit={submit} noValidate aria-busy={busy}>
      {error && <p className="auth-alert" role="alert">{error}</p>}
      <Field label="Your name" error={show("displayName")} hint="Shown on your dashboard.">{({ id, describedBy }) =>
        <input id={id} value={f.displayName} onChange={(e) => update("displayName")(e.target.value)} onBlur={blur("displayName")}
               autoComplete="name" required maxLength={MAX_DISPLAY_NAME} aria-invalid={!!show("displayName")}
               aria-describedby={describedBy} autoFocus />}
      </Field>
      <Field label="Username" error={show("username")} hint="Letters, digits and underscores; used to sign in.">
        {({ id, describedBy }) =>
          <input id={id} value={f.username} onChange={(e) => update("username")(e.target.value.trim())} onBlur={blur("username")}
                 autoComplete="username" required autoCapitalize="none" spellCheck={false} maxLength={50}
                 aria-invalid={!!show("username")} aria-describedby={describedBy} />}
      </Field>
      <Field label="Password" error={show("password")} hint="At least 8 characters, with a letter and a digit.">
        {({ id, describedBy }) => <>
          <PasswordInput id={id} describedBy={describedBy} value={f.password} onChange={update("password")}
                         autoComplete="new-password" invalid={!!show("password")} />
          {f.password && (
            <div className="strength" data-level={strength}>
              <span aria-hidden="true">{[1, 2, 3, 4].map((i) => <i key={i} className={i <= strength ? "on" : ""} />)}</span>
              <small>{STRENGTH[strength]}</small>
            </div>
          )}
        </>}
      </Field>
      <Field label="Confirm password" error={show("confirm")}>{({ id, describedBy }) =>
        <PasswordInput id={id} describedBy={describedBy} value={f.confirm} onChange={update("confirm")}
                       autoComplete="new-password" invalid={!!show("confirm")} />}
      </Field>
      <button disabled={busy}>{busy ? "Creating your account…" : "Create account"}</button>
    </form>
  );
}

/** /login and /register: shown to signed-out visitors. Signing in swaps in the workspace, which follows `?next=`
 * (App: AfterSignIn) back to the page they asked for. */
export function AuthPage({ mode }: { mode: "login" | "register" }) {
  const [params] = useSearchParams();
  const next = safeNext(params.get("next"));
  const carry = next === "/" ? "" : `?next=${encodeURIComponent(next)}`;
  return (
    <div className="auth-shell">
      <section className="auth-card" aria-labelledby="auth-title">
        <div className="auth-brand">◈ <span>Course Companion</span></div>
        <div className="eyebrow">{mode === "login" ? "Welcome back" : "Get started"}</div>
        <h1 id="auth-title">{mode === "login" ? <>Sign in to <em>continue</em></> : <>Create your <em>account</em></>}</h1>
        <p className="muted">
          {mode === "login"
            ? "Pick up where you left off: your progress, quizzes and flashcards are saved to your account."
            : "Your progress, quiz history and study plan stay private to you."}
        </p>
        {mode === "login" ? <LoginForm /> : <RegisterFormView />}
        <p className="auth-switch">
          {mode === "login"
            ? <>New here? <Link to={`/register${carry}`}>Create an account</Link></>
            : <>Already have an account? <Link to={`/login${carry}`}>Sign in</Link></>}
        </p>
      </section>
      <p className="auth-foot">Every explanation starts with your course material.</p>
    </div>
  );
}
