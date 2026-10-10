// Pure rules for the sign-in and registration forms. They mirror backend/app/auth.py and main.py (RegisterRequest) so
// the form can say what is wrong before a round trip; the server checks everything again.

export const USERNAME_RE = /^[a-zA-Z0-9_]{3,50}$/;
export const MIN_PASSWORD = 8;
export const MAX_PASSWORD_BYTES = 72;
export const MAX_DISPLAY_NAME = 100;

export interface RegisterForm { username: string; displayName: string; password: string; confirm: string }
export type RegisterErrors = Partial<Record<keyof RegisterForm, string>>;

const bytes = (s: string) => new TextEncoder().encode(s).length;

export function usernameProblem(username: string): string | null {
  if (!username) return "Choose a username.";
  if (!USERNAME_RE.test(username)) return "3–50 characters: letters, digits and underscores only.";
  return null;
}

export function passwordProblem(password: string, username = ""): string | null {
  if (password.length < MIN_PASSWORD) return `At least ${MIN_PASSWORD} characters.`;
  if (bytes(password) > MAX_PASSWORD_BYTES) return `At most ${MAX_PASSWORD_BYTES} bytes.`;
  if (!/[A-Za-z]/.test(password) || !/\d/.test(password)) return "Use at least one letter and one digit.";
  if (username && password.toLowerCase() === username.toLowerCase()) return "Must not be the same as the username.";
  return null;
}

/** 0–4 for the strength meter: length and character variety. Advisory only; the rules above decide acceptance. */
export function passwordStrength(password: string): number {
  if (!password) return 0;
  const classes = [/[a-z]/, /[A-Z]/, /\d/, /[^A-Za-z0-9]/].filter((re) => re.test(password)).length;
  let score = (password.length >= MIN_PASSWORD ? 1 : 0) + (password.length >= 12 ? 1 : 0) + (classes >= 3 ? 1 : 0)
    + (password.length >= 16 && classes >= 2 ? 1 : 0);
  if (password.length < MIN_PASSWORD) score = Math.min(score, 1);
  return Math.min(score, 4);
}

export function validateRegister(f: RegisterForm): RegisterErrors {
  const errors: RegisterErrors = {};
  const u = usernameProblem(f.username);
  if (u) errors.username = u;
  const name = f.displayName.trim();
  if (!name) errors.displayName = "Tell us what to call you.";
  else if (name.length > MAX_DISPLAY_NAME) errors.displayName = `At most ${MAX_DISPLAY_NAME} characters.`;
  const p = passwordProblem(f.password, f.username);
  if (p) errors.password = p;
  if (!f.confirm) errors.confirm = "Repeat the password.";
  else if (f.confirm !== f.password) errors.confirm = "The passwords do not match.";
  return errors;
}

/** Where to go after signing in: only a same-origin path ("/x"), never "//host" or "/\host" (open redirect). */
export function safeNext(next: string | null | undefined): string {
  if (!next || !next.startsWith("/") || next.startsWith("//") || next.startsWith("/\\")) return "/";
  if (next === "/login" || next === "/register" || next.startsWith("/login?") || next.startsWith("/register?")) return "/";
  return next;
}

/** Milliseconds until the access token should be renewed: a minute early, never sooner than 10 s. */
export function refreshDelay(expiresInSeconds: number): number {
  return Math.max(10, expiresInSeconds - 60) * 1000;
}
