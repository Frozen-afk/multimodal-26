import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type VoiceJob, type VoiceLanguage } from "./api";
import { session, updateUser } from "./session";

// Voice input for the tutor composer: record, review, transcribe on the server, hand the text to the chat input.
// Nothing here sends a chat message. A transcription is a durable server job, so it survives leaving this page:
// on mount the pending one is restored (still running, finished meanwhile, or failed).

// Preferred containers, best first; the browser picks the first it can record (Chrome/Firefox WebM, Firefox Ogg, Safari MP4).
const TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
const LANGUAGES: [VoiceLanguage, string][] = [["auto", "Detect language"], ["en", "English"], ["hi", "हिन्दी"]];
const DEFAULT_MAX_SECONDS = 180;

type Phase = "idle" | "requesting" | "recording" | "paused" | "review" | "uploading" | "transcribing" | "failed";

/** The language last chosen, kept with the account (PATCH /auth/me). */
function savedLanguage(): VoiceLanguage {
  const s = session.get();
  return s.status === "signed-in" ? s.user.voice_language : "auto";
}

function micError(e: unknown): string {
  switch ((e as DOMException)?.name) {
    case "NotAllowedError": case "SecurityError":
      return "Microphone access was blocked. Allow the microphone for this site in your browser, then try again.";
    case "NotFoundError": case "OverconstrainedError": return "No microphone was found.";
    case "NotReadableError": case "AbortError": return "The microphone is busy or unavailable. Close other apps using it and try again.";
    default: return `Could not start recording: ${(e as Error)?.message ?? "unknown error"}`;
  }
}

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export function VoiceInput({ courseId, studentId, onTranscript }: {
  courseId: number; studentId: number | null; onTranscript: (text: string, transcriptionId: number) => void;
}) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const [seconds, setSeconds] = useState(0);
  const [job, setJob] = useState<VoiceJob | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);
  const [language, setLanguage] = useState<VoiceLanguage>(savedLanguage);
  const [maxSeconds, setMaxSeconds] = useState(DEFAULT_MAX_SECONDS);

  const alive = useRef(true);
  const phaseRef = useRef<Phase>("idle");
  const recorder = useRef<MediaRecorder | null>(null);
  const session = useRef<{ discard: boolean; release: () => void } | null>(null);   // the recording in progress
  const blob = useRef<Blob | null>(null);
  const url = useRef<string | null>(null);
  const upload = useRef<AbortController | null>(null);
  const attempt = useRef(0);   // only the latest start() may take the microphone it asked for
  const delivered = useRef(new Set<number>());
  const deliver = useRef(onTranscript);
  useEffect(() => { deliver.current = onTranscript; }, [onTranscript]);

  const go = useCallback((p: Phase) => { phaseRef.current = p; setPhase(p); }, []);

  const dropRecording = useCallback(() => {
    blob.current = null;
    if (url.current) URL.revokeObjectURL(url.current);
    url.current = null;
    setPreview(null);
  }, []);

  // Stop the recorder and the microphone without keeping what was recorded.
  const discardSession = useCallback(() => {
    const s = session.current;
    session.current = null;
    if (!s) return;
    s.discard = true;
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
    s.release();
    recorder.current = null;
  }, []);

  // Apply a server state. A finished transcript is handed to the chat input once, then acknowledged.
  const track = useCallback((j: VoiceJob) => {
    if (j.status === "queued" || j.status === "running") { setJob(j); go("transcribing"); return; }
    if (j.status === "failed") { setJob(j); setError(j.error ?? "Transcription failed."); go("failed"); return; }
    setJob(null); go("idle");
    if (j.status !== "succeeded" || delivered.current.has(j.id)) return;
    delivered.current.add(j.id);
    const text = (j.transcript ?? "").trim();
    if (text) deliver.current(text, j.id); else setError("No speech was detected. Try again, closer to the microphone.");
    void api.voiceClose(j.id).catch(() => { /* acknowledged on the next visit */ });
  }, [go]);

  // Unmount (navigation, course change): release the microphone, the preview URL and an upload in flight.
  // A queued or running transcription is left alone; it is restored on the next mount.
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      discardSession();
      upload.current?.abort();
      if (url.current) URL.revokeObjectURL(url.current);
      url.current = null;
    };
  }, [discardSession]);

  useEffect(() => {
    void api.voiceConfig().then((c) => { if (alive.current) setMaxSeconds(c.max_seconds); }).catch(() => { /* server enforces it */ });
  }, []);

  // Restore after navigation or refresh, and again when the connection comes back.
  useEffect(() => {
    let live = true;
    const restore = () => void api.voicePending(courseId, studentId ?? undefined)
      .then((j) => { if (live && j && phaseRef.current === "idle") track(j); })
      .catch(() => { /* offline: the `online` event retries */ });
    restore();
    window.addEventListener("online", restore);
    return () => { live = false; window.removeEventListener("online", restore); };
  }, [courseId, studentId, track]);

  // Poll the job while it is queued or running. A network error keeps polling: the job runs on the server regardless.
  const jobId = job?.id ?? null;
  useEffect(() => {
    if (phase !== "transcribing" || jobId == null) return;
    let live = true;
    let timer = 0;
    const poll = async () => {
      try {
        const j = await api.voiceGet(jobId);
        if (!live) return;
        setOffline(false);
        track(j);
        if (j.status === "queued" || j.status === "running") timer = window.setTimeout(poll, 1000);
      } catch (e) {
        if (!live) return;
        if (e instanceof ApiError && e.status === 404) { setJob(null); go("idle"); return; }
        setOffline(true);
        timer = window.setTimeout(poll, 3000);
      }
    };
    timer = window.setTimeout(poll, 1000);
    return () => { live = false; clearTimeout(timer); };
  }, [phase, jobId, track, go]);

  async function start() {
    setError("");
    discardSession();
    dropRecording();
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("This browser cannot record audio here. Voice input needs a microphone and an https or localhost page.");
      return;
    }
    go("requesting");
    const mine = ++attempt.current;
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      if (alive.current && mine === attempt.current) { setError(micError(e)); go("idle"); }
      return;
    }
    const stopTracks = () => stream.getTracks().forEach((t) => t.stop());
    if (!alive.current || mine !== attempt.current || phaseRef.current !== "requesting") { stopTracks(); return; }   // left or cancelled meanwhile
    const mimeType = TYPES.find((t) => MediaRecorder.isTypeSupported(t));
    let rec: MediaRecorder;
    try {
      rec = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    } catch (e) {
      stopTracks(); setError(micError(e)); go("idle");
      return;
    }
    const chunks: Blob[] = [];
    let elapsed = 0;
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      if (rec.state === "recording") {
        elapsed += now - last;
        setSeconds(elapsed / 1000);
        if (elapsed / 1000 >= maxSeconds) rec.stop();   // the server rejects longer recordings
      }
      last = now;
    }, 200);
    const own = { discard: false, release: () => { clearInterval(timer); stopTracks(); } };
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onerror = () => {
      if (session.current !== own) return;
      discardSession(); setError("Recording stopped because of a microphone error."); go("idle");
    };
    rec.onstop = () => {
      own.release();
      if (own.discard || !alive.current) return;
      session.current = null; recorder.current = null;
      const recorded = new Blob(chunks, { type: rec.mimeType || mimeType || "audio/webm" });
      if (!recorded.size) { setError("Nothing was recorded. Try again."); go("idle"); return; }
      blob.current = recorded;
      url.current = URL.createObjectURL(recorded);
      setPreview(url.current);
      go("review");
    };
    stream.getAudioTracks().forEach((t) => { t.onended = () => { if (rec.state !== "inactive") rec.stop(); }; });   // unplugged
    session.current = own; recorder.current = rec;
    setSeconds(0);
    rec.start(1000);
    go("recording");
  }

  function pause() { if (recorder.current?.state === "recording") { recorder.current.pause(); go("paused"); } }
  function resume() { if (recorder.current?.state === "paused") { recorder.current.resume(); go("recording"); } }
  function stop() { if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop(); }

  // Drop whatever is in progress: the recording, the preview, an upload in flight or a server transcription.
  function cancel() {
    discardSession();
    dropRecording();
    if (upload.current) {
      upload.current.abort(); upload.current = null;
      // The server may already have accepted the upload: close what it started.
      void api.voicePending(courseId, studentId ?? undefined).then((j) => j && api.voiceClose(j.id)).catch(() => {});
    }
    if (job) { delivered.current.add(job.id); void api.voiceClose(job.id).catch(() => {}); }
    setJob(null); setError(""); setOffline(false); go("idle");
  }

  async function transcribe() {
    const audio = blob.current;
    if (!audio || phaseRef.current !== "review") return;   // one upload per recording
    setError(""); go("uploading");
    const ac = new AbortController();
    upload.current = ac;
    try {
      const j = await api.voiceUpload(courseId, audio, language, studentId ?? undefined, ac.signal);
      if (!alive.current || ac.signal.aborted) return;
      dropRecording();
      track(j);
    } catch (e) {
      if (!alive.current || ac.signal.aborted) return;
      setError((e as Error).message); go("review");   // the recording is kept: Transcribe retries the upload
    } finally {
      if (upload.current === ac) upload.current = null;
    }
  }

  async function retry() {
    if (!job) return;
    setError("");
    try { track(await api.voiceRetry(job.id)); } catch (e) { if (alive.current) setError((e as Error).message); }
  }

  function chooseLanguage(v: VoiceLanguage) {
    setLanguage(v);
    void api.updateMe({ voice_language: v }).then(updateUser).catch(() => { /* kept for this page load */ });
  }

  const recording = phase === "recording" || phase === "paused";
  return (
    <div className="voice" role="group" aria-label="Voice input">
      {phase === "idle" && <button type="button" onClick={() => void start()} aria-label="Record a question">🎙 Speak</button>}
      {phase === "requesting" && <span className="muted" role="status">Waiting for microphone permission…</span>}
      {recording && (
        <>
          <span className={`timer ${phase === "recording" ? "live" : ""}`} role="timer" aria-label="Recording time">
            {clock(seconds)} / {clock(maxSeconds)}{phase === "paused" && " · paused"}
          </span>
          {phase === "recording" ? <button type="button" onClick={pause}>Pause</button> : <button type="button" onClick={resume}>Resume</button>}
          <button type="button" className="primary" onClick={stop}>Stop</button>
          <button type="button" onClick={() => void start()}>Re-record</button>
        </>
      )}
      {phase === "review" && preview && (
        <>
          <audio controls src={preview} aria-label="Your recording" />
          <span className="muted">{clock(seconds)}</span>
          <button type="button" className="primary" onClick={() => void transcribe()}>Transcribe ↗</button>
          <button type="button" onClick={() => void start()}>Re-record</button>
        </>
      )}
      {phase === "uploading" && <span className="muted" role="status">Uploading recording…</span>}
      {phase === "transcribing" && job && (
        <span className="muted" role="status">
          {offline ? "Connection lost. Transcription continues on the server; reconnecting… "
            : job.status === "queued" ? "Waiting for the transcriber… " : `Transcribing… ${Math.round(job.progress * 100)}% `}
          <progress max={1} value={job.status === "running" ? job.progress : undefined} />
        </span>
      )}
      {phase === "failed" && job && (
        <>
          {job.can_retry && <button type="button" onClick={() => void retry()}>Retry transcription</button>}
          <button type="button" onClick={() => { cancel(); void start(); }}>Re-record</button>
        </>
      )}
      {(phase === "idle" || phase === "review") && (
        <>
          <label className="sr-only" htmlFor="voice-language">Spoken language</label>
          <select id="voice-language" value={language} onChange={(e) => chooseLanguage(e.target.value as VoiceLanguage)}>
            {LANGUAGES.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
          </select>
        </>
      )}
      {phase !== "idle" && <button type="button" onClick={cancel}>{phase === "failed" ? "Dismiss" : "Cancel"}</button>}
      {phase === "idle" && !error && <span className="muted">The transcript goes into the box below. Edit it, then press Ask.</span>}
      {error && <span className="error" role="alert">{error}</span>}
    </div>
  );
}
