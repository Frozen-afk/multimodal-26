/** Web Speech API synthesis controller for the agentic video explainer.
 * Handles playback, pausing on doubt interruption, rate control, and word/subtitle boundary tracking.
 */

export interface SpeechCallbacks {
  onBoundary?: (charIndex: number, charLength: number) => void;
  onStart?: () => void;
  onEnd?: () => void;
  onError?: (err: unknown) => void;
}

/** Prefer a natural voice in the passage's language, without assuming OS voice order. */
export function selectNarrationVoice(voices: SpeechSynthesisVoice[], text: string, uri = ""): SpeechSynthesisVoice | undefined {
  const selected = voices.find(v => v.voiceURI === uri);
  if (selected) return selected;
  const language = /[\u0900-\u097f]/.test(text) ? "hi" : "en";
  const candidates = voices.filter(v => v.lang.toLowerCase().startsWith(language));
  return candidates.find(v => /samantha|serena|natural|neural|enhanced|premium/i.test(v.name))
    ?? candidates.find(v => /google|microsoft/i.test(v.name))
    ?? candidates.find(v => v.default) ?? candidates[0];
}

export class SpeechNarrator {
  private synth: SpeechSynthesis | null = null;
  private currentUtterance: SpeechSynthesisUtterance | null = null;
  private isMuted: boolean = false;
  private rate: number = 0.9;
  private voiceURI = "";
  private isSpeaking: boolean = false;
  private isPaused: boolean = false;

  constructor() {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      this.synth = window.speechSynthesis;
    }
  }

  public get available(): boolean {
    return this.synth !== null;
  }

  public get active(): boolean {
    return this.isSpeaking && !this.isPaused;
  }

  public get paused(): boolean {
    return this.isPaused;
  }

  public get utterance(): SpeechSynthesisUtterance | null {
    return this.currentUtterance;
  }

  public get muted(): boolean {
    return this.isMuted;
  }

  public setMuted(muted: boolean): void {
    this.isMuted = muted;
    if (muted && this.synth) {
      this.synth.cancel();
      this.isSpeaking = false;
      this.isPaused = false;
    }
  }

  public setVoice(uri: string): void { this.voiceURI = uri; }

  public setRate(rate: number): void {
    this.rate = Math.max(0.5, Math.min(2.0, rate));
  }

  public speak(text: string, callbacks: SpeechCallbacks = {}): void {
    this.cancel();
    if (!this.synth || this.isMuted || !text.trim()) {
      callbacks.onStart?.();
      // If voice is muted or unavailable, simulate a timer duration for subtitle progression
      const estWords = text.trim().split(/\s+/).length;
      const durationMs = Math.max(2000, (estWords / (2.5 * this.rate)) * 1000);
      const timer = setTimeout(() => {
        this.isSpeaking = false;
        this.mockTimer = null;
        callbacks.onEnd?.();
      }, durationMs);
      this.mockTimer = timer;
      this.mockEnd = callbacks.onEnd ?? null;
      this.mockRemaining = durationMs;
      this.mockStarted = Date.now();
      this.isSpeaking = true;
      return;
    }

    this.cancel();

    const u = new SpeechSynthesisUtterance(text);
    u.rate = this.rate;
    u.pitch = 1.0;
    u.volume = 0.85;
    const preferred = selectNarrationVoice(this.synth.getVoices(), text, this.voiceURI);
    if (preferred) { u.voice = preferred; u.lang = preferred.lang; }


    u.onstart = () => {
      if (this.currentUtterance !== u) return;
      this.isSpeaking = true;
      this.isPaused = false;
      callbacks.onStart?.();
    };

    u.onboundary = (e) => {
      if (this.currentUtterance !== u) return;
      callbacks.onBoundary?.(e.charIndex, (e as any).charLength ?? 6);
    };

    u.onend = () => {
      if (this.currentUtterance !== u) return;
      this.isSpeaking = false;
      this.isPaused = false;
      this.currentUtterance = null;
      callbacks.onEnd?.();
    };

    u.onerror = (e) => {
      if (this.currentUtterance !== u) return;
      this.isSpeaking = false;
      this.isPaused = false;
      this.currentUtterance = null;
      if (e.error !== "canceled" && e.error !== "interrupted") {
        callbacks.onError?.(e);
      }
    };

    this.currentUtterance = u;
    this.synth.speak(u);
  }

  private mockTimer: ReturnType<typeof setTimeout> | null = null;
  private mockEnd: (() => void) | null = null;
  private mockRemaining = 0;
  private mockStarted = 0;

  public pause(): void {
    if (this.mockTimer) {
      clearTimeout(this.mockTimer);
      this.mockTimer = null;
      this.mockRemaining = Math.max(0, this.mockRemaining - (Date.now() - this.mockStarted));
      this.isPaused = true;
    }
    if (this.synth && this.synth.speaking && !this.synth.paused) {
      this.synth.pause();
      this.isPaused = true;
    }
  }

  public resume(): void {
    if (this.isPaused && this.mockEnd) {
      this.mockStarted = Date.now();
      this.isPaused = false;
      this.mockTimer = setTimeout(() => {
        this.isSpeaking = false;
        this.mockTimer = null;
        this.mockEnd?.();
      }, this.mockRemaining);
    }
    if (this.synth && this.synth.paused) {
      this.synth.resume();
      this.isPaused = false;
    }
  }

  public cancel(): void {
    if (this.mockTimer) clearTimeout(this.mockTimer);
    this.mockTimer = null;
    this.mockEnd = null;
    if (this.synth) {
      this.synth.cancel();
    }
    this.isSpeaking = false;
    this.isPaused = false;
    this.currentUtterance = null;
  }
}
