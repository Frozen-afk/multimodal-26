import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router";
import { describe, expect, test, vi } from "vitest";
import { AgentAvatar } from "./AgentBot/AgentAvatar";
import { AgentBotFab } from "./AgentBot/AgentBotFab";
import { FastDoubtBar } from "./AgentBot/FastDoubtBar";
import { SpeechNarrator, selectNarrationVoice } from "./AgentBot/SpeechNarrator";
import { VideoStageCanvas } from "./AgentBot/VideoStageCanvas";

describe("Agent Bot & Video Explainer", () => {
  test("AgentAvatar renders svg face and mood classes", () => {
    const idleHtml = renderToStaticMarkup(<AgentAvatar mood="idle" size={48} />);
    expect(idleHtml).toContain("agent-avatar-wrap");
    expect(idleHtml).toContain("mood-idle");

    const speakingHtml = renderToStaticMarkup(<AgentAvatar mood="speaking" size={64} />);
    expect(speakingHtml).toContain("mood-speaking");
    expect(speakingHtml).toContain("avatar-waves");

    const thinkingHtml = renderToStaticMarkup(<AgentAvatar mood="thinking" size={64} />);
    expect(thinkingHtml).toContain("mood-thinking");
    expect(thinkingHtml).toContain("orb-particles");
  });

  test("AgentBotFab is hidden without active course and renders with active course", () => {
    const hidden = renderToStaticMarkup(
      <MemoryRouter>
        <AgentBotFab courseId={null} />
      </MemoryRouter>
    );
    expect(hidden).toBe("");

    const active = renderToStaticMarkup(
      <MemoryRouter>
        <AgentBotFab courseId={1} studentId={2} />
      </MemoryRouter>
    );
    expect(active).toContain("agent-bot-fab-btn");
    expect(active).toContain("Explain with Agent Video");
  });

  test("VideoStageCanvas renders takeaway bullets, badge, and math", () => {
    const takeawayHtml = renderToStaticMarkup(
      <VideoStageCanvas
        visual={{
          type: "takeaway",
          badge: "Core Intuition",
          bullets: ["Key intuition point", "Second point"],
        }}
      />
    );
    expect(takeawayHtml).toContain("Core Intuition");
    expect(takeawayHtml).toContain("Key intuition point");
    expect(takeawayHtml).toContain("Second point");

    const mathHtml = renderToStaticMarkup(
      <VideoStageCanvas
        visual={{
          type: "math",
          latex: "E = mc^2",
          explanation: "Mass-energy equivalence",
          badge: "Physics Formula",
        }}
      />
    );
    expect(mathHtml).toContain("Physics Formula");
    expect(mathHtml).toContain("Mass-energy equivalence");
  });

  test("FastDoubtBar renders contextual prompt chips and fast input", () => {
    const html = renderToStaticMarkup(
      <FastDoubtBar
        courseId={1}
        topic="Backpropagation"
        currentSceneTitle="Scene 1"
        currentSceneNarration="Narration text"
        quickQuestions={["Explain simpler", "Why is it important?"]}
        onStartDoubt={() => {}}
        onResumeVideo={() => {}}
      />
    );
    expect(html).toContain("Explain simpler");
    expect(html).toContain("Why is it important?");
    expect(html).toContain("Ask a short question fast...");
  });

  test("caption-only playback pauses, resumes and cancels its timer", () => {
    vi.useFakeTimers();
    const narrator = new SpeechNarrator();
    const end = vi.fn();
    narrator.speak("A short course passage", { onEnd: end });
    vi.advanceTimersByTime(500);
    narrator.pause();
    vi.advanceTimersByTime(5000);
    expect(end).not.toHaveBeenCalled();
    narrator.resume();
    vi.advanceTimersByTime(2000);
    expect(end).toHaveBeenCalledTimes(1);
    narrator.speak("Another passage", { onEnd: end });
    narrator.cancel();
    vi.advanceTimersByTime(5000);
    expect(end).toHaveBeenCalledTimes(1);
    vi.useRealTimers();
  });

  test("voice choice prefers a natural voice in the passage language and respects explicit selection", () => {
    const voice = (name: string, lang: string, isDefault = false) => ({ name, lang, voiceURI: name, default: isDefault, localService: true });
    const voices = [voice("English Default", "en-US", true), voice("Samantha", "en-US"), voice("Hindi Natural", "hi-IN")];
    expect(selectNarrationVoice(voices, "Explain gradient descent")?.name).toBe("Samantha");
    expect(selectNarrationVoice(voices, "यह कैसे काम करता है?")?.name).toBe("Hindi Natural");
    expect(selectNarrationVoice(voices, "Hello", "English Default")?.name).toBe("English Default");
    expect(selectNarrationVoice([], "Hello")).toBeUndefined();
  });

  test("narration uses a slower rate and reduced volume", () => {
    const speak = vi.fn();
    const cancel = vi.fn();
    const voice = { name: "Samantha", lang: "en-US", voiceURI: "samantha", default: false, localService: true };
    vi.stubGlobal("window", { speechSynthesis: { getVoices: () => [voice], speak, cancel } });
    vi.stubGlobal("SpeechSynthesisUtterance", class { constructor(public text: string) {} });
    try {
      new SpeechNarrator().speak("Let's work through this together.");
      const utterance = speak.mock.calls[0][0];
      expect(utterance.rate).toBe(0.9);
      expect(utterance.volume).toBe(0.85);
      expect(utterance.voice).toBe(voice);
    } finally { vi.unstubAllGlobals(); }
  });

  test("SpeechNarrator controls rate and muting cleanly", () => {
    const narrator = new SpeechNarrator();
    expect(narrator.muted).toBe(false);
    narrator.setMuted(true);
    expect(narrator.muted).toBe(true);

    narrator.setRate(1.5);
    narrator.setRate(3.0); // clamped to 2.0 max
    narrator.setRate(0.1); // clamped to 0.5 min
  });
});
