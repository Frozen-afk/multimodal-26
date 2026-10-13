import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type AgentScene, type AgentStoryboard } from "../api";
import { Icon } from "../Icon";
import { AgentAvatar, type AgentMood } from "./AgentAvatar";
import { FastDoubtBar } from "./FastDoubtBar";
import { SpeechNarrator } from "./SpeechNarrator";
import { VideoStageCanvas } from "./VideoStageCanvas";

export type ViewMode = "theater" | "pip";

interface Props {
  courseId: number;
  studentId?: number | null;
  topicId?: number;
  conceptName?: string;
  sourceId?: number;
  page?: number;
  onClose: () => void;
  onOpenCitation?: (c: any) => void;
}

export function AgentVideoModal({
  courseId,
  studentId,
  topicId,
  conceptName,
  sourceId,
  page,
  onClose,
  onOpenCitation,
}: Props) {
  const [viewMode, setViewMode] = useState<ViewMode>("theater");
  const [storyboard, setStoryboard] = useState<AgentStoryboard | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const advanceTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [sceneIdx, setSceneIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const playing = useRef(false);
  const setPlayback = useCallback((value: boolean) => { playing.current = value; setIsPlaying(value); }, []);
  const [isMuted, setIsMuted] = useState(false);
  const [speed, setSpeed] = useState(0.9);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [voiceURI, setVoiceURI] = useState("");
  const [subtitles, setSubtitles] = useState("");
  const [charHighlight, setCharHighlight] = useState<{ start: number; len: number }>({ start: 0, len: 0 });
  const [agentMood, setAgentMood] = useState<AgentMood>("speaking");

  const narrator = useMemo(() => new SpeechNarrator(), []);
  const modalRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    modalRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
    return () => previous?.focus();
  }, []);

  useEffect(() => {
    const synth = window.speechSynthesis;
    if (!synth) return;
    const update = () => setVoices(synth.getVoices());
    update();
    synth.addEventListener("voiceschanged", update);
    return () => synth.removeEventListener("voiceschanged", update);
  }, []);

  // Load Storyboard
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setStoryboard(null);
    setPlayback(false);

    api
      .agentStoryboard(courseId, {
        topic_id: topicId,
        concept_name: conceptName,
        source_id: sourceId,
        page,
      })
      .then((data) => {
        if (active) {
          setStoryboard(data);
          setSceneIdx(0);
          setLoading(false);
        }
      })
      .catch((err: Error) => {
        if (active) {
          setError(err.message || "The walkthrough could not be prepared. Please try again later.");
          setLoading(false);
        }
      });

    return () => {
      active = false;
      if (advanceTimer.current) clearTimeout(advanceTimer.current);
      narrator.cancel();
    };
  }, [courseId, topicId, conceptName, sourceId, page, narrator]);

  const currentScene: AgentScene | undefined = storyboard?.scenes[sceneIdx];

  // Play Scene Narration
  const playScene = useCallback(
    (scene: AgentScene) => {
      narrator.setRate(speed);
      narrator.setVoice(voiceURI);
      narrator.setMuted(isMuted);
      setSubtitles(scene.narration);
      setCharHighlight({ start: 0, len: 0 });
      setAgentMood("speaking");
      setPlayback(true);

      narrator.speak(scene.narration, {
        onBoundary: (charIndex, charLength) => {
          setCharHighlight({ start: charIndex, len: charLength });
        },
        onEnd: () => {
          setAgentMood("idle");
          // If there is a next scene, auto-advance smoothly
          if (storyboard && sceneIdx < storyboard.scenes.length - 1) {
            advanceTimer.current = setTimeout(() => {
              setSceneIdx((prev) => prev + 1);
            }, 800);
          } else {
            setPlayback(false);
          }
        },
        onError: () => {
          setAgentMood("idle");
          setPlayback(false);
        },
      });
    },
    [narrator, speed, voiceURI, isMuted, storyboard, sceneIdx, setPlayback]
  );

  // Wait for an explicit Play gesture; browsers may block automatic speech.
  useEffect(() => {
    if (currentScene && !loading) {
      setSubtitles(currentScene.narration);
      if (playing.current) playScene(currentScene);
    }
    return () => { if (advanceTimer.current) clearTimeout(advanceTimer.current); };
  }, [sceneIdx, loading, currentScene, playScene]);

  // Pause / Resume Controls
  const togglePlayPause = () => {
    if (isPlaying) {
      if (advanceTimer.current) clearTimeout(advanceTimer.current);
      narrator.pause();
      setPlayback(false);
      setAgentMood("idle");
    } else {
      if (narrator.paused) {
        narrator.resume();
        setPlayback(true);
        setAgentMood("speaking");
      } else if (currentScene) {
        playScene(currentScene);
      }
    }
  };

  const handleNext = () => {
    if (storyboard && sceneIdx < storyboard.scenes.length - 1) {
      narrator.cancel();
      setSceneIdx(sceneIdx + 1);
    }
  };

  const handlePrev = () => {
    if (sceneIdx > 0) {
      narrator.cancel();
      setSceneIdx(sceneIdx - 1);
    }
  };

  const toggleMute = () => {
    const nextMuted = !isMuted;
    setIsMuted(nextMuted);
    narrator.setMuted(nextMuted);
  };

  const cycleSpeed = () => {
    const speeds = [0.9, 1.0, 1.25, 1.5];
    const next = speeds[(speeds.indexOf(speed) + 1) % speeds.length];
    setSpeed(next);
    narrator.setRate(next);
  };

  // Keyboard Navigation
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (e.key === "Escape") { onClose(); return; }
      if (e.key === "Tab") {
        const controls = Array.from(modalRef.current?.querySelectorAll<HTMLElement>("button:not(:disabled), input:not(:disabled), a[href]") ?? []);
        const first = controls[0], last = controls.at(-1);
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last?.focus(); }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first?.focus(); }
        return;
      }
      if (target.closest("input, textarea")) return;

      if (e.key === " " || e.key === "Spacebar") {
        e.preventDefault();
        togglePlayPause();
      } else if (e.key === "ArrowRight") {
        handleNext();
      } else if (e.key === "ArrowLeft") {
        handlePrev();
      } else if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlayPause, handleNext, handlePrev, onClose]);

  // Doubt Answering Pause / Resume
  const handleStartDoubt = () => {
    if (advanceTimer.current) clearTimeout(advanceTimer.current);
    narrator.pause();
    setPlayback(false);
    setAgentMood("thinking");
  };

  const handleResumeVideo = () => {
    setAgentMood("speaking");
    setPlayback(true);
    if (narrator.paused) {
      narrator.resume();
    } else if (currentScene) {
      playScene(currentScene);
    }
  };

  return (
    <div
      ref={modalRef}
      className={`agent-video-overlay mode-${viewMode}`}
      role="dialog"
      aria-modal="true"
      aria-label="Agentic Video Explainer"
    >
      <div className="agent-video-window glass-panel">
        {/* Top Navigation Bar */}
        <header className="video-modal-header">
          <div className="header-left">
            <span className="agent-pill-badge">
              <span className="live-pulse" /> Agent Video Explainer
            </span>
            <h2 className="header-topic-title">
              {storyboard?.topic_name ?? "Loading Topic..."}
            </h2>
            {storyboard && (
              <span className="header-scene-tag">
                Scene {sceneIdx + 1} of {storyboard.scenes.length}
              </span>
            )}
          </div>

          <div className="header-right">
            <select aria-label="Narration voice" className="action-pill-btn voice-choice" value={voiceURI}
                    onChange={e => setVoiceURI(e.target.value)}>
              <option value="">Gentle automatic voice</option>
              {voices.map(v => <option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang})</option>)}
            </select>
            {/* Speed Pill */}
            <button
              type="button"
              className="action-pill-btn"
              title="Playback Speed"
              onClick={cycleSpeed}
            >
              {speed}x
            </button>

            {/* Mute Pill */}
            <button
              type="button"
              className="action-pill-btn"
              title={isMuted ? "Unmute Voice" : "Mute Voice"}
              onClick={toggleMute}
            >
              <span aria-hidden="true" style={{ fontSize: "12px" }}>{isMuted ? "🔇" : "🔊"}</span>
              <span>{isMuted ? "Muted" : "Voice On"}</span>
            </button>

            {/* View Mode Toggle: Theater ↔ PIP */}
            <button
              type="button"
              className="action-pill-btn"
              title={viewMode === "theater" ? "Minimize to Picture-in-Picture" : "Expand to Theater"}
              onClick={() => setViewMode(viewMode === "theater" ? "pip" : "theater")}
            >
              <Icon name={viewMode === "theater" ? "cards" : "progress"} size={14} />
              <span>{viewMode === "theater" ? "PIP" : "Theater"}</span>
            </button>

            {/* Close Button */}
            <button
              type="button"
              className="modal-close-btn"
              onClick={onClose}
              aria-label="Close explainer"
            >
              <Icon name="close" size={16} />
            </button>
          </div>
        </header>

        {/* Loading Spinner */}
        {loading && (
          <div className="stage-loading-wrap" role="status">
            <AgentAvatar mood="thinking" size={72} />
            <p className="loading-stage-text">Preparing interactive video explainer…</p>
          </div>
        )}

        {error && <p role="alert" className="fast-error-text">{error}</p>}

        {/* Main Stage Content */}
        {!loading && currentScene && (
          <div className="agent-video-body">
            {/* Stage Layout: Host Avatar + Visual Canvas */}
            <div className="stage-canvas-row">
              <div className="stage-host-sidebar">
                <AgentAvatar mood={agentMood} size={viewMode === "theater" ? 80 : 54} />
                <div className="host-caption">
                  <span className="host-name">Agent Tutor</span>
                  <span className="host-status">
                    {agentMood === "speaking"
                      ? "Explaining..."
                      : agentMood === "thinking"
                      ? "Answering Doubt"
                      : "Ready"}
                  </span>
                </div>
              </div>

              <div className="stage-visual-container">
                <div className="scene-header-strip">
                  <span className="scene-num">#{currentScene.id}</span>
                  <h3 className="scene-title">{currentScene.title}</h3>
                </div>
                <VideoStageCanvas
                  visual={currentScene.visual}
                  onOpenCitation={onOpenCitation}
                />
              </div>
            </div>

            {/* Karaoke-Style Live Captions / Subtitles */}
            <div className="stage-subtitles-bar" aria-live="polite">
              <span className="subtitles-icon">💬</span>
              <p className="subtitles-text">
                {charHighlight.len > 0 ? (
                  <>
                    <span className="spoken-prior">
                      {subtitles.slice(0, charHighlight.start)}
                    </span>
                    <mark className="spoken-active">
                      {subtitles.slice(charHighlight.start, charHighlight.start + charHighlight.len)}
                    </mark>
                    <span className="spoken-next">
                      {subtitles.slice(charHighlight.start + charHighlight.len)}
                    </span>
                  </>
                ) : (
                  subtitles
                )}
              </p>
            </div>

            {/* Timeline Scrubber & Video Controls */}
            <div className="video-scrubber-row">
              <div className="scrubber-timeline">
                {storyboard?.scenes.map((sc, i) => (
                  <button
                    key={sc.id}
                    type="button"
                    className={`timeline-scene-tick ${i === sceneIdx ? "active" : ""} ${i < sceneIdx ? "completed" : ""}`}
                    onClick={() => {
                      narrator.cancel();
                      setSceneIdx(i);
                    }}
                    title={`Scene ${i + 1}: ${sc.title}`}
                  >
                    <span className="tick-label">{i + 1}. {sc.title}</span>
                  </button>
                ))}
              </div>

              <div className="scrubber-buttons">
                <button
                  type="button"
                  className="control-icon-btn"
                  disabled={sceneIdx === 0}
                  onClick={handlePrev}
                  aria-label="Previous scene"
                >
                  ◀
                </button>
                <button
                  type="button"
                  className="control-icon-btn play-pause-btn"
                  onClick={togglePlayPause}
                  aria-label={isPlaying ? "Pause video" : "Play video"}
                >
                  {isPlaying ? "❚❚" : "▶"}
                </button>
                <button
                  type="button"
                  className="control-icon-btn"
                  disabled={!storyboard || sceneIdx === storyboard.scenes.length - 1}
                  onClick={handleNext}
                  aria-label="Next scene"
                >
                  ▶
                </button>
              </div>
            </div>

            {/* Fast Q&A Drawer Bar */}
            <FastDoubtBar key={currentScene.id}
              courseId={courseId}
              studentId={studentId}
              topic={storyboard?.topic_name ?? ""}
              currentSceneTitle={currentScene.title}
              currentSceneNarration={currentScene.narration}
              unitId={currentScene.visual.unit_id}
              onOpenCitation={onOpenCitation}
              quickQuestions={currentScene.quick_questions}
              onStartDoubt={handleStartDoubt}
              onResumeVideo={handleResumeVideo}
            />
          </div>
        )}
      </div>
    </div>
  );
}
