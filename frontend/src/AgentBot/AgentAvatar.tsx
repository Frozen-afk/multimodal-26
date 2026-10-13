import { useEffect, useState } from "react";

export type AgentMood = "speaking" | "listening" | "thinking" | "idle";

interface Props {
  mood?: AgentMood;
  size?: number;
  className?: string;
  label?: string;
}

/** Animated AI Agent Host Avatar with state-driven visualizer waveforms and orbital rings. */
export function AgentAvatar({ mood = "idle", size = 64, className = "", label }: Props) {
  const [blink, setBlink] = useState(false);

  useEffect(() => {
    const interval = setInterval(() => {
      setBlink(true);
      setTimeout(() => setBlink(false), 180);
    }, 4000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div
      className={`agent-avatar-wrap mood-${mood} ${className}`}
      style={{ width: size, height: size }}
      role="img"
      aria-label={label ?? `AI Agent Tutor: ${mood}`}
    >
      <div className="agent-orb">
        {/* Glow halo */}
        <div className="orb-halo" />

        {/* Orbiting particles for thinking state */}
        {mood === "thinking" && <div className="orb-particles" />}

        {/* SVG Core Face / Orb */}
        <svg
          viewBox="0 0 100 100"
          className="orb-svg"
          xmlns="http://www.w3.org/2000/svg"
        >
          <defs>
            <linearGradient id="orbGradient" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#6366f1" />
              <stop offset="50%" stopColor="#8b5cf6" />
              <stop offset="100%" stopColor="#ec4899" />
            </linearGradient>
            <linearGradient id="eyeGradient" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#ffffff" />
              <stop offset="100%" stopColor="#e0e7ff" />
            </linearGradient>
            <filter id="orbGlow" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="3" result="blur" />
              <feComposite in="SourceGraphic" in2="blur" operator="over" />
            </filter>
          </defs>

          {/* Core Body */}
          <circle cx="50" cy="50" r="44" fill="url(#orbGradient)" filter="url(#orbGlow)" />

          {/* Inner Accent Ring */}
          <circle
            cx="50"
            cy="50"
            r="38"
            fill="none"
            stroke="rgba(255,255,255,0.25)"
            strokeWidth="1.5"
            strokeDasharray={mood === "thinking" ? "6, 4" : "none"}
            className={mood === "thinking" ? "spin-ring" : ""}
          />

          {/* Friendly Eyes */}
          <g className={`orb-eyes ${blink ? "blinking" : ""}`}>
            <ellipse
              cx="38"
              cy={blink ? "48" : "44"}
              rx="4.5"
              ry={blink ? "1" : "5.5"}
              fill="url(#eyeGradient)"
            />
            <ellipse
              cx="62"
              cy={blink ? "48" : "44"}
              rx="4.5"
              ry={blink ? "1" : "5.5"}
              fill="url(#eyeGradient)"
            />
            {!blink && (
              <>
                <circle cx="40" cy="42" r="1.5" fill="#ffffff" />
                <circle cx="64" cy="42" r="1.5" fill="#ffffff" />
              </>
            )}
          </g>

          {/* Expressive Mouth / Sound Wave */}
          {mood === "speaking" ? (
            <g className="speaking-wave">
              <path
                d="M 36 62 Q 50 72 64 62"
                stroke="#ffffff"
                strokeWidth="3"
                strokeLinecap="round"
                fill="none"
              />
            </g>
          ) : mood === "listening" ? (
            <path
              d="M 40 64 Q 50 68 60 64"
              stroke="#ffffff"
              strokeWidth="2.5"
              strokeLinecap="round"
              fill="none"
            />
          ) : mood === "thinking" ? (
            <circle cx="50" cy="62" r="2.5" fill="#ffffff" />
          ) : (
            <path
              d="M 40 62 Q 50 68 60 62"
              stroke="#ffffff"
              strokeWidth="2.5"
              strokeLinecap="round"
              fill="none"
            />
          )}
        </svg>

        {/* Audio Reactive Waves when speaking */}
        {mood === "speaking" && (
          <div className="avatar-waves">
            <span className="wave-bar bar-1" />
            <span className="wave-bar bar-2" />
            <span className="wave-bar bar-3" />
            <span className="wave-bar bar-4" />
          </div>
        )}
      </div>
    </div>
  );
}
