"use client";

import { useEffect, useRef, useState } from "react";
import type { VoiceCall } from "@/lib/voice";
import type { VoiceState } from "@/lib/protocol";

const LABEL: Record<string, string> = { idle: "Connecting", listening: "Listening", thinking: "Thinking", speaking: "Speaking" };

function Wave({ call, state }: { call: VoiceCall; state: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let raf = 0;
    const data = new Uint8Array(1024);        // about 20 ms of signal per frame
    const draw = () => {
      const c = canvas.current;
      const g = c?.getContext("2d");
      if (c && g) {
        const style = getComputedStyle(c);
        g.clearRect(0, 0, c.width, c.height);
        // Two live waveforms: the microphone on top, the assistant's voice below.
        const rows: [AnalyserNode | undefined, string][] = [[call.micLevel, style.getPropertyValue("--user")], [call.outLevel, style.getPropertyValue("--accent")]];
        rows.forEach(([node, color], row) => {
          if (node) node.getByteTimeDomainData(data); else data.fill(128);
          const mid = (c.height / 4) * (row * 2 + 1);
          const amp = c.height / 4 - 2;
          g.strokeStyle = color || "#888";
          g.lineWidth = 1.5;
          g.beginPath();
          for (let i = 0; i < data.length; i++) {
            const y = mid + Math.max(-1, Math.min(1, ((data[i] - 128) / 128) * 3)) * amp;      // gain 3: speech rarely fills the range
            if (i === 0) g.moveTo(0, y); else g.lineTo((i / (data.length - 1)) * c.width, y);
          }
          g.stroke();
        });
      }
      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [call, state]);
  return <canvas ref={canvas} width={480} height={56} className="wave" aria-label="Audio waveforms: you on top, the assistant below" />;
}

export function VoiceBar({ call, voice, onEnd }: { call: VoiceCall; voice: VoiceState; onEnd: () => void }) {
  const [typed, setTyped] = useState("");
  const simulated = voice.stt === "simulated";
  return (
    <div className="voicebar">
      <div className="voice-top">
        <span className={`voice-state ${voice.state}`}>{LABEL[voice.state] ?? voice.state}</span>
        <Wave call={call} state={voice.state} />
        <button className="ghost" onClick={onEnd}>End voice</button>
      </div>
      <div className="voice-line">{voice.partial || (voice.state === "listening" ? (simulated ? "No speech engine is configured." : "Go ahead, I’m listening.") : " ")}</div>
      {call.micError && <div className="notice">{call.micError} You can still type.</div>}
      {voice.notice && <div className="notice">{voice.notice}</div>}
      {simulated && (
        <form className="fields" onSubmit={(e) => { e.preventDefault(); if (typed.trim()) { call.say(typed.trim()); setTyped(""); } }}>
          <input value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="Type what you would say (simulated speech)" aria-label="Simulated speech" />
          <button className="ghost">Say it</button>
        </form>
      )}
      <div className="muted small">Listening: {voice.stt ?? "none"} · Speaking: {voice.tts ?? "text only"}{voice.tts === "tones" ? " (placeholder tones, not speech)" : ""}</div>
    </div>
  );
}
