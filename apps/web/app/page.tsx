"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { closeSession, demoAccounts, forgetSession, history, openSession, reconcile, requestId, sendCode, settledSession, stream } from "@/lib/api";
import type { Ev } from "@/lib/protocol";
import { initial, reduce } from "@/lib/store";
import { Drawer } from "@/components/Drawer";
import { Thread } from "@/components/Thread";
import { VoiceBar } from "@/components/VoiceBar";
import { VoiceCall } from "@/lib/voice";

export type Account = { name: string; email: string; tier: string; contract: string };

export default function Page() {
  const [state, dispatch] = useReducer(reduce, initial);
  const [draft, setDraft] = useState("");
  const [drawer, setDrawer] = useState(true);
  const [selected, setSelected] = useState<string | null>(null);
  const [focus, setFocus] = useState<{ tab: string; n: number }>({ tab: "Timeline", n: 0 });   // which inspector tab was asked for
  const touched = useRef(false);        // something was sent since the page loaded
  const [accounts, setAccounts] = useState<Account[]>([]);
  const [bootError, setBootError] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const sessionRef = useRef<string | null>(null);
  sessionRef.current = state.sessionId;
  const [call, setCall] = useState<VoiceCall | null>(null);

  const boot = useCallback(async () => {
    try {
      const snap = await openSession();
      dispatch({ type: "snapshot", snap });
      // Earlier turns come back with their detail, unless the customer has already started typing by the time it arrives.
      if (snap.features?.debug_drawer) void history(snap.session_id).then((h) => { if (h?.complete && !touched.current) dispatch({ type: "hydrate", events: h.events }); }).catch(() => undefined);
      setAccounts((await demoAccounts()).accounts ?? []);
      setBootError(false);
    } catch {
      setBootError(true);
    }
  }, []);
  useEffect(() => { void boot(); }, [boot]);

  const run = useCallback(async (path: string, body: Record<string, unknown>, text?: string) => {
    if (!state.sessionId || state.busy) return;
    touched.current = true;
    dispatch({ type: "local.send", text });
    const sid = state.sessionId, rid = requestId();
    // Each event is applied once, whether it came from the stream or from the server's stored copy.
    const seen = new Set<number>();
    let ended = false;
    const apply = (ev: Ev) => {
      if (seen.has(ev.seq)) return;
      seen.add(ev.seq);
      if (ev.type === "turn.completed") ended = true;
      dispatch({ type: "event", ev });
    };
    try {
      await stream(`/api/sessions/${sid}/${path}`, { ...body, request_id: rid }, apply);
    } catch { /* decided below */ }
    if (ended) return;
    // The response ended, cleanly or not, before the turn's final event. The turn keeps running on the server, so ask
    // what became of this request: the answer waits for the turn, then carries everything that was missed.
    for (const wait of [0, 1000, 2000, 4000]) {
      if (wait) await new Promise((r) => setTimeout(r, wait));
      try {
        const found = await reconcile(sid, rid);
        found.events.forEach(apply);
        if (ended) return;
        if (found.known) { dispatch({ type: "local.settle" }); return; }   // stored without an ending: show it as cut short
        break;                                                             // never reached the server: safe to send again
      } catch { /* server unreachable: try again */ }
    }
    dispatch({ type: "local.fail" });
  }, [state.sessionId, state.busy]);

  // An answer names the proposal that is on screen, so it can never be applied to a different one.
  const proposalId = state.pending?.kind === "action" ? state.pending.id : undefined;
  // While a voice call is open, every input goes through it so that replies are spoken.
  const send = (text: string) => {
    const t = text.trim();
    if (!t) return;
    setDraft("");
    if (call) { dispatch({ type: "local.send", text: t }); call.text(t, proposalId); } else void run("turns", { type: "message", text: t, proposal_id: proposalId }, t);
  };
  const confirm = (approved: boolean) => (call ? call.confirm(approved, proposalId) : run("turns", { type: "confirm_action", approved, proposal_id: proposalId }));
  const verify = (email: string, code: string) => (call ? call.verify(email, code) : run("verification", { email, code }));
  const endVoice = useCallback(() => {
    setCall((c) => { c?.stop(); return null; });
    dispatch({ type: "voice.active", on: false });
    // A hangup can cut a turn short. Take the lasting state (pending step, identity, lock) from the server.
    const sid = sessionRef.current;
    if (sid) void settledSession(sid).then((snap) => { if (snap && sessionRef.current === sid) dispatch({ type: "sync", snap }); }).catch(() => undefined);
  }, []);
  const startVoice = async () => {
    if (!state.sessionId || call) return;
    touched.current = true;
    const c = new VoiceCall(state.sessionId, (ev) => dispatch({ type: "event", ev }), endVoice);
    try {
      await c.start(state.features?.voice.stt[0] !== "simulated");
      setCall(c);
      dispatch({ type: "voice.active", on: true });
    } catch {
      c.stop();
      dispatch({ type: "local.fail" });
    }
  };
  // Hang up when the page goes away. A ref keeps this from firing on re-renders (or on React's dev double-mount).
  const callRef = useRef<VoiceCall | null>(null);
  callRef.current = call;
  useEffect(() => () => { callRef.current?.stop(); }, []);
  const restart = async () => {
    if (state.sessionId) await Promise.race([closeSession(state.sessionId), new Promise((r) => setTimeout(r, 4000))]);   // note first, but never block on it
    forgetSession();
    window.location.reload();
  };

  const features = state.features;
  const last = state.turns[state.turns.length - 1];
  const shown = state.turns.find((t) => t.id === selected) ?? last;

  return (
    <div className={`shell ${drawer && features?.debug_drawer ? "with-drawer" : ""}`}>
      <main className="chat">
        <header className="bar">
          <div>
            <strong>Loopp Support</strong>
            <span className={`pill ${state.identity}`}>{state.identity === "verified" ? `Verified${state.plan ? ` · ${state.plan}` : ""}` : state.identity === "locked" ? "Verification locked" : "Not verified"}</span>
            {features?.mode === "scripted" && <span className="pill muted" title="No API keys configured: a deterministic scripted model is answering.">Scripted mode</span>}
          </div>
          <div className="bar-actions">
            <button className="ghost" onClick={restart}>New conversation</button>
            {features?.console && <a className="ghost" href="/console" target="_blank" rel="noreferrer">Support console</a>}
            {features?.debug_drawer && <button className="ghost" onClick={() => setDrawer(!drawer)}>{drawer ? "Hide" : "Show"} inspector</button>}
          </div>
        </header>

        {bootError && <div className="banner error">Can’t reach the support service. <button className="link" onClick={boot}>Retry</button></div>}
        {state.offline && <div className="banner error">That message didn’t go through. Check the connection and try again.</div>}
        {state.locked && <div className="banner warn">This conversation is locked for security review. Start a new conversation to continue.</div>}

        <Thread state={state} accounts={accounts} selected={shown?.id ?? null} onSelect={setSelected}
          onGrounding={(id) => { setSelected(id); setDrawer(true); setFocus({ tab: "Grounding", n: Date.now() }); }}
          onConfirm={confirm} onVerify={verify} onSuggest={send}
          onSendCode={(email) => sendCode(state.sessionId!, email)} />

        {state.codeNotice && (
          <div className="toast" role="status">
            <div><strong>Simulated email</strong> to {state.codeNotice.to}</div>
            <div>Your verification code is <span className="otp">{state.codeNotice.code}</span></div>
            <div className="muted small">Shown here because this build has no mail system. Valid for 10 minutes, once.</div>
            <button className="link" onClick={() => dispatch({ type: "code.dismiss" })}>Dismiss</button>
          </div>
        )}

        {call && <VoiceBar call={call} voice={state.voice} onEnd={endVoice} />}
        <footer className="composer">
          <textarea ref={input} value={draft} rows={1} placeholder={state.pending?.kind === "action" ? "Reply yes to confirm, or say what you’d like instead" : "Ask about billing, plans, your contract or our policies"}
            onChange={(e) => setDraft(e.target.value)} disabled={!state.sessionId || state.locked}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(draft); } }} />
          <button className={`voice ${call ? "on" : ""}`} onClick={call ? endVoice : startVoice} disabled={!features?.voice.available || state.locked}
            title={features?.voice.available ? (call ? "End voice" : "Start voice") : "No speech engine is configured."} aria-pressed={!!call} aria-label="Voice mode">🎙</button>
          <button className="primary" onClick={() => send(draft)} disabled={state.busy || !draft.trim() || state.locked}>{state.busy ? "Working…" : "Send"}</button>
        </footer>
      </main>
      {drawer && features?.debug_drawer && <Drawer state={state} turn={shown} sessionId={state.sessionId} focus={focus} />}
    </div>
  );
}
