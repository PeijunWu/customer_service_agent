"use client";

import { useEffect, useRef, useState } from "react";
import type { Account } from "@/app/page";
import type { State, Tool, Turn } from "@/lib/protocol";

const TOOL_LABEL: Record<string, string> = {
  verify_identity: "Verifying identity", get_subscription: "Checking subscription", get_contract_status: "Checking contract", get_customer_history: "Looking up earlier conversations",
  search_policy_docs: "Reading policy", execute_action: "Account action", escalate_to_human: "Handing off to a person",
};
const SUGGESTIONS = ["I’d like a refund for my last invoice", "What are your support hours?", "What plan am I on?", "Upgrade me to the enterprise plan", "Do you offer HIPAA compliance?"];

function ToolRow({ tool }: { tool: Tool }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`tool ${tool.status}`}>
      <button className="tool-head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <span className="dot" />
        <span className="tool-name">{TOOL_LABEL[tool.name] ?? tool.name}</span>
        <span className="tool-meta">
          {tool.status === "running" && "running"}
          {tool.status === "waiting" && "waiting for you"}
          {tool.status === "retrying" && `retrying (${tool.retries})`}
          {tool.status === "done" && `${tool.ms ?? "–"} ms${tool.retries ? ` · ${tool.retries} retr${tool.retries > 1 ? "ies" : "y"}` : ""}`}
          {tool.status === "failed" && "failed"}
        </span>
      </button>
      {open && <pre className="tool-body">{tool.name}({JSON.stringify(tool.args ?? {})}){"\n"}{tool.result ?? "…"}</pre>}
    </div>
  );
}

type SendCode = (email: string) => Promise<{ message: string; simulated: { to: string; code: string } | null }>;

function VerifyForm({ accounts, onVerify, onSendCode, busy, attemptsLeft }: { accounts: Account[]; onVerify: (e: string, c: string) => void; onSendCode: SendCode; busy: boolean; attemptsLeft?: number }) {
  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [sent, setSent] = useState<Awaited<ReturnType<SendCode>> | null>(null);
  const [sending, setSending] = useState(false);
  const send = async () => {
    if (!email.trim() || sending) return;
    setSending(true);
    try { setSent(await onSendCode(email)); } catch { setSent({ message: "The code could not be sent. Please try again.", simulated: null }); }
    setSending(false);
  };
  return (
    <form className="card" onSubmit={(e) => { e.preventDefault(); onVerify(email, code); }}>
      <div className="card-title">Verify your identity</div>
      <p className="card-note">These details go straight to the verification service. The assistant never sees them.</p>
      {attemptsLeft !== undefined && (
        <p className="card-note bad">That didn’t match. {attemptsLeft} attempt{attemptsLeft === 1 ? "" : "s"} left before this conversation is locked and passed to a person.</p>
      )}
      <div className="fields">
        <input type="email" required placeholder="Email" value={email} onChange={(e) => { setEmail(e.target.value); setSent(null); }} autoComplete="off" />
        <button type="button" className="ghost" onClick={send} disabled={sending || !email.trim()} title="Send a one-time verification code to this address">✉ Send verification code</button>
      </div>
      {sent && <p className="card-note">{sent.message}</p>}
      {sent?.simulated && (
        <p className="callout">Simulated email to {sent.simulated.to}: your verification code is <span className="otp">{sent.simulated.code}</span>
          <span className="muted small"> (shown here because this build has no mail system)</span></p>
      )}
      <div className="fields">
        <input inputMode="numeric" required placeholder="6-digit code" value={code} onChange={(e) => setCode(e.target.value)} autoComplete="off" maxLength={12} />
        <button className="primary" disabled={busy}>Verify</button>
      </div>
      {accounts.length > 0 && (
        <details className="demo">
          <summary>Demo accounts (synthetic data)</summary>
          {accounts.map((a) => (
            <button type="button" key={a.email} className="demo-row" onClick={() => { setEmail(a.email); setSent(null); }}>
              <span>{a.name}</span><span className="muted">{a.tier} · contract {a.contract.replace("_", " ")}</span>
            </button>
          ))}
        </details>
      )}
    </form>
  );
}

function TurnView({ turn, isLast, state, accounts, selected, onSelect, onGrounding, onConfirm, onVerify, onSendCode }: {
  turn: Turn; isLast: boolean; state: State; accounts: Account[]; selected: boolean;
  onSelect: () => void; onGrounding: () => void; onConfirm: (ok: boolean) => void; onVerify: (e: string, c: string) => void; onSendCode: SendCode;
}) {
  const pending = isLast ? state.pending : null;
  const live = turn.steps.find((s) => !s.done);
  const hasAgent = turn.tools.length > 0 || turn.text || live || pending || turn.error || turn.flags.length > 0;
  if (!turn.user && !hasAgent && turn.notices.length === 0) return null;     // e.g. an earlier failed identity check: nothing to show
  return (
    <div className={`turn ${selected ? "selected" : ""}`} onClick={onSelect}>
      {turn.user && <div className="bubble user">{turn.voice && <span title="Spoken" aria-label="Spoken">🎙 </span>}{turn.user}</div>}
      {hasAgent && (
        <div className="agent">
          {turn.flags.map((f, i) => <div key={i} className="flag">Security check: {f.category.replace(/_/g, " ")}{f.verdict ? ` (${f.verdict})` : ""}</div>)}
          {turn.tools.length > 0 && <div className="tools">{turn.tools.map((t) => <ToolRow key={t.id} tool={t} />)}</div>}
          {live && !turn.text && <div className="step"><span className="spinner" />{live.label ?? live.step}</div>}
          {turn.notices.map((n, i) => <div key={i} className="notice">{n}</div>)}
          {turn.text && (
            <div className="bubble assistant">
              {turn.text}
              {turn.done && (turn.citations.length > 0 || (turn.confidence !== null && !turn.escalation)) && (
                <div className="meta">
                  {turn.citations.map((c, i) => <span key={`${c.doc_id}-${i}`} className="chip">Source: {c.title}</span>)}
                  {turn.confidence !== null && !turn.escalation && (
                    <button className="chip ok" title="Show what this was checked against" onClick={(e) => { e.stopPropagation(); onGrounding(); }}>
                      Checked against records · {Math.round(turn.confidence * 100)}%
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
          {turn.escalation && <div className="card handoff"><div className="card-title">Handed to a person</div><p className="card-note">Ticket {turn.escalation.ticket_id} · reason: {turn.escalation.reason.replace(/_/g, " ")}</p></div>}
          {turn.error && <div className="card bad-card"><div className="card-title">Something went wrong</div><p className="card-note">{turn.error.message}</p></div>}
          {pending?.kind === "action" && (
            <div className="card confirm">
              <div className="card-title">Please confirm</div>
              <p className="summary">{pending.summary}</p>
              <p className="card-note">Based on your account records. Nothing changes until you confirm.</p>
              <div className="fields">
                <button className="primary" disabled={state.busy} onClick={(e) => { e.stopPropagation(); onConfirm(true); }}>Confirm</button>
                <button className="ghost" disabled={state.busy} onClick={(e) => { e.stopPropagation(); onConfirm(false); }}>Cancel</button>
              </div>
            </div>
          )}
          {pending?.kind === "verification" && state.identity !== "locked" && <VerifyForm accounts={accounts} onVerify={onVerify} onSendCode={onSendCode} busy={state.busy} attemptsLeft={pending.attempts_left} />}
        </div>
      )}
    </div>
  );
}

export function Thread({ state, accounts, selected, onSelect, onGrounding, onConfirm, onVerify, onSuggest, onSendCode }: {
  state: State; accounts: Account[]; selected: string | null; onSelect: (id: string) => void; onGrounding: (id: string) => void;
  onConfirm: (ok: boolean) => void; onVerify: (e: string, c: string) => void; onSuggest: (t: string) => void; onSendCode: SendCode;
}) {
  const end = useRef<HTMLDivElement>(null);
  const lastText = state.turns[state.turns.length - 1]?.text;
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [state.turns.length, lastText, state.pending]);
  return (
    <section className="thread" aria-live="polite">
      {state.turns.length === 0 && (
        <div className="empty">
          <h1>How can we help?</h1>
          <p>Ask about billing, plans, your contract or our support policies.</p>
          <div className="suggestions">{SUGGESTIONS.map((s) => <button key={s} className="ghost" onClick={() => onSuggest(s)}>{s}</button>)}</div>
        </div>
      )}
      {state.turns.map((t, i) => (
        <TurnView key={t.id} turn={t} isLast={i === state.turns.length - 1} state={state} accounts={accounts} selected={t.id === selected}
          onSelect={() => onSelect(t.id)} onGrounding={() => onGrounding(t.id)} onConfirm={onConfirm} onVerify={onVerify} onSendCode={onSendCode} />
      ))}
      <div ref={end} />
    </section>
  );
}
