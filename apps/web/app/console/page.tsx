"use client";

import { useEffect, useState } from "react";
import { Prompt } from "@/components/Drawer";
import type { Span } from "@/lib/protocol";

type Ticket = { id: string; reason: string; summary: string; customer: string; created_at: string; session: string };
type Sess = { session: string; started: string; turns: number; identity: string; customer: string | null; modality?: string; voice_check: { at: string; outcome: string }[] };
type TraceTurn = { turn_id: string; at: string; status: string; ms: number; usage?: { input_tokens: number; output_tokens: number; cost_usd: number; model_calls: number }; spans: Span[] };
type Note = { customer: string; summary: string; open_items: string[]; updated_at: string; session: string };

/** The human side of a handoff: what a support agent would pick up. Demo view, not access-controlled. */
export default function Console() {
  const [tickets, setTickets] = useState<Ticket[] | null>(null);
  const [notes, setNotes] = useState<Note[]>([]);
  const [sessions, setSessions] = useState<Sess[]>([]);
  const [open, setOpen] = useState<string | null>(null);
  const [trace, setTrace] = useState<TraceTurn[]>([]);
  const show = (id: string) => {
    setOpen(open === id ? null : id);
    setTrace([]);
    if (open !== id) void fetch(`/api/console/sessions/${id}/traces`).then((r) => (r.ok ? r.json() : { turns: [] })).then((d) => setTrace(d.turns));
  };
  useEffect(() => {
    const load = () => fetch("/api/console/tickets").then((r) => (r.ok ? r.json() : { tickets: [] })).then((d) => setTickets(d.tickets)).catch(() => setTickets([]));
    const loadNotes = () => fetch("/api/console/notes").then((r) => (r.ok ? r.json() : { notes: [] })).then((d) => setNotes(d.notes)).catch(() => undefined);
    const loadSessions = () => fetch("/api/console/sessions").then((r) => (r.ok ? r.json() : { sessions: [] })).then((d) => setSessions(d.sessions)).catch(() => undefined);
    void load();
    void loadNotes();
    void loadSessions();
    const timer = setInterval(() => { void load(); void loadNotes(); void loadSessions(); }, 5000);
    return () => clearInterval(timer);
  }, []);
  return (
    <main className="console">
      <h1>Support console</h1>
      <p className="muted">Conversations the assistant handed to a person, newest first. Synthetic data.</p>
      {tickets === null && <p className="muted">Loading…</p>}
      {tickets?.length === 0 && <p className="muted">No handoffs yet.</p>}
      {tickets?.map((t) => (
        <div key={t.id} className="ticket">
          <div className="ticket-head"><span>{t.id} · {t.reason.replace(/_/g, " ")}</span><span className="muted">{new Date(t.created_at).toLocaleString()}</span></div>
          <p>{t.summary}</p>
          <p className="muted small">Customer: {t.customer} · conversation {t.session}</p>
        </div>
      ))}
      <h1 style={{ marginTop: 36 }}>Customer notes</h1>
      <p className="muted">A brief handoff note per conversation, kept on the customer’s account (the last five). The assistant can read a customer’s own notes once they have verified.</p>
      {notes.length === 0 && <p className="muted">No notes yet. One is written when a verified customer ends a conversation or a call.</p>}
      {notes.map((n) => (
        <div key={n.session} className="ticket">
          <div className="ticket-head"><span>{n.customer}</span><span className="muted">{new Date(n.updated_at).toLocaleString()}</span></div>
          <p>{n.summary}</p>
          {n.open_items.length > 0 && <p className="muted small">Open: {n.open_items.join("; ")}</p>}
          <p className="muted small">conversation {n.session}</p>
        </div>
      ))}
      <h1 style={{ marginTop: 36 }}>Conversations</h1>
      <p className="muted">Recent conversations with their stored traces: every model call with its prompt (emails and codes masked), tool calls and timings. Select one to open it.</p>
      {sessions.length === 0 && <p className="muted">No conversations yet.</p>}
      {sessions.map((s) => (
        <div key={s.session} className="ticket">
          <button className="link ticket-head" style={{ width: "100%" }} onClick={() => show(s.session)}>
            <span>{s.session} · {s.customer ?? "not verified"} · {s.turns} turn{s.turns === 1 ? "" : "s"}{s.modality === "voice" ? " · voice" : ""}</span>
            <span className="muted">{new Date(s.started).toLocaleString()}</span>
          </button>
          {s.voice_check.length > 0 && <p className="muted small">Spoken check: {s.voice_check.map((v) => v.outcome.replace(/_/g, " ")).join(" → ")}</p>}
          {open === s.session && trace.map((t, i) => (
            <details key={t.turn_id} className="trace">
              <summary>Turn {i + 1} · {t.status} · {t.ms} ms · {t.usage?.model_calls ?? 0} model call{t.usage?.model_calls === 1 ? "" : "s"} · ${(t.usage?.cost_usd ?? 0).toFixed(4)}</summary>
              <p className="muted small">{t.spans.map((sp) => `${sp.kind} ${sp.name} ${sp.ms} ms${sp.ok ? "" : " (failed)"}`).join(" · ")}</p>
              <Prompt spans={t.spans} />
            </details>
          ))}
        </div>
      ))}
    </main>
  );
}
