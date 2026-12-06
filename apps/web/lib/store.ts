import type { Ev, Pending, State, Turn } from "./protocol";

export const initial: State = { sessionId: null, features: null, identity: "unverified", plan: null, locked: false, turns: [], pending: null, busy: false, offline: false, codeNotice: null, extras: null,
  voice: { active: false, state: "idle", partial: "", stt: null, tts: null, notice: null } };

const blank = (id: string, user?: string): Turn => ({ id, user, steps: [], tools: [], text: "", done: false, citations: [], confidence: null, notices: [], flags: [], spans: [] });

export type Action =
  | { type: "snapshot"; snap: any }
  | { type: "local.send"; text?: string }
  | { type: "local.fail" }
  | { type: "local.settle" }
  | { type: "sync"; snap: any }
  | { type: "hydrate"; events: Ev[] }
  | { type: "voice.active"; on: boolean }
  | { type: "code.dismiss" }
  | { type: "event"; ev: Ev };

/** A turn that was cut short: nothing in it is still running. */
const halt = (x: Turn): Turn => ({ ...x, done: true, status: x.status ?? "interrupted", steps: x.steps.map((s) => ({ ...s, done: true })),
  tools: x.tools.filter((y) => y.status !== "running" && y.status !== "retrying") });

/** The only write path for server state: every protocol event goes through here. */
export function reduce(state: State, action: Action): State {
  if (action.type === "snapshot") {
    const s = action.snap;
    const turns: Turn[] = [];
    for (const m of s.messages as { role: string; text: string }[]) {
      if (m.role === "user") turns.push({ ...blank(`h${turns.length}`, m.text), done: true });
      else {
        const last = turns[turns.length - 1];
        if (last && !last.text) last.text = m.text;
        else turns.push({ ...blank(`h${turns.length}`), text: m.text, done: true });
      }
    }
    return { ...state, sessionId: s.session_id, features: s.features, identity: s.identity, plan: s.plan, locked: s.locked, turns, pending: s.pending as Pending, offline: false, extras: s.extras ?? null };
  }
  if (action.type === "hydrate") {
    // After a reload: replay the stored events through this same reducer, so earlier turns come back with their steps,
    // spans and costs. What is pending and who is verified still comes from the snapshot, which is current.
    let s: State = { ...state, turns: [], busy: false };
    for (const ev of action.events) s = reduce(s, { type: "event", ev });
    return { ...state, turns: s.turns.map((x) => (x.done ? x : halt(x))), busy: false };
  }
  if (action.type === "local.send") return { ...state, busy: true, offline: false, turns: [...state.turns, blank("pending", action.text)] };
  // Nothing is running any more, whatever the screen showed: every unfinished turn is closed.
  const settled = () => state.turns.map((x) => (x.done ? x : halt(x)));
  if (action.type === "local.fail") return { ...state, busy: false, offline: true, turns: settled().filter((t) => t.id !== "pending" || t.user) };
  if (action.type === "local.settle") return { ...state, busy: false, turns: settled() };
  // Lasting state from the server, without touching the turns on screen.
  if (action.type === "sync") { const s = action.snap; return { ...state, identity: s.identity, plan: s.plan, locked: s.locked, pending: s.pending as Pending }; }

  if (action.type === "code.dismiss") return { ...state, codeNotice: null };
  if (action.type === "voice.active") return { ...state, busy: action.on ? state.busy : false, turns: action.on ? state.turns : settled(),
    voice: action.on ? { ...state.voice, active: true } : initial.voice };   // keep what the server already reported while the call was being set up

  const { type, data, turn_id } = action.ev;
  if (!turn_id) {
    // Events from the voice gateway that do not belong to a turn.
    const v = state.voice;
    switch (type) {
      case "voice.state": return { ...state, voice: { ...v, state: data.state, partial: data.state === "listening" ? "" : v.partial } };
      case "voice.engine": return { ...state, voice: { ...v, stt: data.stt, tts: data.tts } };
      case "voice.interrupt": return { ...state, busy: false, turns: state.turns.map((x) => (x.done ? x : halt(x))) };
      case "transcript.partial": return { ...state, voice: { ...v, partial: data.text } };
      case "transcript.final": return { ...state, voice: { ...v, partial: data.text } };
      case "notice": return { ...state, voice: { ...v, notice: data.message } };
      case "verification.result": return { ...state, identity: data.status };
      case "verification.code_sent": return { ...state, codeNotice: { to: data.to, code: data.code } };   // simulated inbox
      case "voice.cost": return { ...state, extras: data };
      default: return state;
    }
  }
  let turns = state.turns;
  let i = turns.findIndex((t) => t.id === turn_id);
  if (i < 0) {
    const p = turns.findIndex((t) => t.id === "pending");
    turns = p >= 0 ? turns.map((t, k) => (k === p ? { ...t, id: turn_id } : t)) : [...turns, blank(turn_id)];
    i = p >= 0 ? p : turns.length - 1;
  }
  const t: Turn = { ...turns[i] };
  let next: State = state;
  const tool = (id: string, patch: object) => (t.tools = t.tools.map((x) => (x.id === id ? { ...x, ...patch } : x)));
  // A call that paused in an earlier turn for the customer finishes in a later one: settle the earlier card too.
  const settle = (id: string, status: "done" | "failed") => {
    turns = turns.map((x) => (x.tools.some((y) => y.id === id && y.status === "waiting")
      ? { ...x, tools: x.tools.map((y) => (y.id === id ? { ...y, status } : y)) } : x));
  };

  switch (type) {
    case "turn.started": next = { ...next, busy: true };
      // A turn that never finished (the customer spoke over it) is over once the next one starts.
      turns = turns.map((x) => (x.id !== t.id && !x.done ? halt(x) : x));
      t.t0 = Date.parse(action.ev.ts);
      if (data.text && !t.user) { t.user = data.text; t.voice = data.modality === "voice"; }
      break;
    case "step.started": t.steps = [...t.steps.filter((s) => s.step !== data.step), { step: data.step, label: data.label, done: false }]; break;
    case "step.completed": t.steps = t.steps.map((s) => (s.step === data.step ? { ...s, done: true } : s)); break;
    case "tool.started":
      // A step that paused for the customer in an earlier turn resumes here: show it once, where it finishes.
      turns = turns.map((x) => (x.id !== t.id && x.tools.some((y) => y.id === data.id) ? { ...x, tools: x.tools.filter((y) => y.id !== data.id) } : x));
      t.tools = [...t.tools.filter((y) => y.id !== data.id), { id: data.id, name: data.name, args: data.args, status: "running", retries: 0 }]; break;
    case "tool.retrying": tool(data.id, { status: "retrying", retries: (t.tools.find((x) => x.id === data.id)?.retries ?? 0) + 1 }); break;
    case "tool.completed": tool(data.id, { status: "done", ms: data.ms, result: data.result }); settle(data.id, "done"); break;
    case "tool.failed": tool(data.id, { status: "failed", ms: data.ms, result: data.result }); settle(data.id, "failed"); break;
    case "message.delta":
      if (t.firstTextMs === undefined && t.t0) t.firstTextMs = Math.max(0, Date.parse(action.ev.ts) - t.t0);   // server clock on both ends
      t.text += data.text; break;
    case "message.completed": t.text = data.text; t.citations = data.citations ?? []; t.confidence = data.confidence ?? null; t.verdict = data.verdict; break;
    case "action.proposed": next = { ...next, pending: { kind: "action", ...data } }; break;
    case "action.executed": t.executed = data.result; next = { ...next, pending: null }; break;
    case "action.rejected": t.rejected = true; next = { ...next, pending: null }; break;
    case "verification.requested": next = { ...next, pending: { kind: "verification", id: data.id, attempts_left: data.attempts_left } }; break;
    case "verification.result": next = { ...next, identity: data.status, pending: data.status === "unverified" ? next.pending : null,
      codeNotice: data.status === "verified" ? null : next.codeNotice }; break;
    case "escalation.created": t.escalation = data; break;
    case "security.flag": t.flags = [...t.flags, data]; break;
    case "security.lock": next = { ...next, locked: true }; break;
    // The customer verified in another conversation: this one is signed out and has nothing left to confirm.
    case "session.superseded": next = { ...next, identity: "unverified", plan: null, pending: null, codeNotice: null };
      turns = turns.map((x) => ({ ...x, tools: x.tools.filter((y) => y.status !== "waiting") }));   // no step is waiting for an answer any more
      break;
    case "notice": t.notices = [...t.notices, data.message]; break;
    case "error": t.error = data; break;
    case "trace.span": t.spans = [...t.spans, data]; break;
    case "usage": t.usage = data; break;
    case "voice.latency": t.wait = data; break;
    case "turn.completed": t.done = true; t.status = data.status; t.ms = data.ms; next = { ...next, busy: false };
      if (data.status === "interrupted") Object.assign(t, halt(t));          // cut short: nothing in it is still running
      t.tools = t.tools.map((x) => (x.status === "running" || x.status === "retrying" ? { ...x, status: "waiting" } : x));
      if (data.status === "completed" || data.status === "failed") next = { ...next, pending: null };
      break;
  }
  return { ...next, turns: turns.map((x, k) => (k === i ? t : x)) };
}
