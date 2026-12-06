"use client";

import { useEffect, useState } from "react";
import { forgetSession, getEvals, getState, resetDemo, setChaos } from "@/lib/api";
import type { Span, State, Turn } from "@/lib/protocol";

const TABS = ["Timeline", "Grounding", "Prompt", "Cost", "Security", "State", "Chaos"] as const;
const TOOLS = ["search_policy_docs", "get_subscription", "get_contract_status", "execute_action"];
const usd = (n: number) => `$${n.toFixed(4)}`;

/** What a row of the timeline is, in words: the role of a model call, or the kind of step. */
const rowLabel = (s: Span) => (s.kind === "llm" ? s.role ?? "model" : s.kind === "tool" ? "tool" : s.kind === "verify" ? "output checks" : s.kind);

function Timeline({ turn }: { turn: Turn }) {
  const rows: Span[] = turn.spans.filter((s) => s.kind !== "retrieval");      // a search is already shown as its tool call
  const wait = turn.wait;
  if (wait) rows.push({ kind: "tool", role: "voice", name: `speech synthesis (${wait.tts}) to first audio`, ok: true, at: wait.heard_to_text_ms, ms: Math.max(0, wait.heard_to_audio_ms - wait.heard_to_text_ms) });
  const end = Math.max(1, turn.ms ?? 0, ...rows.map((s) => (s.at ?? 0) + s.ms));
  const llm = turn.spans.filter((s) => s.kind === "llm");
  const failed = llm.filter((s) => !s.ok).length;
  const pct = (ms: number) => `${Math.min(100, (ms / end) * 100)}%`;
  return (
    <>
      <div className="stats">
        {wait
          ? <><div><b>{wait.heard_to_text_ms}</b><span>ms from end of speech to reply text</span></div><div><b>{wait.heard_to_audio_ms}</b><span>ms to first audio</span></div></>
          : <div><b>{turn.firstTextMs ?? "–"}</b><span>ms to first text</span></div>}
        <div><b>{turn.ms ?? "…"}</b><span>ms total</span></div>
        <div><b>{llm.length}</b><span>model call{llm.length === 1 ? "" : "s"}{failed ? ` (${failed} failed)` : ""}</span></div>
        <div><b>{turn.tools.length}</b><span>tool call{turn.tools.length === 1 ? "" : "s"}</span></div>
        <div><b>{turn.status ?? "running"}</b><span>status</span></div>
      </div>
      {rows.length === 0 && <p className="muted">No spans for this turn.</p>}
      {rows.length > 0 && (
        <div className="span wf axis"><span /><span /><span className="span-axis"><em>0</em><em>{Math.round(end)} ms</em></span><span /></div>
      )}
      {rows.map((s, i) => (
        <div key={i} className={`span wf ${s.kind} ${s.ok ? "" : "bad"}`} title={`starts at ${s.at ?? 0} ms, takes ${s.ms} ms`}>
          <span className="span-kind">{s.role === "voice" ? "voice" : rowLabel(s)}</span>
          <span className="span-name">{s.name}</span>
          <span className="span-bar">
            <i style={{ left: pct(s.at ?? 0), width: `max(3px, ${pct(s.ms)})` }} />
            {turn.firstTextMs !== undefined && <u style={{ left: pct(turn.firstTextMs) }} />}
          </span>
          <span className="span-ms">{s.ms} ms</span>
        </div>
      ))}
      {rows.length > 0 && (
        <p className="muted small">
          Each bar starts where the step started. {turn.firstTextMs !== undefined && <>The thin line is when the first text was released ({turn.firstTextMs} ms): nothing is shown until the output checks have passed. </>}
          Model rows say what the call was for; the model name is beside it.
        </p>
      )}
    </>
  );
}

/** How an answer was grounded: what was searched, what cleared the threshold, and what the output checks decided. */
function Grounding({ turn }: { turn: Turn }) {
  const searches = turn.spans.filter((s) => s.kind === "retrieval");
  const checks = turn.spans.filter((s) => s.kind === "verify");
  if (!searches.length && !checks.length) {
    return <p className="muted">Nothing was looked up or checked in this turn: a greeting, a question back to the customer, a confirmation card, or a turn that ended before an answer.</p>;
  }
  const last = checks[checks.length - 1];
  return (
    <>
      <div className="stats">
        <div><b>{turn.verdict ?? last?.verdict ?? "n/a"}</b><span>verdict</span></div>
        <div><b>{turn.confidence !== null ? `${Math.round(turn.confidence * 100)}%` : "–"}</b><span>confidence{last?.threshold !== undefined ? ` (needs ${Math.round(last.threshold * 100)}%)` : ""}</span></div>
        <div><b>{turn.citations.length}</b><span>source{turn.citations.length === 1 ? "" : "s"} cited</span></div>
        <div><b>{turn.escalation ? "handed over" : last?.ok ? "released" : last ? "withheld" : "–"}</b><span>outcome</span></div>
      </div>

      <h4>Policy searches</h4>
      {searches.length === 0 && <p className="muted small">No policy search in this turn. The answer was checked against account records and earlier results.</p>}
      {searches.map((s, i) => (
        <div key={i} className="ground">
          <div className="ground-head">“{s.query}”</div>
          <div className="muted small">Plan filter: {s.plan} · threshold {s.threshold} · {s.embedder}</div>
          {(s.candidates ?? []).map((c, k) => (
            <div key={k} className={`cand ${c.kept ? "kept" : ""}`}>
              <span className="cand-name" title={c.heading || c.title}>{c.title}{c.heading ? ` · ${c.heading}` : ""}</span>
              <span className="cand-bar"><i style={{ width: `${Math.max(0, Math.min(1, c.score)) * 100}%` }} /><u style={{ left: `${Math.max(0, Math.min(1, s.threshold ?? 0)) * 100}%` }} /></span>
              <span className="cand-score">{c.score.toFixed(2)}</span>
              <span className="cand-kept">{c.kept ? "used" : "rejected"}</span>
            </div>
          ))}
          {s.status !== "ok" && <p className="notice">Nothing cleared the threshold. The agent is told that no policy covers this, and hands over instead of guessing.</p>}
          {s.embedder?.startsWith("hash") && <p className="muted small">The stand-in embedder matches words, not meaning: a passage must also share words with the question, and once the best one clears the threshold, others are kept down to 60% of it.</p>}
        </div>
      ))}

      <h4>Output checks</h4>
      {checks.length === 0 && <p className="muted small">No answer reached the output checks in this turn.</p>}
      {checks.map((c, i) => (
        <div key={i} className={`ground ${c.ok ? "" : "bad"}`}>
          <div className="ground-head">Attempt {c.attempt ?? i + 1}: {c.decision ?? (c.ok ? "released" : "withheld")}</div>
          {c.verdict && (
            <div className="muted small">
              {c.verdict.replace("_", " ")}{c.verdict !== "no_claims" && c.score !== undefined ? ` · confidence ${c.score.toFixed(2)} (needs ${c.threshold})` : ""} · checked by {c.checker ?? "rules"} · against {c.evidence ?? 0} tool result{c.evidence === 1 ? "" : "s"}
            </div>
          )}
          {(c.unsupported ?? []).length > 0 && <ul className="unsupported">{c.unsupported!.map((u, k) => <li key={k}>{u}</li>)}</ul>}
        </div>
      ))}
      <p className="muted small">
        Rules first: every number and cited source in the draft must appear in the evidence. Then a second model judges each factual claim.
        A draft that fails is withheld and answered again from the evidence once; a second failure goes to a person.
      </p>
    </>
  );
}

export function Prompt({ spans }: { spans: Span[] }) {
  const llm = spans.filter((s) => s.kind === "llm");
  if (!llm.length) return <p className="muted">No model calls in this turn.</p>;
  return (
    <>
      {llm.map((s, i) => (
        <details key={i} className="trace" open={i === llm.length - 1}>
          <summary>Call {i + 1} · {s.ok ? `${s.name} · ${s.usage?.input_tokens ?? 0} in / ${s.usage?.output_tokens ?? 0} out` : "failed"}</summary>
          {(s.prompt ?? []).map((m, k) => (
            <details key={k} className="msg" open={m.role !== "system" && k >= (s.prompt?.length ?? 0) - 2}>
              <summary><span className={`role ${m.role}`}>{m.role}</span>{m.tool_calls ? ` → ${m.tool_calls.join(", ")}` : ""}</summary>
              <pre>{m.content || "(no text)"}</pre>
            </details>
          ))}
          <div className="msg-out"><span className="role ai">response</span>
            <pre>{s.output || "(no text)"}{s.tool_calls?.length ? `\n→ ${s.tool_calls.map((t) => `${t.name}(${JSON.stringify(t.args)})`).join("\n→ ")}` : ""}</pre>
          </div>
        </details>
      ))}
      <p className="muted small">Emails, codes and keys are masked before traces are stored.</p>
    </>
  );
}

function Cost({ state, turn }: { state: State; turn: Turn }) {
  const total = state.turns.reduce((a, t) => ({ i: a.i + (t.usage?.input_tokens ?? 0), o: a.o + (t.usage?.output_tokens ?? 0), c: a.c + (t.usage?.cached_tokens ?? 0), d: a.d + (t.usage?.cost_usd ?? 0) }), { i: 0, o: 0, c: 0, d: 0 });
  const u = turn.usage;
  const x = state.extras;
  const clock = (sec: number) => `${Math.floor(sec / 60)}:${String(Math.round(sec % 60)).padStart(2, "0")} min`;
  return (
    <>
      <table className="grid">
        <thead><tr><th /><th>Input</th><th>Cached</th><th>Output</th><th>Est. cost</th></tr></thead>
        <tbody>
          <tr><td>This turn</td><td>{u?.input_tokens ?? 0}</td><td>{u?.cached_tokens ?? 0}</td><td>{u?.output_tokens ?? 0}</td><td>{usd(u?.cost_usd ?? 0)}</td></tr>
          <tr><td>Conversation</td><td>{total.i}</td><td>{total.c}</td><td>{total.o}</td><td>{usd(total.d)}</td></tr>
        </tbody>
      </table>
      {x && x.total_usd > 0 && (
        <>
          <h4>Outside turns</h4>
          <table className="grid">
            <tbody>
              <tr><td>Speech recognition</td><td>{clock(x.stt_seconds)}</td><td>{usd(x.stt_usd)}</td></tr>
              <tr><td>Speech synthesis</td><td>{clock(x.tts_seconds)}</td><td>{usd(x.tts_usd)}</td></tr>
              <tr><td>Helper model calls</td><td /><td>{usd(x.helper_usd)}</td></tr>
              <tr><td><b>Conversation, everything</b></td><td /><td><b>{usd(total.d + x.total_usd)}</b></td></tr>
            </tbody>
          </table>
          <p className="muted small">Speech is priced per minute of audio; recognition is charged for as long as the call is open. Helper calls are the ones made between turns: reading a spoken email address, writing the handoff note.</p>
        </>
      )}
      <p className="muted small">
        A turn’s cost covers every model call in it: the input screen, the agent, the backup model and the grounding check.
        Token counts come from the model provider’s usage data. Cost is an estimate
        {state.features?.pricing.verified ? ` using prices as of ${state.features.pricing.as_of}.` : " using placeholder prices that have not been verified."}
        {state.features?.mode === "scripted" && " The scripted model is free; its token counts are approximations."}
      </p>
    </>
  );
}

function Security({ state, turn }: { state: State; turn: Turn }) {
  const denied = turn.tools.filter((t) => t.status === "failed" && t.result?.includes("PRECONDITION_FAILED"));
  return (
    <>
      <div className="stats">
        <div><b>{state.identity}</b><span>identity</span></div>
        <div><b>{turn.flags.length}</b><span>flags this turn</span></div>
        <div><b>{denied.length}</b><span>denied tool calls</span></div>
        <div><b>{turn.verdict ?? "n/a"}</b><span>grounding</span></div>
      </div>
      {turn.flags.length === 0 && <p className="muted">No security flags on this turn.</p>}
      {turn.flags.map((f, i) => (
        <div key={i} className="span bad"><span className="span-kind">{f.source.replace(/_/g, " ")}</span><span className="span-name">{f.category.replace(/_/g, " ")}{f.tool ? ` · ${f.tool}` : ""}{f.verdict ? ` · ${f.verdict}` : ""}</span></div>
      ))}
      <p className="muted small">Identity, account access and actions are enforced in code. A flagged turn is read-only; repeated attacks lock the conversation.</p>
    </>
  );
}

function SessionState({ sessionId, stamp }: { sessionId: string | null; stamp: string }) {
  const [data, setData] = useState<unknown>(null);
  const [evals, setEvals] = useState<any>(null);
  useEffect(() => { if (sessionId) void getState(sessionId).then(setData); void getEvals().then(setEvals); }, [sessionId, stamp]);
  return (
    <>
      <p className="muted small">Server-side session state. Tools and guards read this; the model cannot write to it.</p>
      <pre>{data ? JSON.stringify(data, null, 2) : "Loading…"}</pre>
      {evals && (
        <>
          <h4>Limits and thresholds</h4>
          <table className="kv"><tbody>
            {Object.entries(evals.thresholds).map(([k, v]) => <tr key={k}><td>{k.replace(/_/g, " ")}</td><td>{v === null ? "off" : String(v)}</td></tr>)}
            {evals.retrieval && <tr><td>policy index</td><td>{evals.retrieval.backend}{evals.retrieval.pgvector ? ` ${evals.retrieval.pgvector}` : ""} · {evals.retrieval.chunks} passages · {evals.retrieval.embedder}</td></tr>}
            <tr><td>primary model breaker</td><td>{evals.primary_model_breaker ?? "n/a"}</td></tr>
            <tr><td>estimated spend today</td><td>${evals.spend_today_usd.toFixed(4)}</td></tr>
            <tr><td>quarantined policy passages</td><td>{evals.quarantined_passages.length}</td></tr>
          </tbody></table>
          <h4>Last evaluation runs</h4>
          {evals.last_runs.length === 0 && <p className="muted small">None yet. Run <code>make eval</code> and <code>make redteam</code>.</p>}
          {evals.last_runs.map((r: any) => (
            <p key={r.name} className="small">{r.name}: {r.passed} of {r.total} passed · {r.mode} model · {new Date(r.ran_at).toLocaleString()}</p>
          ))}
        </>
      )}
    </>
  );
}

function Chaos({ sessionId }: { sessionId: string | null }) {
  const [tool, setTool] = useState(TOOLS[0]);
  const [note, setNote] = useState("");
  const apply = async (body: object, label: string) => {
    if (!sessionId) return;
    const r = await setChaos(sessionId, body);
    setNote(r.ok ? `${label} Send a message to see it.` : "Chaos controls are disabled.");
  };
  return (
    <>
      <p className="muted small">Inject failures into the next turn to see how the agent recovers.</p>
      <div className="chaos-row">
        <select value={tool} onChange={(e) => setTool(e.target.value)}>{TOOLS.map((t) => <option key={t}>{t}</option>)}</select>
        <button className="ghost" onClick={() => apply({ tools: { [tool]: { fail_next: 2 } } }, "Next 2 calls will fail, then succeed.")}>Fail twice, then recover</button>
        <button className="ghost" onClick={() => apply({ tools: { [tool]: { fail_next: 9 } } }, "This tool is now down.")}>Keep failing</button>
        <button className="ghost" onClick={() => apply({ tools: { [tool]: { latency_ms: 2500 } } }, "2.5 s latency added.")}>Slow down</button>
      </div>
      <div className="chaos-row">
        <button className="ghost" onClick={() => apply({ llm_fail_next: 2 }, "The primary model will fail; the backup takes over.")}>Fail the primary model</button>
        <button className="ghost" onClick={() => apply({}, "All failure injection cleared.")}>Clear</button>
      </div>
      {note && <p className="notice">{note}</p>}
      <h4>Demo data</h4>
      <p className="muted small">After a refund or a pause, the same scenario cannot be shown again. This puts every account back to its starting point.</p>
      <div className="chaos-row">
        <button className="ghost" onClick={async () => {
          if (!window.confirm("Remove every conversation, note, ticket and action, and load the demo customers again? This cannot be undone.")) return;
          if (await resetDemo()) { forgetSession(); window.location.reload(); } else setNote("Demo reset is disabled.");
        }}>Reset demo data</button>
      </div>
    </>
  );
}

export function Drawer({ state, turn, sessionId, focus }: { state: State; turn?: Turn; sessionId: string | null; focus?: { tab: string; n: number } }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Timeline");
  // Something in the chat asked for a particular tab (the "Checked against records" chip opens Grounding).
  useEffect(() => { if (focus?.n && (TABS as readonly string[]).includes(focus.tab)) setTab(focus.tab as (typeof TABS)[number]); }, [focus?.n, focus?.tab]);
  const tabs = TABS.filter((t) => t !== "Chaos" || state.features?.chaos);
  return (
    <aside className="drawer">
      <nav className="tabs">{tabs.map((t) => <button key={t} className={t === tab ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}</nav>
      <div className="drawer-body">
        {tab === "Chaos" ? <Chaos sessionId={sessionId} /> : tab === "State" ? <SessionState sessionId={sessionId} stamp={`${turn?.id}:${turn?.status}`} /> : !turn ? <p className="muted">Send a message to see what happens behind it. Click any turn to inspect it.</p>
          : tab === "Timeline" ? <Timeline turn={turn} /> : tab === "Grounding" ? <Grounding turn={turn} /> : tab === "Prompt" ? <Prompt spans={turn.spans} />
          : tab === "Cost" ? <Cost state={state} turn={turn} /> : <Security state={state} turn={turn} />}
      </div>
    </aside>
  );
}
