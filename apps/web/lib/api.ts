import type { Ev } from "./protocol";

const json = { "content-type": "application/json" };

export async function openSession(): Promise<any> {
  let id: string | null = null;
  try { id = window.localStorage.getItem("loopp.session"); } catch { /* storage unavailable */ }
  if (id) {
    const r = await fetch(`/api/sessions/${id}`);
    if (r.ok) return r.json();
  }
  const r = await fetch("/api/sessions", { method: "POST" });
  if (!r.ok) throw new Error("could not start a session");
  const snap = await r.json();
  try { window.localStorage.setItem("loopp.session", snap.session_id); } catch { /* ignore */ }
  return snap;
}

export function forgetSession() {
  try { window.localStorage.removeItem("loopp.session"); } catch { /* ignore */ }
}

/** POST and read the server-sent event stream that comes back. Returning is not success: the response can end
 *  early (a dropped connection, a proxy giving up). The caller decides by whether the turn's final event arrived. */
export async function stream(path: string, body: unknown, onEvent: (e: Ev) => void): Promise<void> {
  const r = await fetch(path, { method: "POST", headers: json, body: JSON.stringify(body) });
  if (!r.ok || !r.body) throw new Error(`request failed (${r.status})`);
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const line = frame.split("\n").find((l) => l.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

/** One id per request sent, so the server can say what became of it and never runs it twice. */
export function requestId(): string {
  try { return crypto.randomUUID().replace(/-/g, ""); } catch { /* older browser or insecure context */ }
  return Array.from({ length: 4 }, () => Math.random().toString(36).slice(2, 10).padEnd(8, "0")).join("");
}
/** What became of a request whose stream ended without the turn's final event. The server waits for the turn if it
 *  is still running. `known: false` means the request never arrived. */
export const reconcile = (id: string, rid: string): Promise<{ known: boolean; status: string | null; events: Ev[] }> =>
  fetch(`/api/sessions/${id}/requests/${rid}`).then((r) => { if (!r.ok) throw new Error("reconcile failed"); return r.json(); });
/** Server-side state once any turn that is being stopped has unwound (used after a voice call ends). */
export const settledSession = (id: string) => fetch(`/api/sessions/${id}?settled=true`).then((r) => (r.ok ? r.json() : null));
export const getEvals = () => fetch("/api/evals").then((r) => (r.ok ? r.json() : null));
export const getState = (id: string) => fetch(`/api/sessions/${id}/state`).then((r) => (r.ok ? r.json() : null));

export const setChaos = (id: string, body: unknown) => fetch(`/api/sessions/${id}/chaos`, { method: "PUT", headers: json, body: JSON.stringify(body) });
/** Ask for a one-time code. The message is the same for every address; `simulated` stands in for the inbox. */
export const sendCode = (id: string, email: string): Promise<{ message: string; simulated: { to: string; code: string } | null }> =>
  fetch(`/api/sessions/${id}/verification/code`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ email }) })
    .then((r) => { if (!r.ok) throw new Error("send failed"); return r.json(); });
/** The customer is leaving this conversation: have its handoff note written to their account. Best effort. */
export const closeSession = (id: string) =>
  fetch(`/api/sessions/${id}/close`, { method: "POST", keepalive: true }).then(() => undefined).catch(() => undefined);
/** Stored events of recent turns, for rebuilding the page after a reload. `complete` false: show the plain transcript. */
export const history = (id: string): Promise<{ events: Ev[]; complete: boolean } | null> =>
  fetch(`/api/sessions/${id}/history`).then((r) => (r.ok ? r.json() : null));
/** Demo control: remove every conversation, note, ticket and action, and load the demo customers again. */
export const resetDemo = () => fetch("/api/demo/reset", { method: "POST" }).then((r) => r.ok);
export const demoAccounts = () => fetch("/api/demo/accounts").then((r) => (r.ok ? r.json() : { accounts: [] }));
