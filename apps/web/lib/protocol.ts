// Event protocol shared with the API (apps/api emits these; see run_turn).
export type Ev = { seq: number; session_id: string; turn_id: string; ts: string; type: string; data: any };

export type Candidate = { title: string; heading?: string; score: number; kept: boolean };
export type Span = {
  kind: "llm" | "tool" | "verify" | "retrieval"; name: string; ms: number; ok: boolean;
  at?: number;      // ms from the start of the turn to the start of this span
  role?: string;    // what a model call was for: agent, backup model, input screen, grounding check
  // a policy search
  query?: string; plan?: string; threshold?: number; embedder?: string; status?: string; candidates?: Candidate[];
  // an output check
  attempt?: number; verdict?: string; score?: number; checker?: string; unsupported?: string[]; evidence?: number; decision?: string;
  prompt?: { role: string; content: string; tool_calls?: string[] }[]; output?: string; input?: string;
  tool_calls?: { name: string; args: unknown }[]; usage?: Usage; cost_usd?: number;
};
export type Usage = { input_tokens: number; output_tokens: number; cached_tokens: number; cost_usd?: number; model_calls?: number; model?: string };
export type Tool = { id: string; name: string; status: "running" | "retrying" | "waiting" | "done" | "failed"; ms?: number; args?: unknown; result?: string; retries: number };
export type Proposal = { id: string; action: string; params: Record<string, unknown>; summary: string; policy: string };
export type Flag = { source: string; category: string; verdict?: string; detail?: string; tool?: string };

export type Turn = {
  id: string; user?: string; voice?: boolean; steps: { step: string; label?: string; done: boolean }[]; tools: Tool[];
  text: string; done: boolean; citations: { doc_id: string; title: string }[]; confidence: number | null; verdict?: string;
  notices: string[]; error?: { code: string; message: string; retryable: boolean }; flags: Flag[]; spans: Span[];
  usage?: Usage; status?: string; ms?: number; t0?: number; firstTextMs?: number; escalation?: { ticket_id: string; reason: string };
  executed?: Record<string, unknown>; rejected?: boolean;
  wait?: { heard_to_text_ms: number; heard_to_audio_ms: number; tts: string };   // voice: from the end of speech
};
/** Costs outside turns: speech in a call, and small model calls made between turns. */
export type Extras = { stt_seconds: number; tts_seconds: number; stt_usd: number; tts_usd: number; helper_usd: number; total_usd: number };

export type CodeNotice = { to: string; code: string } | null;
export type VoiceState = { active: boolean; state: string; partial: string; stt: string | null; tts: string | null; notice: string | null };
export type Features = { mode: string; debug_drawer: boolean; chaos: boolean; console?: boolean; voice: { available: boolean; stt: string[]; tts: string[] }; pricing: { as_of?: string; verified: boolean } };
export type Pending = ({ kind: "action" } & Proposal) | { kind: "verification"; id: string; attempts_left?: number } | null;

export type State = {
  sessionId: string | null; features: Features | null; identity: string; plan: string | null; locked: boolean;
  turns: Turn[]; pending: Pending; busy: boolean; offline: boolean; voice: VoiceState; codeNotice: CodeNotice; extras: Extras | null;
};
