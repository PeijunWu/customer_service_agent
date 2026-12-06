import type { Ev } from "./protocol";

/** One voice call: microphone up, speech down, same protocol events as chat. */
export class VoiceCall {
  private ws!: WebSocket;
  private ctx!: AudioContext;
  private playback!: AudioWorkletNode;
  private mic?: MediaStream;
  private utterance: string | null = null;
  private utteranceDone = false;
  private rate = 24000;
  micLevel?: AnalyserNode;
  outLevel?: AnalyserNode;
  micError: string | null = null;

  private stopped = false;
  private retries = 0;

  constructor(private sessionId: string, private onEvent: (e: Ev) => void, private onClose: () => void) {}

  private url() {
    const env = process.env.NEXT_PUBLIC_API_WS;
    const host = env || window.location.host; // same origin: the proxy (or Next's rewrite) forwards /ws to the API
    return `${window.location.protocol === "https:" ? "wss" : "ws"}://${host}/ws/sessions/${this.sessionId}/voice`;
  }

  async start(useMic: boolean) {
    this.ctx = new AudioContext();
    await this.ctx.audioWorklet.addModule("/worklets/playback.js");
    this.playback = new AudioWorkletNode(this.ctx, "playback");
    this.outLevel = this.ctx.createAnalyser();
    this.outLevel.fftSize = 1024;
    this.playback.connect(this.outLevel).connect(this.ctx.destination);
    this.playback.port.onmessage = (e) => {
      if (!this.utterance) return;
      const done = this.utteranceDone && e.data.idle;
      this.send({ type: "playback", utterance: this.utterance, played_ms: e.data.playedMs, done });
      if (done) this.utterance = null;
    };

    await this.connect();

    if (useMic) {
      try {
        this.mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
        await this.ctx.audioWorklet.addModule("/worklets/capture.js");
        const source = this.ctx.createMediaStreamSource(this.mic);
        const capture = new AudioWorkletNode(this.ctx, "capture");
        this.micLevel = this.ctx.createAnalyser();
        this.micLevel.fftSize = 1024;
        source.connect(this.micLevel);
        source.connect(capture);
        capture.port.onmessage = (e) => { if (this.ws.readyState === WebSocket.OPEN) this.ws.send(e.data); };
      } catch {
        this.micError = "Microphone access was not granted.";
      }
    }
  }

  /** Opens the socket. If it later drops mid-call, tries again a few times; the conversation itself lives on the server. */
  private async connect() {
    const ws = new WebSocket(this.url());
    ws.binaryType = "arraybuffer";
    ws.onmessage = (m) => (typeof m.data === "string" ? this.onJson(JSON.parse(m.data)) : this.onAudio(m.data));
    await new Promise<void>((ok, fail) => { ws.onopen = () => ok(); ws.onerror = () => fail(new Error("voice connection failed")); });
    this.ws = ws;
    this.retries = 0;
    ws.onerror = null;
    ws.onclose = () => { if (this.ws === ws) void this.reconnect(); };
  }

  private async reconnect() {
    this.playback?.port.postMessage({ type: "flush" });
    this.utterance = null;
    while (!this.stopped && this.retries < 3) {
      this.retries += 1;
      this.local("notice", { code: "VOICE_RECONNECTING", message: "Voice connection lost. Reconnecting…" });
      await new Promise((r) => setTimeout(r, 400 * 2 ** this.retries));
      if (this.stopped) return;
      try { await this.connect(); return; } catch { /* try again */ }
    }
    if (!this.stopped) this.onClose();
  }

  private local(type: string, data: Record<string, unknown>) {
    this.onEvent({ seq: 0, session_id: this.sessionId, turn_id: "", ts: new Date().toISOString(), type, data });
  }

  private onJson(ev: Ev) {
    if (ev.type === "audio.meta") {
      if (ev.data.done) this.utteranceDone = true;
      else if (ev.data.utterance !== this.utterance) {
        this.utterance = ev.data.utterance; this.utteranceDone = false; this.rate = ev.data.sample_rate;
        this.playback.port.postMessage({ type: "reset" });
      }
    } else if (ev.type === "voice.interrupt") {
      this.playback.port.postMessage({ type: "flush" });
      this.utterance = null;
    }
    this.onEvent(ev);
  }

  private onAudio(buf: ArrayBuffer) {
    const pcm = new Int16Array(buf);
    const ratio = this.ctx.sampleRate / this.rate;
    const out = new Float32Array(Math.floor(pcm.length * ratio));
    for (let i = 0; i < out.length; i++) {
      const p = i / ratio, k = Math.floor(p);
      const a = pcm[k] / 32768, b = pcm[Math.min(k + 1, pcm.length - 1)] / 32768;
      out[i] = a + (b - a) * (p - k);
    }
    this.playback.port.postMessage({ type: "audio", samples: out }, [out.buffer]);
  }

  private send(msg: object) { if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg)); }
  text(text: string, proposalId?: string) { this.send({ type: "text", text, proposal_id: proposalId }); }
  say(text: string) { this.send({ type: "say", text }); }
  confirm(approved: boolean, proposalId?: string) { this.send({ type: "confirm", approved, proposal_id: proposalId }); }
  verify(email: string, code: string) { this.send({ type: "verify", email, code }); }

  stop() {
    this.stopped = true;
    this.mic?.getTracks().forEach((t) => t.stop());
    try { this.ws?.close(); } catch { /* already closed */ }
    void this.ctx?.close();
  }
}
