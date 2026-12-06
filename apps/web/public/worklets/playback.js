// Playback queue. Reports how much has actually been heard, which is what makes interruption honest.
class Playback extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.played = 0;
    this.sinceReport = 0;
    this.port.onmessage = (e) => {
      if (e.data.type === "flush") { this.queue = []; this.offset = 0; this.played = 0; }
      else if (e.data.type === "reset") { this.played = 0; }
      else if (e.data.type === "audio") this.queue.push(e.data.samples);
    };
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const head = this.queue[0];
      const n = Math.min(out.length - i, head.length - this.offset);
      out.set(head.subarray(this.offset, this.offset + n), i);
      i += n; this.offset += n; this.played += n;
      if (this.offset >= head.length) { this.queue.shift(); this.offset = 0; }
    }
    this.sinceReport += out.length;
    if (this.sinceReport >= sampleRate / 10) {
      this.sinceReport = 0;
      this.port.postMessage({ playedMs: (this.played / sampleRate) * 1000, idle: this.queue.length === 0 });
    }
    return true;
  }
}
registerProcessor("playback", Playback);
