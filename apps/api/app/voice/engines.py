"""Speech engines behind two small interfaces, each with a cloud, a local and a scripted implementation.

STT engines emit the same normalised events whichever engine is serving:
    ("speech_started", ""), ("partial", text), ("turn_ended", text), ("error", reason)
TTS engines yield PCM16 mono chunks at `sample_rate`.

The Deepgram, OpenAI and local-service adapters follow the providers' documentation; they have not
been exercised against the live services in this repository's test run.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
from collections.abc import AsyncIterator, Callable

import httpx
import numpy as np

OnEvent = Callable[[tuple[str, str]], None]


# ---------- speech to text ----------
class ScriptedStt:
    """No recognition at all: turns are injected as text. Used in tests and when no speech engine exists."""

    name = "simulated"

    async def start(self, on_event: OnEvent) -> None:
        self.on_event = on_event

    async def feed(self, pcm: bytes) -> None:
        return None

    def inject(self, kind: str, text: str = "") -> None:
        self.on_event((kind, text))

    async def close(self) -> None:
        return None


class _WsStt:
    """Shared plumbing for engines reached over a WebSocket."""

    name = "ws"

    def _connect_args(self) -> tuple[str, dict]:
        raise NotImplementedError

    def _translate(self, msg: dict) -> tuple[str, str] | None:
        raise NotImplementedError

    async def start(self, on_event: OnEvent) -> None:
        import websockets

        url, headers = self._connect_args()
        self._closing = False
        self.ws = await asyncio.wait_for(websockets.connect(url, additional_headers=headers, max_size=2**22), timeout=5)
        self._reader = asyncio.create_task(self._read(on_event))

    async def _read(self, on_event: OnEvent) -> None:
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    continue
                event = self._translate(json.loads(raw))
                if event:
                    on_event(event)
            if not self._closing:
                on_event(("error", f"{self.name} closed the connection"))
        except Exception as exc:  # noqa: BLE001 - any transport failure triggers failover
            if not self._closing:
                on_event(("error", f"{self.name}: {exc}"))

    async def feed(self, pcm: bytes) -> None:
        await self.ws.send(pcm)

    async def close(self) -> None:
        self._closing = True
        with contextlib.suppress(Exception):
            await self.ws.close()


class DeepgramStt(_WsStt):
    """Deepgram Flux: recognition and end-of-turn detection in one model."""

    name = "deepgram"

    def __init__(self, api_key: str, model: str = "flux-general-en"):
        self.api_key, self.model = api_key, model

    def _connect_args(self):
        return (f"wss://api.deepgram.com/v2/listen?model={self.model}&encoding=linear16&sample_rate=16000",
                {"Authorization": f"Token {self.api_key}"})

    def _translate(self, msg: dict):
        if msg.get("type") == "Error":
            return ("error", f"deepgram: {msg.get('description') or msg.get('code')}")
        if msg.get("type") != "TurnInfo":
            return None
        event, text = msg.get("event"), (msg.get("transcript") or "").strip()
        if event == "StartOfTurn":
            return ("speech_started", "")
        if event in ("Update", "EagerEndOfTurn", "TurnResumed"):
            return ("partial", text) if text else None
        if event == "EndOfTurn":
            return ("turn_ended", text)
        return None


class LocalStt(_WsStt):
    """The local speech service (FunASR). It does its own voice tracking and endpointing."""

    name = "funasr"

    def __init__(self, base_url: str):
        self.url = base_url.replace("http", "ws", 1).rstrip("/") + "/stt"

    def _connect_args(self):
        return self.url, {}

    def _translate(self, msg: dict):
        kind = {"speech_started": "speech_started", "partial": "partial", "final": "turn_ended", "error": "error"}.get(msg.get("type"))
        return (kind, (msg.get("text") or "").strip()) if kind else None


# ---------- text to speech ----------
class ToneTts:
    """Not speech: a short tone per word, so playback, waveform and interruption work with no engine at all."""

    name, sample_rate, first_audio_timeout = "tones", 24000, 2.0

    async def synth(self, text: str) -> AsyncIterator[bytes]:
        for word in text.split():
            n = int(self.sample_rate * (0.06 + 0.012 * len(word)))
            freq = 180 + (int(hashlib.md5(word.encode()).hexdigest(), 16) % 12) * 20  # noqa: S324 - not security
            t = np.arange(n) / self.sample_rate
            fade = np.minimum(1.0, np.minimum(np.arange(n), n - np.arange(n)) / (0.005 * self.sample_rate))
            tone = 0.15 * np.sin(2 * np.pi * freq * t) * fade
            yield (np.concatenate([tone, np.zeros(int(0.05 * self.sample_rate))]) * 32767).astype("<i2").tobytes()
            await asyncio.sleep(0)


class OpenAiTts:
    name, sample_rate, first_audio_timeout = "openai", 24000, 4.0

    def __init__(self, api_key: str, model: str, voice: str):
        self.api_key, self.model, self.voice = api_key, model, voice

    async def synth(self, text: str) -> AsyncIterator[bytes]:
        body = {"model": self.model, "voice": self.voice, "input": text, "response_format": "pcm"}
        async with httpx.AsyncClient(timeout=httpx.Timeout(20, connect=5)) as http, http.stream(
                "POST", "https://api.openai.com/v1/audio/speech", json=body,
                headers={"Authorization": f"Bearer {self.api_key}"}) as r:
            r.raise_for_status()
            carry = b""
            async for chunk in r.aiter_bytes(4800):
                data = carry + chunk
                carry = data[len(data) - (len(data) % 2):]        # keep 16-bit samples whole
                if len(data) > 1:
                    yield data[:len(data) - (len(data) % 2)]


class LocalTts:
    """The local speech service (Kokoro)."""

    name, sample_rate, first_audio_timeout = "kokoro", 24000, 6.0

    def __init__(self, base_url: str):
        self.url = base_url.replace("http", "ws", 1).rstrip("/") + "/tts"

    async def synth(self, text: str) -> AsyncIterator[bytes]:
        import websockets

        async with websockets.connect(self.url, max_size=2**22, open_timeout=3) as ws:
            await ws.send(json.dumps({"text": text}))
            async for raw in ws:
                if isinstance(raw, bytes):
                    yield raw
                else:
                    msg = json.loads(raw)
                    if msg.get("type") == "error":
                        raise RuntimeError(msg.get("detail", "local TTS failed"))
                    if msg.get("type") == "done":
                        return


# ---------- fallback ladders ----------
def build_stt_chain(s) -> list[tuple[str, Callable[[], object]]]:
    chain: list[tuple[str, Callable[[], object]]] = []
    if s.deepgram_api_key and s.speech_mode != "local":
        chain.append(("deepgram", lambda: DeepgramStt(s.deepgram_api_key, s.stt_model)))
    if s.speech_url:
        chain.append(("funasr", lambda: LocalStt(s.speech_url)))
    if s.scripted or s.voice_simulation:
        chain.append(("simulated", ScriptedStt))
    return chain


def build_tts_chain(s) -> list[tuple[str, object]]:
    chain: list[tuple[str, object]] = []
    if s.openai_api_key and s.speech_mode != "local":
        chain.append(("openai", OpenAiTts(s.openai_api_key, s.tts_model, s.tts_voice)))
    if s.speech_url:
        chain.append(("kokoro", LocalTts(s.speech_url)))
    if s.scripted or s.voice_simulation:
        chain.append(("tones", ToneTts()))
    return chain
