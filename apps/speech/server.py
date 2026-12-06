"""Local speech service: the fallback engines behind one small WebSocket API.

    ws://127.0.0.1:8010/stt   PCM16 16 kHz mono frames in; JSON out:
                              {"type": "speech_started"} | {"type": "partial", "text"} | {"type": "final", "text"}
    ws://127.0.0.1:8010/tts   {"text": "..."} in; PCM16 24 kHz mono frames out, then {"type": "done"}

Speech to text is FunASR's Fun-ASR-Nano in "one-shot" mode: the open utterance is buffered, re-transcribed
at intervals for live partials, and transcribed once more when the speaker stops. Voice tracking is
energy-based. Text to speech is Kokoro.

STATUS: written from a configuration known to work on this machine, but this file itself has not been run
yet. Runs natively (it needs the Mac's GPU backend), in its own Python 3.11 environment: `make speech`.
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import hashlib
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

log = logging.getLogger("speech")
RATE = 16000
MODEL_ID = os.environ.get("STT_FALLBACK_MODEL", "FunAudioLLM/Fun-ASR-Nano-2512")
SILENCE_RMS = float(os.environ.get("VAD_SILENCE_RMS", "0.012"))
START_MS, END_MS, END_UNFINISHED_MS = 150, 600, 1000     # voiced ms to open a turn; silence ms to close it
PARTIAL_EVERY_MS, MIN_MS, MAX_MS = 700, 300, 25000
UNFINISHED = re.compile(r"(,|\b(and|but|or|so|because|to|the|a|my|i|with|for|if)\b)\s*$", re.I)

_pool = ThreadPoolExecutor(max_workers=1)      # one inference at a time
_stt = None
_tts = None


def verify_model_file() -> None:
    """The model is a pickle-based checkpoint from an unpinned snapshot: check it against a recorded hash."""
    paths = glob.glob(os.path.expanduser("~/.cache/modelscope/**/*Fun-ASR-Nano-2512*/**/model.pt"), recursive=True)
    if not paths:
        log.warning("model.pt not found in the ModelScope cache; it will be downloaded on first load")
        return
    digest = hashlib.sha256()
    with open(paths[0], "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    expected, actual = os.environ.get("FUNASR_MODEL_SHA256", ""), digest.hexdigest()
    if not expected:
        log.warning("FUNASR_MODEL_SHA256 is not set. To pin this model, add to .env:\n  FUNASR_MODEL_SHA256=%s", actual)
    elif expected != actual:
        raise SystemExit(f"model.pt does not match FUNASR_MODEL_SHA256 (got {actual}); refusing to load it")


def load_stt(device: str):
    global _stt
    import torch
    from funasr import AutoModel

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
    verify_model_file()
    log.info("loading %s on %s", MODEL_ID, device)
    _stt = AutoModel(model=MODEL_ID, disable_update=True, disable_pbar=True, device=device)
    _stt.generate(input=torch.from_numpy(np.zeros(RATE, dtype=np.float32)))     # warm up


def transcribe(pcm: np.ndarray) -> str:
    import torch

    # Nano accepts a file path or a torch.Tensor, not a numpy array.
    res = _stt.generate(input=torch.from_numpy(np.ascontiguousarray(pcm)), batch_size=1)
    text = (res[0].get("text") if res and isinstance(res[0], dict) else "") or ""
    return re.sub(r"<\|[^|]*\|>", "", text).strip()


def synthesise(text: str) -> list[bytes]:
    global _tts
    if _tts is None:
        from kokoro import KPipeline

        _tts = KPipeline(lang_code="a")
    chunks = []
    for _, _, audio in _tts(text, voice=os.environ.get("KOKORO_VOICE", "af_heart")):
        a = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        chunks.append((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
    return chunks


async def stt_session(ws) -> None:
    loop = asyncio.get_running_loop()
    buf = np.zeros(0, dtype=np.float32)
    pre = np.zeros(0, dtype=np.float32)
    voiced_ms = silence_ms = 0.0
    open_turn = announced = busy = False
    last_partial_at, last_text, gen = 0, "", 0

    async def partial(snapshot: np.ndarray, g: int) -> None:
        nonlocal busy, last_text
        try:
            text = await loop.run_in_executor(_pool, transcribe, snapshot)
            if text and g == gen:
                last_text = text
                await ws.send(json.dumps({"type": "partial", "text": text}))
        finally:
            busy = False

    async for raw in ws:
        if not isinstance(raw, bytes):
            continue
        block = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        ms = len(block) / RATE * 1000
        voiced = float(np.sqrt(np.mean(block * block))) > SILENCE_RMS if len(block) else False
        if not open_turn:
            if voiced:
                open_turn, buf, voiced_ms, silence_ms = True, np.concatenate([pre, block]), ms, 0.0
            else:
                pre = np.concatenate([pre, block])[-RATE // 2:]          # half a second of pre-roll
            continue
        buf = np.concatenate([buf, block])
        voiced_ms, silence_ms = (voiced_ms + ms, 0.0) if voiced else (voiced_ms, silence_ms + ms)
        if not announced and voiced_ms >= START_MS:
            announced = True
            await ws.send(json.dumps({"type": "speech_started"}))
        length_ms = len(buf) / RATE * 1000
        wait = END_UNFINISHED_MS if UNFINISHED.search(last_text) else END_MS
        if silence_ms >= wait or length_ms >= MAX_MS:
            gen += 1
            pcm, was_speech = buf, announced and length_ms >= MIN_MS
            buf, pre = np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
            open_turn = announced = False
            voiced_ms = silence_ms = 0.0
            last_partial_at, last_text = 0, ""
            if was_speech:
                text = await loop.run_in_executor(_pool, transcribe, pcm)
                if text:
                    await ws.send(json.dumps({"type": "final", "text": text}))
        elif voiced and announced and not busy and (len(buf) - last_partial_at) / RATE * 1000 >= PARTIAL_EVERY_MS:
            busy, last_partial_at = True, len(buf)
            asyncio.create_task(partial(buf.copy(), gen))


async def tts_session(ws) -> None:
    loop = asyncio.get_running_loop()
    async for raw in ws:
        if isinstance(raw, bytes):
            continue
        try:
            text = str(json.loads(raw).get("text", ""))[:2000]
            for chunk in await loop.run_in_executor(_pool, synthesise, text):
                for i in range(0, len(chunk), 9600):
                    await ws.send(chunk[i:i + 9600])
            await ws.send(json.dumps({"type": "done"}))
        except Exception as exc:  # noqa: BLE001 - report and let the API fall back
            log.exception("tts failed")
            await ws.send(json.dumps({"type": "error", "detail": str(exc)[:200]}))


async def handler(ws) -> None:
    path = ws.request.path
    try:
        if path == "/stt" and _stt is not None:
            await stt_session(ws)
        elif path == "/tts":
            await tts_session(ws)
        else:
            await ws.close(code=4404)
    except Exception:  # noqa: BLE001 - a broken connection must not take the service down
        log.exception("session failed")


async def main() -> None:
    import websockets

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--device", default=os.environ.get("STT_FALLBACK_DEVICE", "auto"))
    ap.add_argument("--no-stt", action="store_true", help="serve text to speech only")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not args.no_stt:
        load_stt(args.device)
    async with websockets.serve(handler, "127.0.0.1", args.port, max_size=2**22):
        log.info("speech service ready on ws://127.0.0.1:%d (stt=%s)", args.port, _stt is not None)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
