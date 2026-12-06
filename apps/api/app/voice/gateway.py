"""Voice gateway: one WebSocket per call.

Audio in goes to the active STT engine; each finished user turn runs through the same `run_turn` as
chat; replies are synthesised sentence by sentence and streamed back. Both speech directions fall
back to the next engine when one fails. Interruption rules live here.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import re
import time
import uuid
from datetime import UTC, datetime

from fastapi import WebSocket, WebSocketDisconnect

from .. import history
from ..agent.runner import mark_interrupted, pending_interrupt, run_turn
from ..db import EventRow
from ..identity import _EMAIL as EMAIL
from ..identity import CODE_SENT, correct_email, say_email, send_code, spell_email, spoken_digits, spoken_email, verify_credentials
from ..obs import costs
from ..obs.trace import CostMeter
from ..runtime import rt
from ..security.output import redact
from ..tools.crm import create_ticket
from . import engines

FILLER = "One moment while I check that."
FILLER_AFTER_S = 0.8
VERIFY_PROMPT = "Please complete the verification form on your screen."
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


VERIFY_EMAIL = "To confirm it's you, please say the email address on your account. You can also use the form on your screen."
VERIFY_READBACK = "Thank you. Would you like me to read back the address I heard?"
VERIFY_CODE = "Please say the six digit code, one digit at a time."
VERIFY_FIX = ("Sorry about that. Tell me what to change, for example: wind, not wide. "
              "You can also spell it, ask me to spell it back, or say the whole address again.")
VERIFY_MAX_TRIES = 4
_REPEAT = re.compile(r"\b(repeat|say (it|that) again|once more|one more time|pardon|come again|did(n'?t| not) (hear|catch|get) (you|that|it)|"
                     r"could(n'?t| not) hear|what did you say|what was that)\b", re.IGNORECASE)
_RESEND = re.compile(r"\b(re-?send|send (it|the code|a new one|another)( again)?|new code|another code|did(n'?t| not) (get|receive) (it|the code|a code)|"
                     r"no code|code (expired|did(n'?t| not) (come|arrive)))\b", re.IGNORECASE)
_SPELL = re.compile(r"\b(letter by letter|spell(ed| it| that| out)?|one letter at a time)\b", re.IGNORECASE)
# Confirming what was heard is low stakes, so this is broader than the strict yes used to approve an action.
_AFFIRM = re.compile(r"^\W*(yes|yeah|yep|yup|ya|sure|ok(ay)?|correct|right|exactly|absolutely|affirmative|uh[- ]?huh|mm[- ]?hmm|please do|go ahead|"
                     r"it is|that is (right|correct|it)|that'?s (right|correct|it)|sounds (right|good)|looks (right|good))\b", re.IGNORECASE)
VERIFY_RETRY = {"email": "Sorry, I didn't catch an email address. Please say it like this: name, at, company, dot, com.",
                "code": "Sorry, I need six digits. Please say the code again, one digit at a time."}
VERIFY_AGAIN = "That didn't match our records. Let's try once more. Please say the email address on your account."
_CANCEL = re.compile(r"\b(cancel|never ?mind|forget it|stop)\b", re.IGNORECASE)
_MONEY = re.compile(r"\$\s?(\d[\d,]*)(?:\.(\d{2}))?")
_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTHS = ("January February March April May June July August September October November December").split()


def _money(m: re.Match) -> str:
    whole, cents = m.group(1), int(m.group(2) or 0)
    n = int(whole.replace(",", ""))
    if n == 0 and cents:
        return f"{cents} cents"
    return f"{whole} dollar{'' if n == 1 else 's'}" + (f" and {cents} cents" if cents else "")


def _date(m: re.Match) -> str:
    month = int(m.group(2))
    return f"{_MONTHS[month - 1]} {int(m.group(3))}, {m.group(1)}" if 1 <= month <= 12 else m.group(0)


def for_speech(text: str) -> str:
    """Rewrite what is on screen into what should be said: no citations, money and dates in words' order
    ("$240.00" is said "240 dollars", "2026-11-21" is said "November 21, 2026"), list items as sentences."""
    text = re.sub(r"\(Source:[^)]*\)\)?", "", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", line).strip()
        if line:
            lines.append(line if line[-1] in ".!?:;," else line + ".")
    text = _DATE.sub(_date, _MONEY.sub(_money, " ".join(lines)))
    return re.sub(r"\s+", " ", text.replace("$", "").replace("_", " ").replace("*", "")).strip()


class VoiceConnection:
    def __init__(self, ws: WebSocket, session_id: str):
        self.ws, self.session_id = ws, session_id
        self.stt_chain = engines.build_stt_chain(rt.settings)
        self.tts_chain = engines.build_tts_chain(rt.settings)
        self.stt_i = self.tts_i = 0
        self.stt = None
        self.events: asyncio.Queue = asyncio.Queue()
        self.recent_audio: collections.deque[bytes] = collections.deque(maxlen=100)   # about 2 s of 20 ms frames
        self.state = "idle"
        self.turn: asyncio.Task | None = None
        self.utterance: dict | None = None
        self.playback_done = asyncio.Event()
        self.speech_started_at = 0.0
        self.approval_ok_after = 0.0     # utterances that began before this moment cannot approve an action
        self.proposal_id: str | None = None   # the proposal this call last asked the caller about
        # Latency of the current exchange: when the caller stopped talking, when the reply text was ready, which turn.
        self.heard_at: float | None = None
        self.text_ready_at: float | None = None
        self.turn_id: str | None = None
        self.first_audio_due = False
        # Speech not yet added to the conversation's costs: bytes heard and milliseconds spoken, by engine.
        self.heard_bytes: dict[str, int] = collections.defaultdict(int)
        self.spoken_ms: dict[str, float] = collections.defaultdict(float)
        self.verify: dict | None = None  # spoken identity check in progress: {stage, email, misses}
        self.verify_failed = False

    # ----- plumbing -----
    async def send(self, type_: str, **data) -> None:
        await self.ws.send_text(json.dumps({
            "seq": next(rt.seq(self.session_id)), "session_id": self.session_id, "turn_id": "",
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "type": type_, "data": data}))

    async def _first_audio(self, engine: str) -> None:
        """The first audio of a reply has just been sent: report how long the caller waited, and store it with the turn."""
        self.first_audio_due = False
        if self.heard_at is None or not self.turn_id:
            return
        now = time.monotonic()
        data = {"heard_to_text_ms": round(((self.text_ready_at or now) - self.heard_at) * 1000),
                "heard_to_audio_ms": round((now - self.heard_at) * 1000), "tts": engine}
        self.heard_at = None
        event = {"seq": next(rt.seq(self.session_id)), "session_id": self.session_id, "turn_id": self.turn_id,
                 "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "type": "voice.latency", "data": data}
        await self.ws.send_text(json.dumps(event))
        with contextlib.suppress(Exception):          # a measurement: never worth failing a call over
            async with rt.maker() as db:
                db.add(EventRow(session_id=self.session_id, seq=event["seq"], payload=event))
                await db.commit()

    def _unbilled(self) -> dict:
        """Speech since the last tally, as seconds and estimated cost. Clears the counters."""
        heard, spoken = dict(self.heard_bytes), dict(self.spoken_ms)
        self.heard_bytes.clear()
        self.spoken_ms.clear()
        stt_s = {name: n / 2 / 16000 for name, n in heard.items()}          # 16 kHz, 16-bit mono from the browser
        tts_s = {name: ms / 1000 for name, ms in spoken.items()}
        return {"stt_seconds": sum(stt_s.values()), "tts_seconds": sum(tts_s.values()),
                "stt_usd": sum(costs.speech_usd(n, s) for n, s in stt_s.items()),
                "tts_usd": sum(costs.speech_usd(n, s) for n, s in tts_s.items())}

    async def _bill(self, helper_usd: float = 0.0) -> None:
        """Move what has been heard and spoken since the last call into the conversation's cost totals."""
        amounts = {**self._unbilled(), "helper_usd": helper_usd}
        if not any(amounts.values()):
            return
        with contextlib.suppress(Exception):
            totals = await costs.add(self.session_id, **amounts)
            await self.send("voice.cost", **totals)

    async def set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            await self.send("voice.state", state=state)

    def engine_names(self) -> dict:
        return {"stt": self.stt_chain[self.stt_i][0] if self.stt_i < len(self.stt_chain) else None,
                "tts": self.tts_chain[self.tts_i][0] if self.tts_i < len(self.tts_chain) else None}

    # ----- listening, with fallback -----
    async def start_stt(self, reason: str | None = None) -> None:
        if self.stt is not None:
            with contextlib.suppress(Exception):
                await self.stt.close()
            self.stt = None
        while self.stt_i < len(self.stt_chain):
            name, factory = self.stt_chain[self.stt_i]
            try:
                stt = factory()
                await stt.start(self.events.put_nowait)
                for frame in list(self.recent_audio):          # do not lose the utterance in progress
                    await stt.feed(frame)
                self.stt = stt
                if reason:
                    await self.send("notice", code="STT_FALLBACK", message=f"Voice recognition switched to {name}; quality may be reduced.")
                await self.send("voice.engine", **self.engine_names())
                return
            except Exception as exc:  # noqa: BLE001 - try the next engine
                reason = reason or str(exc)
                self.stt_i += 1
        await self.send("notice", code="VOICE_UNAVAILABLE", message="Voice recognition is unavailable. You can keep typing.")
        await self.send("voice.engine", **self.engine_names())

    async def stt_loop(self) -> None:
        while True:
            kind, text = await self.events.get()
            if kind == "error":
                self.stt_i += 1
                await self.start_stt(reason=text)
            elif kind == "speech_started":
                self.speech_started_at = time.monotonic()
                await self.barge_in()
            elif kind == "partial":
                masked = self.verify is not None and self.verify["stage"] != "email"
                await self.send("transcript.partial", text="\u2022 \u2022 \u2022" if masked else text)
            elif kind == "turn_ended" and text and self.verify is not None:
                self.heard_at = None
                self.start(self._verify_step(text))          # handled here; never sent to the model
            elif kind == "turn_ended" and text:
                self.heard_at = time.monotonic()            # the caller has stopped talking: the wait starts here
                await self.send("transcript.final", text=text)
                await self.start_turn({"type": "message", "text": text, "proposal_id": self.proposal_id,
                                       "allow_approval": self.speech_started_at >= self.approval_ok_after})

    # ----- speaking, with fallback -----
    async def _synth(self, uid: str, index: int, sentence: str) -> float | None:
        while self.tts_i < len(self.tts_chain):
            name, engine = self.tts_chain[self.tts_i]
            try:
                stream = engine.synth(sentence).__aiter__()
                first = await asyncio.wait_for(stream.__anext__(), timeout=engine.first_audio_timeout)
                await self.send("audio.meta", utterance=uid, index=index, text=sentence, sample_rate=engine.sample_rate, engine=name)
                await self.ws.send_bytes(first)
                if self.first_audio_due:
                    await self._first_audio(name)
                n = len(first)
                async for chunk in stream:
                    await self.ws.send_bytes(chunk)
                    n += len(chunk)
                self.spoken_ms[name] += n / 2 / engine.sample_rate * 1000
                return n / 2 / engine.sample_rate * 1000
            except StopAsyncIteration:
                return 0.0
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - this engine failed; try the next for the same sentence
                self.tts_i += 1
                nxt = self.tts_chain[self.tts_i][0] if self.tts_i < len(self.tts_chain) else None
                await self.send("notice", code="TTS_FALLBACK", message=(f"The voice changed to a backup ({nxt})." if nxt
                                else "Voice output is unavailable; the answer is shown as text."))
                await self.send("voice.engine", **self.engine_names())
        return None

    async def speak(self, text: str, *, kind: str = "reply", wait: bool = True) -> None:
        text = for_speech(text)
        if not text or self.tts_i >= len(self.tts_chain):
            return
        uid = uuid.uuid4().hex[:12]
        self.utterance = {"id": uid, "kind": kind, "sentences": [], "played_ms": 0.0}
        self.first_audio_due = kind in ("reply", "prompt") and self.heard_at is not None
        self.playback_done.clear()
        await self.set_state("speaking")
        total = 0.0
        for index, sentence in enumerate(s for s in _SENTENCE.split(text) if s.strip()):
            ms = await self._synth(uid, index, sentence)
            if ms is None:
                break
            total += ms
            self.utterance["sentences"].append((sentence, total))
        await self.send("audio.meta", utterance=uid, done=True, ms=round(total))
        await self._bill()
        if wait:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.playback_done.wait(), timeout=total / 1000 + 1.0)

    def heard_so_far(self) -> str:
        u = self.utterance or {"sentences": [], "played_ms": 0}
        return " ".join(s for s, end in u["sentences"] if end <= u["played_ms"] + 50)

    # ----- turns -----
    async def start_turn(self, payload: dict) -> None:
        if self.turn and not self.turn.done():
            if self.session_id in rt.critical:
                return                                   # an action is executing; let it finish
            self.turn.cancel()
            await asyncio.gather(self.turn, return_exceptions=True)
        self.turn = asyncio.create_task(self._turn(payload))

    def start(self, coro) -> None:
        """Run a gateway-only step (no agent turn) as the current task, so barge-in can still interrupt it."""
        if self.turn and not self.turn.done():
            self.turn.cancel()
        self.turn = asyncio.create_task(coro)

    # ----- spoken identity check -----
    async def begin_verification(self) -> None:
        self.verify = {"stage": "email", "email": "", "misses": 0}
        await self._say(VERIFY_AGAIN if self.verify_failed else VERIFY_EMAIL)
        await self.set_state("listening")

    async def _verify_miss(self, prompt: str, why: str = "unclear") -> None:
        """Unclear speech. After four tries a person takes over; the form stays open the whole time."""
        v = self.verify
        v["misses"] += 1
        await self._note(why, tries_left=max(0, VERIFY_MAX_TRIES - v["misses"]))
        if v["misses"] >= VERIFY_MAX_TRIES:
            self.verify = None
            ticket = await create_ticket(self.session_id, "verification_failed", "Identity could not be verified by voice.")
            await self.send("escalation.created", **ticket)
            await self.speak(f"I'm having trouble verifying you by voice, so I've passed this to a human agent. "
                             f"Your ticket reference is {ticket['ticket_id']}. You can also use the form on your screen.", kind="prompt")
        else:
            await self._say(prompt)
        await self.set_state("listening")

    async def _verify_step(self, text: str) -> None:
        """The customer is saying their email or code. This transcript stays in the gateway: it is parsed here,
        checked by the identity module, and shown on screen only in masked form."""
        v = self.verify
        if v is None:
            return
        stage = v["stage"]
        if stage != "code":
            return await self._address_step(text)
        if _CANCEL.search(text):                        # they changed their mind: an ordinary message again
            self.verify = None
            await self.send("transcript.final", text=text)
            return await self._turn({"type": "message", "text": text, "allow_approval": False})
        if _REPEAT.search(text) and v.get("said"):      # "sorry, say that again": repeat it, do not treat it as an answer
            await self.send("transcript.final", text=text)
            await self._say(v["said"])
        elif _RESEND.search(text):
            await self.send("transcript.final", text=text)
            return await self._send_code()
        else:
            # The code. People pause between digits and the recogniser may end the turn early, so digits are
            # collected across utterances until there are six.
            await self.send("transcript.final", text="(verification code, spoken)")
            heard = spoken_digits(text, lenient=True)
            digits = v.get("digits", "") + heard
            if not heard or len(digits) > 6:
                v["digits"] = ""
                return await self._verify_miss(VERIFY_RETRY["code"], "no_digits_heard" if not heard else "more_than_six_digits")
            if len(digits) < 6:
                v["digits"] = digits
                await self._note("digits_so_far", count=len(digits))
                await self._say("Go on.")
            else:
                self.verify = None
                status = await verify_credentials(self.session_id, v["email"], digits)   # exact address, exact code
                self.verify_failed = status != "verified"
                await self._note("code_checked", result=status)
                return await self._turn({"type": "verification_result", "status": status})
        await self.set_state("listening")

    def _interpret(self, stage: str, text: str, current: str, heard) -> tuple[str, str | None]:
        """What the caller meant, as (intent, address). The fast model's reading is used when there is one and its
        address is well formed; otherwise the pattern rules decide. Either way the result is only ever a claim about
        what was said: it is checked against nothing here."""
        if heard is not None:
            address = (heard.address or "").strip().lower() or None
            if address and not EMAIL.fullmatch(address):
                address = None
            if heard.intent in ("address", "correction") and address is None:
                address = spoken_email(text) or (correct_email(current, text) if current else None)
            if heard.intent in ("address", "correction"):
                return ("address", address) if address else ("other", None)
            return heard.intent, None
        if _CANCEL.search(text):
            return "cancel", None
        if _REPEAT.search(text):
            return "repeat", None
        if _SPELL.search(text):
            return "spell", None
        address = spoken_email(text) or (correct_email(current, text) if current and stage == "confirm" else None)
        if address:
            return "address", address
        if _AFFIRM.search(text):
            return "confirm", None
        return ("deny" if stage != "email" else "other"), None

    async def _address_step(self, text: str) -> None:
        """Taking the email address: say it, optionally hear it back (spelled out on request), correct it, confirm it."""
        v = self.verify
        stage = v["stage"]
        meter = CostMeter(rt.pricing)
        extra = {"config": {"callbacks": [meter]}} if getattr(rt.understand, "metered", False) else {}
        heard = await rt.understand(stage, v.get("said", ""), v["email"], text, **extra) if rt.understand else None
        await self._bill(helper_usd=meter.usd)
        intent, address = self._interpret(stage, text, v["email"], heard)
        await self.send("transcript.final", text="(email address, spoken)" if stage == "email" else text)
        if intent == "cancel":                          # they changed their mind: an ordinary message again
            self.verify = None
            return await self._turn({"type": "message", "text": text, "allow_approval": False})
        if intent == "repeat" and v.get("said"):
            await self._say(v["said"])
        elif intent == "spell" and v["email"]:
            v["stage"] = "confirm"
            await self._say(f"I have: {spell_email(v['email'])}. Is that right?")
        elif intent == "address":
            first = not v["email"]
            v["email"] = address
            if stage == "email" and first:
                v["stage"] = "readback"
                await self._say(VERIFY_READBACK)
            else:
                v["stage"] = "confirm"
                await self._say(f"I now have: {say_email(address)}. Is that right?")
        elif stage == "email":
            return await self._verify_miss(VERIFY_RETRY["email"], "no_address_heard")
        elif stage == "readback" and intent == "confirm":   # read back what was heard, never an address from our records
            v["stage"] = "confirm"
            await self._say(f"I heard: {say_email(v['email'])}. Is that right?")
        elif stage == "confirm" and intent != "confirm":
            return await self._verify_miss(VERIFY_FIX, "confirmation_unclear")
        else:                                           # confirmed, or no read-back wanted
            return await self._send_code()
        await self.set_state("listening")

    async def _say(self, prompt: str) -> None:
        if self.verify is not None:
            self.verify["said"] = prompt                # so it can be repeated on request
        await self.speak(prompt, kind="prompt")

    async def _note(self, outcome: str, **detail) -> None:
        """A trail of what happened during a spoken check, for the inspector's State tab. It records stages and
        outcomes only: never the address, the code, or whether the address matched an account."""
        sess = await rt.sessions.get(self.session_id)
        log = (sess.get("voice_check") or [])[-11:] + [{"at": datetime.now(UTC).isoformat(timespec="seconds"), "outcome": outcome, **detail}]
        await rt.sessions.patch(self.session_id, voice_check=log)

    async def _send_code(self) -> None:
        """The address is settled: send the one-time code. The customer hears the same sentence whether or not the
        address has an account; with simulated delivery the code is also shown on screen in place of their inbox."""
        v = self.verify
        v.update(stage="code", digits="")
        code = await send_code(self.session_id, v["email"])
        await self._note("code_requested")
        if code and rt.settings.simulate_code_delivery:
            await self.send("verification.code_sent", to=redact(v["email"]), code=code, simulated=True)
        await self._say(f"{CODE_SENT} {VERIFY_CODE}")
        await self.set_state("listening")

    async def _turn(self, payload: dict) -> None:
        await self.set_state("thinking")
        final = prompt = None
        is_action = False
        filler: asyncio.Task | None = None
        try:
            async for ev in run_turn(self.session_id, payload, modality="voice"):
                await self.ws.send_text(json.dumps(ev))
                kind, data = ev["type"], ev["data"]
                self.turn_id = ev["turn_id"]
                if kind == "tool.started" and filler is None and data["name"] != "verify_identity":
                    filler = asyncio.create_task(self._filler())      # only heard if the lookups take a while
                elif kind == "message.completed":
                    final = data["text"]
                elif kind == "action.proposed":
                    prompt, is_action = f"{data['summary']} Shall I go ahead?", True
                    self.proposal_id = data["id"]             # a spoken yes answers this question and no other
                elif kind == "verification.requested":
                    if rt.settings.voice_verification:
                        misses = (self.verify or {}).get("misses", 0)
                        self.verify = {"stage": "email", "email": "", "misses": misses}
                        left = data.get("attempts_left")
                        prompt = (VERIFY_AGAIN if left is None else
                                  f"That didn't match our records. You have {left} attempt{'' if left == 1 else 's'} left. "
                                  "Please say the email address on your account.") if data.get("retry") or self.verify_failed else VERIFY_EMAIL
                        self.verify["said"] = prompt
                    else:
                        prompt = VERIFY_PROMPT
        finally:
            if filler and not filler.done():
                filler.cancel()
                await asyncio.gather(filler, return_exceptions=True)
        self.text_ready_at = time.monotonic()
        if final:
            await self.speak(final, kind="reply")
        elif prompt:
            if is_action:
                self.approval_ok_after = float("inf")      # nothing said during the question can approve it
            await self.speak(prompt, kind="prompt")
            if is_action:
                self.approval_ok_after = time.monotonic()
        await self.set_state("listening")

    async def _filler(self) -> None:
        await asyncio.sleep(FILLER_AFTER_S)
        await self.speak(FILLER, kind="filler", wait=False)

    async def barge_in(self) -> None:
        """The user started talking over the agent."""
        if self.state not in ("speaking", "thinking"):
            return
        await self.send("voice.interrupt", utterance=(self.utterance or {}).get("id"))
        if self.session_id in rt.critical:
            return                                       # audio stops, but an executing action completes
        heard, was_reply = self.heard_so_far(), self.state == "speaking" and (self.utterance or {}).get("kind") == "reply"
        if self.turn and not self.turn.done():
            self.turn.cancel()
            await asyncio.gather(self.turn, return_exceptions=True)
        if self.approval_ok_after == float("inf"):
            self.approval_ok_after = time.monotonic()
        if was_reply:
            await mark_interrupted(self.session_id, heard)   # history records what was actually heard
        await self.set_state("listening")

    # ----- client messages -----
    async def on_control(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "playback":
            if self.utterance and msg.get("utterance") == self.utterance["id"]:
                self.utterance["played_ms"] = float(msg.get("played_ms") or 0)
                if msg.get("done"):
                    self.playback_done.set()
        elif kind == "text":
            self.verify = None
            await self.barge_in()
            self.heard_at = time.monotonic()                # typed during the call: the wait starts when it was sent
            await self.start_turn({"type": "message", "text": str(msg.get("text", ""))[:4000], "proposal_id": msg.get("proposal_id")})
        elif kind == "confirm":
            await self.start_turn({"type": "confirm_action", "approved": bool(msg.get("approved")), "proposal_id": msg.get("proposal_id")})
        elif kind == "verify":
            self.verify = None                              # the form was used instead of speech
            status = await verify_credentials(self.session_id, str(msg.get("email", ""))[:200], str(msg.get("code", ""))[:32])
            await self.start_turn({"type": "verification_result", "status": status})
        elif kind in ("say", "speech_started") and isinstance(self.stt, engines.ScriptedStt):
            # Simulated speech: only when no recognition engine is serving.
            if kind == "speech_started":
                self.stt.inject("speech_started")
            else:
                self.stt.inject("speech_started")
                self.stt.inject("turn_ended", str(msg.get("text", ""))[:2000])

    async def run(self) -> None:
        await self.ws.accept()
        await self.start_stt()
        await self.set_state("listening")
        loop = asyncio.create_task(self.stt_loop())
        pending = await pending_interrupt(self.session_id)
        if rt.settings.voice_verification and pending and pending.get("kind") == "verification":
            self.start(self.begin_verification())      # a check was already waiting (asked for in chat): continue it by voice
        try:
            while True:
                message = await self.ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    frame = message["bytes"][:6400]
                    self.recent_audio.append(frame)
                    if self.stt is not None:
                        try:
                            await self.stt.feed(frame)
                            self.heard_bytes[self.stt_chain[self.stt_i][0]] += len(frame)
                        except Exception as exc:  # noqa: BLE001 - a dead engine triggers fallback
                            self.events.put_nowait(("error", str(exc)))
                elif message.get("text"):
                    try:
                        msg = json.loads(message["text"][:20000])
                    except ValueError:
                        continue
                    if isinstance(msg, dict):
                        await self.on_control(msg)
        except WebSocketDisconnect:
            pass
        finally:
            for task in (loop, self.turn):
                if task and not task.done():
                    task.cancel()
            await asyncio.gather(*(t for t in (loop, self.turn) if t), return_exceptions=True)
            if self.stt is not None:
                with contextlib.suppress(Exception):
                    await self.stt.close()
            with contextlib.suppress(Exception):
                await costs.add(self.session_id, **self._unbilled())      # the socket is closed: totals only
            with contextlib.suppress(Exception):          # the call is over: leave a note on the customer's account
                await asyncio.wait_for(history.write_note(self.session_id), timeout=15)
