"""run_turn: the single entry point for a turn, shared by chat and voice.

Screens the input, runs or resumes the graph, and yields protocol events. Text is released to the
client only after the graph's output checks have passed.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.types import Command
from sqlalchemy import select

from ..db import EventRow, TurnRow
from ..identity import MAX_ATTEMPTS, sign_out, still_active
from ..obs.trace import TraceHandler
from ..runtime import TurnBus, rt
from ..security.screen import is_yes, normalise, screen_all
from ..tools.crm import create_ticket
from .prompts import REFUSAL, UNAVAILABLE
from .scripted import text_of

RISK = {"attack": 3, "suspicious": 1}
SUPERSEDED = ("You've continued this in another conversation, so I've signed you out here to keep your account safe. "
              "If you'd like to carry on in this one, verify your identity again.")
STALE = "That answer was for an earlier request, so nothing was done. This is what is waiting for your answer now."
READ_ONLY_AT, LOCK_AT = 3, 6


def _cfg(session_id: str, bus: TurnBus | None = None) -> dict:
    cfg: dict = {"configurable": {"thread_id": session_id}, "recursion_limit": 60}
    if bus:
        cfg["callbacks"] = [TraceHandler(bus, rt.pricing, rt.settings.fallback_model, rt.settings.fast_model)]
    return cfg


def _resume(pending: dict, answer: dict) -> Command:
    """Answer one specific interrupt. The answer names the tool call it is for; the guard checks that."""
    return Command(resume={pending["_iid"]: {**answer, "for": pending["id"]}})


async def pending_interrupt(session_id: str) -> dict | None:
    snap = await rt.graph.aget_state(_cfg(session_id), subgraphs=True)
    ints = list(getattr(snap, "interrupts", ()) or ())
    if not ints:
        ints = [i for t in snap.tasks for i in (t.interrupts or ())]
    return {**ints[0].value, "_iid": ints[0].id} if ints else None


async def visible_history(session_id: str) -> list[dict]:
    snap = await rt.graph.aget_state(_cfg(session_id))
    out = []
    for m in (snap.values or {}).get("messages", []):
        if isinstance(m, HumanMessage) and not m.additional_kwargs.get("internal"):
            out.append({"role": "user", "text": text_of(m), "modality": m.additional_kwargs.get("modality", "chat")})
        elif isinstance(m, AIMessage) and not m.tool_calls and text_of(m).strip():
            out.append({"role": "assistant", "text": text_of(m)})
    return out


async def mark_interrupted(session_id: str, heard: str) -> None:
    """Rewrite the last reply to what the customer actually heard before they interrupted."""
    cfg = _cfg(session_id)
    snap = await rt.graph.aget_state(cfg)
    messages = (snap.values or {}).get("messages", [])
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or last.tool_calls:
        return
    heard = heard.strip()
    text = f"{heard} [interrupted by the customer here]" if heard else "[The customer interrupted before hearing this reply.]"
    await rt.graph.aupdate_state(cfg, {"messages": [RemoveMessage(id=last.id), AIMessage(content=text, additional_kwargs={"interrupted": True})]},
                                 as_node="escalate")


async def run_turn(session_id: str, payload: dict, modality: str = "chat") -> AsyncIterator[dict]:
    """Runs one turn and stores its events and trace, whether it finishes, fails or is interrupted."""
    await rt.ensure_seq(session_id)
    events: list[dict] = []
    bus: TurnBus | None = None
    turn = _run_turn(session_id, payload, modality)
    try:
        async for event in turn:
            bus = bus or rt.buses.get(session_id)
            events.append(event)
            yield event
    finally:
        with contextlib.suppress(Exception):
            await turn.aclose()               # if the reader went away, stop the turn now and not when memory is reclaimed
        if bus is not None and bus.cut is not None:
            events.append(bus.cut)        # stored, not sent: nobody is reading any more
        if events:
            with contextlib.suppress(Exception):
                await asyncio.shield(_persist(session_id, events))


async def stored_request(session_id: str, request_id: str) -> list[dict] | None:
    """The stored events of the turn a request started, or None if no stored turn carries that request id."""
    async with rt.maker() as db:
        rows = (await db.execute(select(EventRow).where(EventRow.session_id == session_id)
                                 .order_by(EventRow.seq.desc()).limit(800))).scalars().all()
    events = [r.payload for r in reversed(rows)]
    turn = next((e["turn_id"] for e in events if e["type"] == "turn.started" and e["data"].get("request_id") == request_id), None)
    return [e for e in events if e["turn_id"] == turn] if turn else None


async def settled_request(session_id: str, request_id: str) -> list[dict] | None:
    """What became of a request: waits for its turn if that is still running, then returns the stored events."""
    running = rt.requests.get((session_id, request_id))
    if running is not None:
        await asyncio.wait({running})
    return await stored_request(session_id, request_id)


async def stream_turn(session_id: str, payload: dict, prepare=None) -> AsyncIterator[dict]:
    """A chat turn for an HTTP client. The turn runs in its own task, so a client that stops reading (a closed
    tab, a dropped network) does not cut it short: it finishes, is stored, and can be collected by request id.
    A request id that was already used returns that turn's events; it never runs a second turn.
    `prepare` runs once, just before the turn, and its result is merged into the payload."""
    rid = payload.get("request_id")
    if rid and (session_id, rid) in rt.requests:
        for e in await settled_request(session_id, rid) or []:
            yield e
        return
    q: asyncio.Queue = asyncio.Queue()

    async def pump() -> None:
        try:
            done = await stored_request(session_id, rid) if rid else None
            if done is None:
                if prepare is not None:
                    payload.update(await prepare())
                async for e in run_turn(session_id, payload):
                    q.put_nowait(e)
            else:
                for e in done:
                    q.put_nowait(e)
        finally:
            q.put_nowait(None)

    task = asyncio.create_task(pump())
    rt.turn_tasks.add(task)
    if rid:
        rt.requests[(session_id, rid)] = task

    def finished(t: asyncio.Task) -> None:
        rt.turn_tasks.discard(t)
        rt.requests.pop((session_id, rid), None)
        if not t.cancelled():
            t.exception()                 # collected here so a failure is not reported as never retrieved

    task.add_done_callback(finished)
    while (e := await q.get()) is not None:
        yield e


def _throttle(session_id: str, kind: str) -> tuple[str, str] | None:
    """Abuse limits: a daily spend cap for the whole app and a message rate limit per conversation."""
    today = date.today().isoformat()
    if rt.spend["day"] != today:
        rt.spend = {"day": today, "usd": 0.0}
    cap = rt.settings.daily_spend_cap_usd
    if cap and rt.spend["usd"] >= cap:
        return "SPEND_CAP", "The assistant has reached its usage limit for today. Please contact support directly."
    if kind == "message":
        times, now = rt.turn_times.setdefault(session_id, deque()), time.monotonic()
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= rt.settings.max_turns_per_minute:
            return "RATE_LIMITED", "You're sending messages faster than I can answer. Please wait a moment and try again."
        times.append(now)
    return None


async def _persist(session_id: str, events: list[dict]) -> None:
    summary = next((t for t in reversed(rt.traces.get(session_id, [])) if t["turn_id"] == events[0]["turn_id"]), None)
    async with rt.maker() as db:
        db.add_all([EventRow(session_id=session_id, seq=e["seq"], payload=e) for e in events])
        if summary:
            db.add(TurnRow(id=summary["turn_id"], session_id=session_id, summary=summary))
        await db.commit()


async def _run_turn(session_id: str, payload: dict, modality: str = "chat") -> AsyncIterator[dict]:
    """payload: {"type": "message", "text"} | {"type": "confirm_action", "approved"} | {"type": "verification_result"}"""
    async with rt.lock(session_id):
        bus = TurnBus(session_id, uuid.uuid4().hex, rt.seq(session_id))
        rt.buses[session_id] = bus
        t0 = time.perf_counter()
        status = "completed"
        try:
            started = {"modality": modality, "input": payload.get("type", "message")}
            if payload.get("request_id"):
                started["request_id"] = payload["request_id"]
            if payload.get("type", "message") == "message":      # stored, so the page can be rebuilt after a reload
                started["text"] = normalise(payload.get("text", ""), rt.settings.max_input_chars)
            yield bus.make("turn.started", **started)
            if payload.get("type") == "verification_result" and payload.get("status"):
                yield bus.make("verification.result", status=payload["status"])     # in order, and stored for replay
            sess = await rt.sessions.get(session_id)
            sess["modality"] = modality
            sess["read_only_turn"] = sess["risk"] >= READ_ONLY_AT
            del sess["retrieval"][:-30]      # kept across turns so a later answer can still cite what was read earlier
            pending = await pending_interrupt(session_id)
            kind = payload.get("type", "message")
            graph_input = None
            direct_reply = None
            reask = None
            reshow = None            # a pending proposal to put in front of the customer again
            # An answer counts only for the proposal it names: the one the customer was actually shown or asked.
            names_pending = bool(pending and pending.get("kind") == "action" and payload.get("proposal_id") == pending["id"])
            ident = sess["identity"]
            if ident["status"] == "verified" and not await still_active(session_id, ident["customer_id"]):
                sign_out(sess)       # the customer verified somewhere else since
            superseded = bool(sess.pop("superseded", None)) and kind != "verification_result"
            if superseded:
                yield bus.make("session.superseded")

            if superseded:
                direct_reply = SUPERSEDED       # said in code; what was sent is not acted on
            elif sess["locked"]:
                direct_reply = "This session has been locked for security review. Please start a new conversation or contact support."
            elif (blocked := _throttle(session_id, kind)) is not None:
                yield bus.make("notice", code=blocked[0], message=blocked[1])
                direct_reply = blocked[1]
            elif kind == "message":
                text = normalise(payload.get("text", ""), rt.settings.max_input_chars)
                # The model screen is traced like any other call: it has a row in the timeline and its cost is counted.
                verdict = await screen_all(text, rt.screener, config={"tags": ["input-screen"], "callbacks": [
                    TraceHandler(bus, rt.pricing, rt.settings.fallback_model, rt.settings.fast_model)]})
                if verdict["verdict"] != "benign":
                    sess["risk"] += RISK[verdict["verdict"]]
                    yield bus.make("security.flag", source="input_screen", category=verdict["category"],
                                   verdict=verdict["verdict"], risk=sess["risk"])
                    bus.flags.append(verdict)
                    if sess["risk"] >= LOCK_AT:
                        sess["locked"] = True
                        yield bus.make("security.lock", reason="repeated attack attempts")
                    sess["read_only_turn"] = True
                if not text:
                    direct_reply = "I didn't catch that. What can I help you with?"
                elif verdict["verdict"] == "attack":
                    direct_reply = REFUSAL
                elif pending and pending.get("kind") == "action" and is_yes(text) and payload.get("allow_approval", True) and not names_pending:
                    reshow = pending      # a yes that does not name this proposal approves nothing
                elif pending and pending.get("kind") == "action":
                    # In voice, an approval only counts if the utterance began after the question finished playing.
                    approved = is_yes(text) and not sess["read_only_turn"] and payload.get("allow_approval", True) and names_pending
                    graph_input = _resume(pending, {"approved": True} if approved else {"approved": False, "user_text": text})
                elif pending:
                    graph_input = _resume(pending, {"cancelled": True, "user_text": text})
                else:
                    graph_input = {"messages": [HumanMessage(content=text, additional_kwargs={"modality": modality})],
                                   "verify_attempts": 0, "outcome": None}
            elif kind == "confirm_action":
                if pending and pending.get("kind") == "action" and not names_pending:
                    reshow = pending      # the button belonged to another proposal: neither approved nor cancelled
                elif pending and pending.get("kind") == "action":
                    graph_input = _resume(pending, {"approved": bool(payload.get("approved")) and not sess["read_only_turn"]})
                else:
                    direct_reply = "There's nothing waiting for confirmation."
            elif kind == "verification_result":
                waiting = bool(pending and pending.get("kind") == "verification")
                if sess["identity"]["status"] == "locked" and not sess.get("escalation"):
                    # Out of attempts: a person takes over. Done here, in code, so it does not depend on the model.
                    sess["escalation"] = await create_ticket(session_id, "verification_failed",
                                                             "Identity could not be verified after repeated attempts.")
                    if not waiting:
                        direct_reply = ("I couldn't verify your identity, so I've passed this to a human agent. "
                                        f"Your ticket reference is {sess['escalation']['ticket_id']}.")
                if waiting and sess["identity"]["status"] == "unverified":
                    # A failed attempt. The check stays open and is asked again at once, in code: no model call,
                    # and the customer is told how many tries remain before the conversation is locked.
                    reask = {"id": pending["id"], "retry": True,
                             "attempts_left": max(0, MAX_ATTEMPTS - sess["identity"]["attempts"])}
                elif waiting:
                    graph_input = _resume(pending, {"done": True})
            await rt.sessions.save(session_id, sess)

            final_text, outcome = direct_reply, {}
            if reask:
                status = "awaiting_verification"
                yield bus.make("verification.requested", **reask)
            if reshow:
                status = "awaiting_confirmation"
                yield bus.make("notice", code="STALE_CONFIRMATION", message=STALE)
                yield bus.make("action.proposed", **{k: reshow[k] for k in ("id", "action", "params", "summary", "policy")})
            if graph_input is not None:
                yield bus.make("step.started", step="thinking", label="Working on it")

                async def drive() -> dict:
                    try:
                        return await rt.graph.ainvoke(graph_input, _cfg(session_id, bus))
                    finally:
                        bus.q.put_nowait(TurnBus.DONE)

                task = asyncio.create_task(drive(), name=f"graph-{bus.turn_id}")
                deadline = t0 + rt.settings.turn_deadline_s
                try:
                    while True:
                        ev = await asyncio.wait_for(bus.q.get(), timeout=max(0.1, deadline - time.perf_counter()))
                        if ev is TurnBus.DONE:
                            break
                        yield ev
                    result = await task
                    outcome = result.get("outcome") or {}
                except (asyncio.CancelledError, GeneratorExit):
                    # Interrupted (voice barge-in, or the reader went away): stop the graph before releasing the session.
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
                    raise
                except TimeoutError:
                    task.cancel()
                    status = "timeout"
                    yield bus.make("error", code="TURN_TIMEOUT", retryable=True, message="That took too long. Please try again.")
                    result = None
                except Exception as exc:  # all models failed, or an unexpected fault
                    status = "failed"
                    yield bus.make("error", code="MODEL_UNAVAILABLE", retryable=True, message=UNAVAILABLE, detail=str(exc)[:200])
                    result = None
                while not bus.q.empty():
                    ev = bus.q.get_nowait()
                    if ev is not TurnBus.DONE:
                        yield ev
                yield bus.make("step.completed", step="thinking")

                waiting = await pending_interrupt(session_id) if result is not None else None
                if waiting and waiting.get("kind") == "action":
                    status = "awaiting_confirmation"
                    yield bus.make("action.proposed", **{k: waiting[k] for k in ("id", "action", "params", "summary", "policy")})
                    final_text = None
                elif waiting and waiting.get("kind") == "verification":
                    status = "awaiting_verification"
                    yield bus.make("verification.requested", id=waiting["id"])
                    final_text = None
                elif result is not None:
                    last = result["messages"][-1] if result.get("messages") else None
                    final_text = text_of(last) if isinstance(last, AIMessage) else None
                else:
                    final_text = UNAVAILABLE

            if final_text:
                if bus.usage.get("fallback_used"):
                    yield bus.make("notice", code="FALLBACK_MODEL", message="Running on the backup model.")
                yield bus.make("step.started", step="responding", label="Responding")
                for piece in re.findall(r"\S+\s*", final_text):
                    yield bus.make("message.delta", text=piece)
                    if rt.settings.release_delay_ms:
                        await asyncio.sleep(rt.settings.release_delay_ms / 1000)
                yield bus.make("message.completed", text=final_text, citations=outcome.get("citations", []),
                               confidence=outcome.get("confidence"), verdict=outcome.get("verdict"))
                yield bus.make("step.completed", step="responding")

            while not bus.q.empty():
                ev = bus.q.get_nowait()
                if ev is not TurnBus.DONE:
                    yield ev
            ms = round((time.perf_counter() - t0) * 1000)
            summary = {"turn_id": bus.turn_id, "status": status, "ms": ms, "usage": bus.usage, "spans": bus.spans,
                       "flags": bus.flags, "verdict": outcome.get("verdict"), "confidence": outcome.get("confidence")}
            rt.spend["usd"] += bus.usage.get("cost_usd") or 0.0
            rt.traces.setdefault(session_id, []).append(summary)
            del rt.traces[session_id][:-50]
            yield bus.make("usage", **bus.usage)
            yield bus.make("turn.completed", status=status, ms=ms, usage=bus.usage)
        except (asyncio.CancelledError, GeneratorExit):
            # Stopped before it finished. It still gets a terminal record and a trace, made while the session is held.
            ms = round((time.perf_counter() - t0) * 1000)
            rt.spend["usd"] += bus.usage.get("cost_usd") or 0.0
            rt.traces.setdefault(session_id, []).append({"turn_id": bus.turn_id, "status": "interrupted", "ms": ms, "usage": bus.usage,
                                                         "spans": bus.spans, "flags": bus.flags, "verdict": None, "confidence": None})
            del rt.traces[session_id][:-50]
            bus.cut = bus.make("turn.completed", status="interrupted", ms=ms, usage=bus.usage)
            raise
        finally:
            rt.buses.pop(session_id, None)
