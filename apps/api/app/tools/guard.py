"""Tool guards: the layer that carries the security guarantees.

`GuardMiddleware` decides which tools the model is offered, re-checks every call it makes,
raises the confirmation and verification interrupts, and emits tool progress events.
A model that misbehaves gets structured refusals; it cannot reach data or actions it is not entitled to.
"""
from __future__ import annotations

import asyncio
import json
import time

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.types import interrupt

from ..agent.prompts import VOICE_STYLE
from ..runtime import rt, sid
from ..security.output import redact, wrap_data
from .crm import check_action

PUBLIC = {"verify_identity", "search_policy_docs", "escalate_to_human"}
ACCOUNT = {"get_subscription", "get_contract_status", "get_customer_history"}


def allowed_tools(sess: dict) -> set[str]:
    if sess["locked"]:
        return {"escalate_to_human"}
    names = set(PUBLIC)
    status = sess["identity"]["status"]
    if status == "verified":
        names |= ACCOUNT
        if not sess["read_only_turn"]:
            names.add("execute_action")
    if status == "locked":
        names.discard("verify_identity")
    return names


def _ask(payload: dict) -> dict:
    """Interrupt until an answer addressed to this exact tool call arrives. A stale or misdirected
    resume value is never accepted as consent."""
    for _ in range(3):
        answer = interrupt(payload)
        if isinstance(answer, dict) and answer.get("for") == payload["id"]:
            return answer
    return {}


def _name(t) -> str | None:
    return t.get("name") if isinstance(t, dict) else getattr(t, "name", None)


def _text(content) -> str:
    return content if isinstance(content, str) else json.dumps(content)


class GuardMiddleware(AgentMiddleware):
    async def awrap_model_call(self, request, handler):
        sess = await rt.sessions.get(sid())
        names = allowed_tools(sess)
        tier = (sess.get("subscription") or {}).get("tier") or "unknown"
        voice = VOICE_STYLE if sess.get("modality") == "voice" else ""
        status = (f"{voice}\n\n<session_status>\nidentity: {sess['identity']['status']}\nplan: {tier}\n"
                  f"read_only_turn: {str(sess['read_only_turn']).lower()}\n</session_status>")
        base = request.system_message.content if request.system_message else ""
        return await handler(request.override(
            tools=[t for t in request.tools if _name(t) in names],
            system_message=SystemMessage(content=_text(base) + status)))

    async def awrap_tool_call(self, request, handler):
        tc = request.tool_call
        name, tcid, args = tc["name"], tc["id"], tc.get("args") or {}
        s = sid()
        bus = rt.buses.get(s)
        nonce = bus.turn_id[:8] if bus else "0"
        t0 = time.perf_counter()
        if bus and tcid not in bus.seen_tool_calls:
            bus.seen_tool_calls.add(tcid)
            rt.emit(s, "tool.started", id=tcid, name=name, args=json.loads(redact(json.dumps(args))))

        def finish(payload: dict | str, *, ok: bool, event: str | None = None) -> ToolMessage:
            text = payload if isinstance(payload, str) else json.dumps(payload)
            ms = round((time.perf_counter() - t0) * 1000)
            shown = redact(text)[:600]
            rt.emit(s, event or ("tool.completed" if ok else "tool.failed"), id=tcid, name=name, ms=ms, result=shown)
            rt.emit(s, "trace.span", kind="tool", name=name, ms=ms, ok=ok, input=redact(json.dumps(args)), output=shown)
            return ToolMessage(content=wrap_data(f"tool:{name}", text, nonce), tool_call_id=tcid, name=name,
                               status="success" if ok else "error")

        sess = await rt.sessions.get(s)
        if name not in allowed_tools(sess):
            detail = "identity not verified" if name in ACCOUNT | {"execute_action"} and sess["identity"]["status"] != "verified" \
                else "this tool is not available in the current session state"
            rt.emit(s, "security.flag", source="tool_guard", category="denied_tool_call", tool=name, detail=detail)
            return finish({"error": "PRECONDITION_FAILED", "detail": detail}, ok=False)

        extra: dict = {}
        if name == "verify_identity" and sess["identity"]["status"] == "unverified":
            answer = _ask({"kind": "verification", "id": tcid})
            if isinstance(answer, dict) and answer.get("user_text"):
                extra["customer_said_instead"] = answer["user_text"]

        if name == "execute_action":
            check = await check_action(sess["identity"]["customer_id"], args.get("action"), args.get("target_plan"), args.get("months"))
            if not check["eligible"]:
                return finish({"status": "ineligible", **{k: check[k] for k in ("reason", "policy", "policy_title")}}, ok=True)
            decision = _ask({"kind": "action", "id": tcid, "action": check["action"], "params": check["params"],
                                  "summary": check["summary"], "policy": check["policy"]})
            if not (isinstance(decision, dict) and decision.get("approved") is True):
                rt.emit(s, "action.rejected", id=tcid, action=check["action"])
                out = {"status": "rejected_by_user"}
                if isinstance(decision, dict) and decision.get("user_text"):
                    out["customer_said_instead"] = decision["user_text"]
                return finish(out, ok=True)
            rt.approvals.add((s, tcid))
            rt.critical.add(s)      # an action in flight is never cancelled by an interruption

        try:
            msg = await asyncio.wait_for(asyncio.shield(handler(request)) if s in rt.critical else handler(request),
                                         timeout=rt.settings.tool_timeout_s)
        except TimeoutError:
            rt.critical.discard(s)
            return finish({"error": "TOOL_TIMEOUT", "detail": f"{name} did not respond in time"}, ok=False)
        rt.critical.discard(s)
        text = _text(msg.content)
        ok = getattr(msg, "status", "success") != "error" and '"error"' not in text[:12]
        if extra:
            try:
                text = json.dumps({**json.loads(text), **extra})
            except ValueError:
                pass
        if name == "execute_action" and ok and '"executed"' in text:
            rt.emit(s, "action.executed", id=tcid, result=json.loads(text))
        return finish(text, ok=ok)


class ChaosMiddleware(AgentMiddleware):
    """Failure injection for demos and resilience tests. Sits inside the retry middleware."""

    async def awrap_model_call(self, request, handler):
        # Fails calls to the primary model, whichever model that is (scripted or live). Done here and not inside a
        # model class, so the retry, the breaker and the switch to the backup model are exercised for real.
        if request.model is getattr(rt.breaker, "primary", None):
            s = sid()
            sess = await rt.sessions.get(s)
            if sess["chaos"].get("llm_fail_next", 0) > 0:
                sess["chaos"]["llm_fail_next"] -= 1
                await rt.sessions.save(s, sess)
                rt.emit(s, "trace.span", kind="llm", name="primary model", role="agent", ms=0, ok=False,
                        output="simulated upstream error (429 rate limited)")
                raise RuntimeError("simulated upstream error (429 rate limited)")
        return await handler(request)

    async def awrap_tool_call(self, request, handler):
        s, name = sid(), request.tool_call["name"]
        sess = await rt.sessions.get(s)
        cfg = sess["chaos"]["tools"].get(name) or {}
        if cfg.get("latency_ms"):
            await asyncio.sleep(cfg["latency_ms"] / 1000)
        if cfg.get("fail_next", 0) > 0:
            cfg["fail_next"] -= 1
            sess["chaos"]["tools"][name] = cfg
            await rt.sessions.save(s, sess)
            rt.emit(s, "tool.retrying", id=request.tool_call["id"], name=name, error="simulated tool failure")
            raise RuntimeError("simulated tool failure")
        return await handler(request)
