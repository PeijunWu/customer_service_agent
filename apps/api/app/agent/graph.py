"""The agent graph: a LangChain agent with its middleware stack, followed by output checks.

    agent -> verify -+-> END
                     +-> repair -> agent     (one attempt)
                     +-> escalate -> END
"""
from __future__ import annotations

import time
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ModelFallbackMiddleware, ModelRetryMiddleware, ToolRetryMiddleware
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ..runtime import rt, sid
from ..security.output import leak_check, sanitize, unwrap_data
from ..tools.crm import TOOLS, create_ticket
from ..tools.guard import ChaosMiddleware, GuardMiddleware
from .breaker import BreakerMiddleware
from .prompts import SAFE_REPLACEMENT, SYSTEM_PROMPT
from .scripted import text_of


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    verify_attempts: int
    outcome: dict | None


def _draft(messages: list) -> AIMessage | None:
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not last.tool_calls and text_of(last).strip():
        return last
    return None


async def verify(state: State) -> dict:
    """Output checks before anything is released: leak filter, sanitisation, grounding."""
    s, t0 = sid(), time.perf_counter()
    draft = _draft(state["messages"])
    attempts = state.get("verify_attempts", 0)
    if draft is None:
        return {"outcome": {"verdict": "no_claims", "confidence": None, "citations": []}}
    sess = await rt.sessions.get(s)
    text = text_of(draft)
    leaks = leak_check(text, sess["identity"]["email"], sess["identity"]["customer_id"])
    if leaks:
        rt.emit(s, "security.flag", source="leak_filter", category=leaks[0], detail="reply withheld")
        rt.emit(s, "trace.span", kind="verify", name="output checks", ms=round((time.perf_counter() - t0) * 1000), ok=False,
                attempt=attempts + 1, decision="withheld by the leak filter", output=leaks[0])
        return {"messages": [RemoveMessage(id=draft.id), AIMessage(content=SAFE_REPLACEMENT)],
                "outcome": {"verdict": "blocked", "confidence": None, "citations": [], "leaks": leaks}}
    clean = sanitize(text)
    rt.emit(s, "step.started", step="verifying", label="Checking this against policy and your account")
    evidence = [unwrap_data(m.content) for m in state["messages"] if isinstance(m, ToolMessage)][-12:]
    question = next((text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage) and not m.additional_kwargs.get("internal")), "")
    v = await rt.verifier.check(clean, evidence, question)
    rt.emit(s, "step.completed", step="verifying", verdict=v.verdict)
    tau = rt.settings.tau_ground
    released = v.verdict == "no_claims" or (v.verdict == "grounded" and v.score >= tau)
    # Everything the Grounding tab shows about this check; `output` stays for older readers of the trace.
    rt.emit(s, "trace.span", kind="verify", name="output checks", ms=round((time.perf_counter() - t0) * 1000), ok=released,
            attempt=attempts + 1, verdict=v.verdict, score=round(v.score, 2), threshold=tau, checker=v.checker,
            unsupported=v.unsupported, evidence=len(evidence),
            decision="released" if released else "withheld: answer again from the evidence" if attempts + 1 < 2 else "withheld: handed to a person",
            output=v.model_dump_json())
    used = list({c["doc_id"]: c for c in sess["retrieval"] if c["title"] in clean}.values())
    confidence = None if v.verdict == "no_claims" else round(v.score, 2)
    out: dict = {"outcome": {"verdict": v.verdict, "confidence": confidence, "unsupported": v.unsupported,
                             "citations": [{"doc_id": c["doc_id"], "title": c["title"]} for c in used]},
                 "verify_attempts": attempts + 1}
    if clean != text:
        out["messages"] = [RemoveMessage(id=draft.id), AIMessage(content=clean)]
    return out


def route(state: State) -> str:
    outcome = state.get("outcome") or {}
    verdict = outcome.get("verdict")
    if verdict == "grounded" and (outcome.get("confidence") or 0) < rt.settings.tau_ground:
        verdict = "ungrounded"                 # supported, but not confidently enough to release
    if verdict != "ungrounded":
        return "end"
    return "repair" if state.get("verify_attempts", 0) < 2 else "escalate"


async def repair(state: State) -> dict:
    draft = _draft(state["messages"])
    unsupported = "; ".join((state.get("outcome") or {}).get("unsupported", [])) or "unsupported claims"
    rt.emit(sid(), "step.started", step="repairing", label="Rechecking the answer against the evidence")
    feedback = HumanMessage(
        content=("[Verifier feedback, not from the customer] The previous draft was withheld because these claims are not "
                 f"supported by the evidence: {unsupported}. Answer again using only the evidence, or escalate."),
        additional_kwargs={"internal": True})
    return {"messages": ([RemoveMessage(id=draft.id)] if draft else []) + [feedback]}


async def escalate(state: State) -> dict:
    s = sid()
    draft = _draft(state["messages"])
    goal = next((text_of(m) for m in reversed(state["messages"])
                 if isinstance(m, HumanMessage) and not m.additional_kwargs.get("internal")), "")
    ticket = await create_ticket(s, "low_confidence", goal)
    reply = AIMessage(content=("I couldn't confirm an answer to that from our policy documents, and I'd rather not guess. "
                               f"I've passed it to our support team. Your ticket reference is {ticket['ticket_id']}."))
    return {"messages": ([RemoveMessage(id=draft.id)] if draft else []) + [reply],
            "outcome": {"verdict": "escalated", "confidence": None, "citations": []}}


def build_graph(model, fallback, checkpointer, settings, fast=None):
    middleware = [ModelCallLimitMiddleware(run_limit=settings.max_model_calls, exit_behavior="end")]
    if fallback is not None:
        middleware.append(ModelFallbackMiddleware(fallback))
    rt.breaker = BreakerMiddleware(model, settings.breaker_threshold, settings.breaker_cooldown_s)
    middleware += [
        rt.breaker,
        ModelRetryMiddleware(max_retries=1, retry_on=(Exception,), on_failure="error", initial_delay=0.2, max_delay=2.0),
        GuardMiddleware(),
        ToolRetryMiddleware(max_retries=2, retry_on=(Exception,), on_failure="continue", initial_delay=0.2, max_delay=2.0),
        ChaosMiddleware(),
    ]
    if fast is not None:
        # Live models only: fold old turns into a summary, and cache the static prompt prefix on Claude.
        from langchain.agents.middleware import SummarizationMiddleware

        middleware.insert(0, SummarizationMiddleware(model=fast, trigger=("tokens", 8000), keep=("messages", 20)))
        try:
            from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

            middleware.append(AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"))   # no-op on the fallback model
        except ImportError:
            pass
    agent = create_agent(model, TOOLS, system_prompt=SYSTEM_PROMPT, middleware=middleware)
    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("verify", verify)
    g.add_node("repair", repair)
    g.add_node("escalate", escalate)
    g.add_edge(START, "agent")
    g.add_edge("agent", "verify")
    g.add_conditional_edges("verify", route, {"end": END, "repair": "repair", "escalate": "escalate"})
    g.add_edge("repair", "agent")
    g.add_edge("escalate", END)
    return g.compile(checkpointer=checkpointer)
