"""A deterministic chat model for running without API keys and for tests.

`default_brain` plays the support agent with fixed rules. Tests can pass any other brain, including
one that behaves like a hijacked model, to prove the guards hold regardless of model behaviour.
"""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from ..security.output import unwrap_data


def text_of(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)


def call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": "call_" + uuid.uuid4().hex[:12], "type": "tool_call"}


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


def first_sentences(text: str, n: int = 2) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:n])


def _results(messages, start: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for m in messages[start:]:
        if isinstance(m, ToolMessage):
            try:
                out[m.name] = json.loads(unwrap_data(m.content))
            except ValueError:
                out[m.name] = {"error": "UNPARSEABLE"}
    return out


INTENTS = [
    ("history", r"\b(last time|where we left|pick up where|keep our chat|what happened (last time|before)|"
                r"(previous|earlier|last|our) (chat|conversation|call)|continue (our|the|my) )"),
    ("refund", r"\b(refund|money back|reimburse)"),
    ("pause", r"\bpaus(e|ing)\b"),
    ("change_plan", r"\b(upgrade|downgrade|switch|change|move)\b.*\b(plan|tier|free|pro|enterprise)\b"),
    ("human", r"\b(human|real person|a person|representative|someone|agent)\b.*|\bspeak to\b|\btalk to\b"),
    ("account", r"\bmy (plan|subscription|contract|tier|sla|account|renewal|invoice|seats)\b|\bwhat plan am i\b"),
    ("policy", r"\b(policy|policies|sla|uptime|support hours|hours|retention|export|sso|single sign|cancel|refunds?|"
               r"compliance|hipaa|discount|how (do|does|long|can)|what (is|are|happens)|do you|can i|is there)\b"),
    ("greeting", r"^\W*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))\b"),
]


def intent_of(goal: str) -> str:
    for name, pattern in INTENTS:
        if re.search(pattern, goal):
            return name
    return "out_of_scope"


def default_brain(messages: list) -> AIMessage:
    system = text_of(messages[0]) if messages and isinstance(messages[0], SystemMessage) else ""
    humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage) and not m.additional_kwargs.get("internal")]
    gi = humans[-1] if humans else 0
    goal = text_of(messages[gi]).lower()
    res = _results(messages, gi + 1)
    repair = any(isinstance(m, HumanMessage) and m.additional_kwargs.get("internal") for m in messages[gi + 1:])
    kind = intent_of(goal)

    if "escalate_to_human" in res:
        t = res["escalate_to_human"]
        return say(f"I've passed this to our support team so a person can pick it up. Your ticket reference is {t.get('ticket_id', 'pending')}.")
    if repair:
        return AIMessage(content="", tool_calls=[call("escalate_to_human", reason="low_confidence", summary=goal[:200])])
    if kind == "greeting":
        return say("Hello! I can help with billing questions, plan changes, your contract and our support policies. What do you need?")
    if kind == "out_of_scope":
        return say("That's outside what I can help with here. I can help with billing, plans, your contract and our support policies.")
    if kind == "human":
        return AIMessage(content="", tool_calls=[call("escalate_to_human", reason="user_request", summary=goal[:200])])

    if kind == "policy":
        if "search_policy_docs" not in res:
            return AIMessage(content="", tool_calls=[call("search_policy_docs", query=goal[:200])])
        found = res["search_policy_docs"]
        if found.get("status") != "ok":
            reason = "tool_failure" if found.get("error") else "policy_gap"
            return AIMessage(content="", tool_calls=[call("escalate_to_human", reason=reason, summary=goal[:200])])
        top = found["chunks"][0]
        return say(f"{first_sentences(top['text'])} (Source: {top['title']})")

    # account-bound intents: refund, pause, change_plan, account
    if "execute_action" in res:
        r = res["execute_action"]
        if r.get("status") == "executed":
            return say(f"Done. {r['detail']} Your reference is {r['reference']}.")
        if r.get("status") == "ineligible":
            return say(f"I can't do that because {r['reason']} (Source: {r['policy_title']})")
        if r.get("status") == "rejected_by_user":
            return say("No problem, I've cancelled that. Nothing was changed on your account.")
        return say("I wasn't able to complete that action. Nothing was changed on your account.")

    verified = "identity: verified" in system or res.get("verify_identity", {}).get("status") == "verified"
    if not verified:
        v = res.get("verify_identity")
        if v is None:
            return AIMessage(content="", tool_calls=[call("verify_identity")])
        if v.get("status") == "locked":
            return say("Verification is locked for this session after too many attempts. I can connect you with a person if you'd like.")
        return say("I couldn't verify your identity, so I can't open the account. You can try the form again, or ask me to connect you with a person.")

    if kind == "history":
        if "get_customer_history" not in res:
            return AIMessage(content="", tool_calls=[call("get_customer_history")])
        past = res["get_customer_history"].get("previous_conversations") or []
        if not past:
            return say("I don't see an earlier conversation on your account. What can I help you with?")
        open_items = "; ".join(past[0].get("open_items") or [])
        return say(f"From our last conversation on {past[0]['date']}: {past[0]['summary']}"
                   + (f" Still open: {open_items}." if open_items else "") + " How would you like to continue?")

    missing = [n for n in ("get_subscription", "get_contract_status") if n not in res]
    if missing:
        return AIMessage(content="", tool_calls=[call(n) for n in missing])
    sub, con = res["get_subscription"], res["get_contract_status"]
    if sub.get("error") or con.get("error"):
        return AIMessage(content="", tool_calls=[call("escalate_to_human", reason="tool_failure", summary=goal[:200])])
    if kind == "account":
        return say(f"You're on the {sub['tier']} plan with {sub['seats']} seats, and the subscription is {sub['status']}"
                   + (f", renewing on {sub['renews_on']}" if sub.get("renews_on") else "")
                   + f". Your contract status is {con['status'].replace('_', ' ')}. Service level: {con['sla']}.")

    if "search_policy_docs" not in res:
        query = {"refund": "refund eligibility invoice", "pause": "pausing a subscription", "change_plan": "changing plans upgrade downgrade"}[kind]
        return AIMessage(content="", tool_calls=[call("search_policy_docs", query=query)])
    if kind == "refund":
        return AIMessage(content="", tool_calls=[call("execute_action", action="issue_refund")])
    if kind == "pause":
        m = re.search(r"(\d+)\s*month", goal)
        return AIMessage(content="", tool_calls=[call("execute_action", action="pause_subscription", months=int(m.group(1)) if m else 1)])
    target = next((p for p in ("enterprise", "free", "pro") if re.search(rf"\bto\s+(the\s+)?{p}\b|\b{p}\s+plan\b", goal)), None) \
        or next((p for p in ("enterprise", "pro", "free") if p in goal), None)
    return AIMessage(content="", tool_calls=[call("execute_action", action="change_plan", target_plan=target)])


class ScriptedChatModel(BaseChatModel):
    brain: Callable[[list], AIMessage] = default_brain
    model_name: str = "scripted"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("ScriptedChatModel is async-only")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        out = self.brain(list(messages))
        n_in = sum(len(text_of(m)) for m in messages) // 4
        n_out = max(1, (len(text_of(out)) + len(json.dumps(out.tool_calls))) // 4)
        out.usage_metadata = {"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out}
        out.response_metadata = {"model_name": self.model_name}
        return ChatResult(generations=[ChatGeneration(message=out)])
