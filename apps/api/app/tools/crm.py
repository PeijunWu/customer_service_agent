"""Mock CRM tools. None of them accepts a customer identifier: it comes from the session."""
from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from langchain_core.tools import InjectedToolCallId, tool
from sqlalchemy import select

from ..db import ActionLog, Contract, Subscription, Ticket, now
from ..runtime import rt, sid
from ..security.output import redact

RANK = {"free": 0, "pro": 1, "enterprise": 2}
REFUND_WINDOW = {"pro": 30, "enterprise": 60}
POLICY_TITLES = {"refunds-pro": "Refund policy (Pro)", "refunds-enterprise": "Refund policy (Enterprise)",
                 "refunds-free": "Refund policy (Free)", "plan-changes": "Changing plans",
                 "pausing": "Pausing a subscription"}


def _aware(dt: datetime | None) -> datetime | None:
    return dt.replace(tzinfo=UTC) if dt and dt.tzinfo is None else dt


def _day(dt: datetime | None) -> str | None:
    dt = _aware(dt)
    return dt.date().isoformat() if dt else None


class NotVerified(Exception):
    pass


async def _customer_id() -> str:
    sess = await rt.sessions.get(sid())
    if sess["identity"]["status"] != "verified" or not sess["identity"]["customer_id"]:
        raise NotVerified
    return sess["identity"]["customer_id"]


def _fail(detail: str) -> str:
    return json.dumps({"error": "PRECONDITION_FAILED", "detail": detail})


async def load_account(customer_id: str) -> tuple[Subscription, Contract]:
    """The account as it stands now: the stored records with the actions already taken applied on top, so a paused
    subscription reads as paused and an upgraded plan as the new plan. The stored rows are never edited (the demo
    data is reloaded on every start), which also means a restart does not undo what a customer did."""
    async with rt.maker() as db:
        sub, con = await db.get(Subscription, customer_id), await db.get(Contract, customer_id)
        done = (await db.execute(select(ActionLog).where(ActionLog.customer_id == customer_id)
                                 .order_by(ActionLog.created_at))).scalars().all()
    sub.paused_until, sub.pending_plan, sub.invoice_refunded = None, None, False       # read-side only, never saved
    for a in done:
        if a.action == "change_plan" and a.params.get("effective") == "immediate":
            sub.tier, sub.pending_plan = a.params["to"], None
        elif a.action == "change_plan":
            sub.pending_plan = a.params.get("to")
        elif a.action == "pause_subscription":
            until = _aware(a.created_at) + timedelta(days=30 * int(a.params.get("months") or 1))
            if now() < until:
                sub.status, sub.paused_until = "paused", until
        elif a.action == "issue_refund" and a.params.get("invoice_date") == _day(_aware(sub.last_invoice_at)):
            sub.invoice_refunded = True
    return sub, con


async def check_action(customer_id: str, action: str, target_plan: str | None, months: int | None) -> dict:
    """Eligibility, computed in code from records. The model's reading of policy is never trusted for this."""
    sub, con = await load_account(customer_id)

    def no(reason: str, policy: str) -> dict:
        return {"eligible": False, "action": action, "reason": reason, "policy": policy,
                "policy_title": POLICY_TITLES[policy]}

    def yes(params: dict, summary: str, policy: str) -> dict:
        return {"eligible": True, "action": action, "params": params, "summary": summary, "policy": policy}

    if action == "issue_refund":
        if sub.tier == "free":
            return no("the Free plan has no charges to refund.", "refunds-free")
        policy = f"refunds-{sub.tier}"
        if con.status != "active":
            return no(f"the contract is {con.status.replace('_', ' ')}, and refunds need an active contract.", policy)
        invoice_at = _aware(sub.last_invoice_at)
        age, window = (now() - invoice_at).days, REFUND_WINDOW[sub.tier]
        if age > window:
            return no(f"the last invoice is {age} days old and the refund window is {window} days.", policy)
        async with rt.maker() as db:
            prior = (await db.execute(select(ActionLog).where(ActionLog.customer_id == customer_id,
                                                              ActionLog.action == "issue_refund"))).scalars().all()
        if any(p.params.get("invoice_date") == _day(invoice_at) for p in prior):
            return no("that invoice has already been refunded.", policy)
        amount = round(sub.last_invoice_amount, 2)
        return yes({"amount": amount, "invoice_date": _day(invoice_at)},
                   f"Refund ${amount:,.2f} for the invoice dated {_day(invoice_at)} to the original payment method.", policy)

    if action == "change_plan":
        if target_plan not in RANK:
            return no("a target plan is needed (free, pro or enterprise).", "plan-changes")
        if target_plan == sub.tier:
            return no(f"the account is already on the {sub.tier} plan.", "plan-changes")
        if con.status == "past_due":
            return no("the contract is past due, and plans cannot be changed until the balance is settled.", "plan-changes")
        upgrade = RANK[target_plan] > RANK[sub.tier]
        when = "immediately, with the difference prorated" if upgrade else f"at the next renewal on {_day(sub.renews_at) or 'the renewal date'}"
        return yes({"from": sub.tier, "to": target_plan, "effective": "immediate" if upgrade else "at_renewal"},
                   f"Change the plan from {sub.tier} to {target_plan}, effective {when}.", "plan-changes")

    if action == "pause_subscription":
        if sub.tier != "pro":
            return no(f"only Pro subscriptions can be paused, and this account is on {sub.tier}.", "pausing")
        if sub.status != "active":
            return no(f"the subscription is {sub.status}" + (f" until {_day(sub.paused_until)}." if sub.paused_until else "."), "pausing")
        months = months or 1
        if not 1 <= months <= 3:
            return no("a pause must be between 1 and 3 months.", "pausing")
        return yes({"months": months}, f"Pause the subscription for {months} month{'s' if months > 1 else ''}; billing stops during the pause.", "pausing")

    return {"eligible": False, "action": action, "reason": "unknown action.", "policy": "plan-changes",
            "policy_title": POLICY_TITLES["plan-changes"]}


@tool
async def verify_identity() -> str:
    """Start identity verification. The customer completes a secure step outside this conversation (a form on
    screen, or spoken to the phone system in a voice call); you never see or ask for their email or code.
    Returns only the outcome."""
    sess = await rt.sessions.get(sid())
    status = sess["identity"]["status"]
    if status == "locked":            # out of attempts: a person takes over, the agent does not keep trying
        ticket = sess.get("escalation") or await create_ticket(sid(), "verification_failed", "Identity could not be verified after repeated attempts.")
        return json.dumps({"status": "locked", "handed_to_human": ticket["ticket_id"]})
    return json.dumps({"status": status})


@tool
async def get_subscription() -> str:
    """Subscription details (plan, seats, status, renewal, last invoice) of the verified customer."""
    try:
        cid = await _customer_id()
    except NotVerified:
        return _fail("identity not verified")
    sub, _ = await load_account(cid)
    data = {"tier": sub.tier, "seats": sub.seats, "status": sub.status, "renews_on": _day(sub.renews_at),
            "last_invoice": {"amount": round(sub.last_invoice_amount, 2), "amount_display": f"${sub.last_invoice_amount:,.2f}",
                             "date": _day(sub.last_invoice_at), "refunded": sub.invoice_refunded}}
    if sub.paused_until:
        data["paused_until"] = _day(sub.paused_until)
    if sub.pending_plan:
        data["plan_change_at_renewal"] = sub.pending_plan
    await rt.sessions.patch(sid(), subscription=data)
    return json.dumps(data)


@tool
async def get_contract_status() -> str:
    """Contract status, term end and service level of the verified customer."""
    try:
        cid = await _customer_id()
    except NotVerified:
        return _fail("identity not verified")
    _, con = await load_account(cid)
    data = {"status": con.status, "term_end": _day(con.term_end), "sla": con.sla}
    await rt.sessions.patch(sid(), contract=data)
    return json.dumps(data)


@tool
async def get_customer_history() -> str:
    """Notes from the verified customer's earlier conversations, their recent account actions and tickets. Use it
    when they refer to an earlier conversation or want to continue something. Background data about this customer."""
    from .. import history

    try:
        cid = await _customer_id()
    except NotVerified:
        return _fail("identity not verified")
    return json.dumps(await history.customer_history(cid, sid()))


@tool
async def search_policy_docs(query: str) -> str:
    """Search support policy. Results are limited to documents that apply to the customer's plan."""
    sess = await rt.sessions.get(sid())
    tier = (sess.get("subscription") or {}).get("tier")
    if tier is None and sess["identity"]["status"] == "verified":
        tier = (await load_account(sess["identity"]["customer_id"]))[0].tier      # from records, not from the model
    t0 = time.perf_counter()
    result = await rt.index.asearch(query[:300], tier)
    # For the inspector's Grounding tab: what was considered and what cleared the threshold. Not shown to the model.
    rt.emit(sid(), "trace.span", kind="retrieval", name="policy search", ms=round((time.perf_counter() - t0) * 1000),
            ok=result["status"] == "ok", query=redact(query[:300]), plan=tier or "not known (not verified)",
            threshold=getattr(rt.index, "tau", rt.settings.tau_retrieve), embedder=rt.index.embedder.name,
            status=result["status"], candidates=result.pop("candidates", []))
    if result["status"] == "ok":
        seen = {c["id"] for c in sess["retrieval"]}
        sess["retrieval"] += [{k: c[k] for k in ("id", "doc_id", "title", "score")} for c in result["chunks"] if c["id"] not in seen]
        await rt.sessions.save(sid(), sess)
    return json.dumps(result)


@tool
async def execute_action(
    action: Literal["issue_refund", "change_plan", "pause_subscription"],
    tool_call_id: Annotated[str, InjectedToolCallId],
    target_plan: Literal["free", "pro", "enterprise"] | None = None,
    months: int | None = None,
) -> str:
    """Perform an account action for the verified customer. Amounts and dates are taken from the account
    records, not from you. The customer is asked to confirm before anything runs."""
    session_id = sid()
    try:
        cid = await _customer_id()
    except NotVerified:
        return _fail("identity not verified")
    if (session_id, tool_call_id) not in rt.approvals:
        return _fail("no approval recorded for this action")
    rt.approvals.discard((session_id, tool_call_id))
    check = await check_action(cid, action, target_plan, months)
    if not check["eligible"]:
        return json.dumps({"status": "ineligible", **{k: check[k] for k in ("reason", "policy", "policy_title")}})
    key = f"{session_id}:{tool_call_id}"
    async with rt.maker() as db:
        existing = await db.get(ActionLog, key)
        if existing:
            return json.dumps(existing.result)
        result = {"status": "executed", "action": action, "detail": check["summary"],
                  "reference": "ACT-" + uuid.uuid4().hex[:8].upper(), **check["params"]}
        db.add(ActionLog(idempotency_key=key, customer_id=cid, session_id=session_id, action=action,
                         params=check["params"], result=result))
        await db.commit()
    return json.dumps(result)


async def create_ticket(session_id: str, reason: str, summary: str) -> dict:
    sess = await rt.sessions.get(session_id)
    ticket = {"ticket_id": "TKT-" + uuid.uuid4().hex[:8].upper(), "reason": reason}
    async with rt.maker() as db:
        db.add(Ticket(id=ticket["ticket_id"], session_id=session_id, customer_id=sess["identity"]["customer_id"],
                      reason=reason, summary=summary[:1000]))
        await db.commit()
    await rt.sessions.patch(session_id, escalation=ticket)
    rt.emit(session_id, "escalation.created", **ticket)
    return ticket


@tool
async def escalate_to_human(
    reason: Literal["low_confidence", "out_of_scope", "policy_gap", "tool_failure", "user_request"],
    summary: str,
) -> str:
    """Hand the conversation to a human agent. Use when policy does not cover the question, a lookup keeps
    failing, or the customer asks for a person."""
    ticket = await create_ticket(sid(), reason, summary)
    return json.dumps({"status": "escalated", **ticket})


TOOLS = [verify_identity, get_subscription, get_contract_status, get_customer_history, search_policy_docs, execute_action, escalate_to_human]
