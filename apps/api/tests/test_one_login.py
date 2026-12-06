"""An answer counts only for the proposal it names, and a customer has one verified conversation at a time."""
import asyncio

import httpx
from conftest import RIGHT_CODE, Convo
from sqlalchemy import delete, select

from app.agent.runner import SUPERSEDED
from app.config import Settings
from app.db import ActionLog, ActiveSession
from app.identity import send_code, verify_credentials
from app.main import create_app
from app.runtime import rt

AVA = ("ava@northwind.test", RIGHT_CODE)
PAUSE = "pause my subscription for 2 months"


async def log_in(session_id: str, email: str = AVA[0]) -> str:
    return await verify_credentials(session_id, email, await send_code(session_id, email) or "")


async def status(session_id: str) -> str:
    return (await rt.sessions.get(session_id))["identity"]["status"]


async def actions() -> int:
    async with rt.maker() as db:
        return len((await db.execute(select(ActionLog))).scalars().all())


async def test_confirmation_for_another_proposal_changes_nothing(convo):
    await convo.send(PAUSE)
    await convo.verify(*AVA)
    shown = convo.one("action.proposed")["id"]
    for answer in ({"approved": True, "proposal_id": "call_from_an_older_card"}, {"approved": True}, {"approved": False, "proposal_id": "x"}):
        await convo.send({"type": "confirm_action", **answer})
        assert not convo.one("action.executed") and not convo.one("action.rejected")       # neither approved nor cancelled
        assert convo.one("notice")["code"] == "STALE_CONFIRMATION"
        assert convo.one("action.proposed")["id"] == shown                                 # shown what is really waiting
        assert convo.one("turn.completed")["status"] == "awaiting_confirmation"
    assert await actions() == 0
    await convo.confirm()
    assert convo.one("action.executed") and await actions() == 1


async def test_second_login_ends_the_first_conversation(runtime):
    first, second = Convo(await runtime.sessions.create()), Convo(await runtime.sessions.create())
    await first.send(PAUSE)
    await first.verify(*AVA)
    shown = first.one("action.proposed")["id"]

    assert await log_in(second.sid) == "verified"
    assert await status(first.sid) == "unverified" and await status(second.sid) == "verified"
    old = await rt.sessions.get(first.sid)
    assert old["identity"]["customer_id"] is None and old["subscription"] is None           # nothing about the account is kept

    # the first conversation is told once, in code, and what it sent is not acted on
    await first.send({"type": "confirm_action", "approved": True, "proposal_id": shown})
    assert first.reply == SUPERSEDED and "session.superseded" in first.types()
    assert not first.one("action.executed") and first.one("usage")["model_calls"] == 0
    # even a confirmation that names the old proposal correctly cannot run it: the conversation is not verified
    await first.send({"type": "confirm_action", "approved": True, "proposal_id": shown})
    assert not first.one("action.executed") and await actions() == 0

    # the new conversation works, and sees what the customer did before
    await second.send(PAUSE)
    await second.confirm()
    assert second.one("action.executed") and await actions() == 1

    # verifying in the first one again takes the account back
    assert await log_in(first.sid) == "verified"
    assert await status(second.sid) == "unverified"
    await second.send("what plan am I on?")
    assert second.reply == SUPERSEDED


async def test_signed_out_conversation_shows_no_card_to_confirm(runtime):
    first, second = Convo(await runtime.sessions.create()), await runtime.sessions.create()
    await first.send(PAUSE)
    await first.verify(*AVA)
    app = create_app(Settings(llm_mode="scripted"), manage_runtime=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver", cookies={"loopp_session": first.sid}) as http:
        assert (await http.get(f"/api/sessions/{first.sid}")).json()["pending"]["kind"] == "action"
        await log_in(second)
        snap = (await http.get(f"/api/sessions/{first.sid}")).json()
        assert snap["pending"] is None and snap["identity"] == "unverified"


async def test_two_logins_at_once_leave_one_verified_conversation(runtime):
    a, b = await runtime.sessions.create(), await runtime.sessions.create()
    assert await asyncio.gather(log_in(a), log_in(b)) == ["verified", "verified"]
    assert sorted([await status(a), await status(b)]) == ["unverified", "verified"]
    async with rt.maker() as db:
        live = [row.session_id for row in (await db.execute(select(ActiveSession))).scalars().all()]
    assert len(live) == 1 and live[0] in (a, b) and await status(live[0]) == "verified"


async def test_take_over_waits_for_a_turn_in_progress(runtime):
    first, second = Convo(await runtime.sessions.create()), await runtime.sessions.create()
    await log_in(first.sid)
    rt.settings.release_delay_ms = 15                    # the first conversation is in the middle of answering
    turn = asyncio.create_task(first.send("what plan am I on?"))
    await asyncio.sleep(0.05)
    assert rt.lock(first.sid).locked()
    await log_in(second)
    assert turn.done()                                   # the login returned only after that turn had finished
    assert first.one("turn.completed")["status"] == "completed" and "pro plan" in first.reply
    assert await status(first.sid) == "unverified"


async def test_conversations_verified_before_the_rule_sort_themselves_out(runtime):
    a, b = Convo(await runtime.sessions.create()), Convo(await runtime.sessions.create())
    await log_in(a.sid)
    customer = (await rt.sessions.get(a.sid))["identity"]["customer_id"]
    for c in (a, b):                                     # two verified conversations and no record of which is live
        sess = await rt.sessions.get(c.sid)
        sess["identity"].update(status="verified", customer_id=customer, email=AVA[0])
        await rt.sessions.save(c.sid, sess)
    async with rt.maker() as db:
        await db.execute(delete(ActiveSession))
        await db.commit()
    await a.send("what plan am I on?")
    assert "pro plan" in a.reply                         # the first to take a turn stays
    await b.send("what plan am I on?")
    assert b.reply == SUPERSEDED and await status(b.sid) == "unverified"
