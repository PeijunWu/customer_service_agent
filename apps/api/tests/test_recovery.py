"""Recovery after a lost connection: a real server on a real socket, and a client that goes away mid-turn."""
import asyncio
import contextlib
import json
import socket
import uuid

import httpx
import uvicorn
from sqlalchemy import select

from app.agent.runner import run_turn
from app.config import Settings
from app.db import EventRow, TurnRow
from app.main import create_app
from app.runtime import rt

QUESTION = "What are your support hours?"


@contextlib.asynccontextmanager
async def serving(app, port: int):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        server.should_exit = True
        await task


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def frames(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


async def test_turn_survives_a_client_that_disconnects_mid_turn(runtime):
    port, rid = free_port(), uuid.uuid4().hex
    base = f"http://127.0.0.1:{port}"
    rt.settings.release_delay_ms = 40          # the reply is released word by word, so the client leaves while the turn runs
    app = create_app(Settings(llm_mode="scripted", allowed_hosts=f"127.0.0.1:{port}"), manage_runtime=False)
    async with serving(app, port), httpx.AsyncClient(base_url=base) as http:
        sid = (await http.post("/api/sessions")).json()["session_id"]
        body = {"text": QUESTION, "request_id": rid}

        seen: list[dict] = []
        leaver = httpx.AsyncClient(base_url=base, cookies=dict(http.cookies))
        async with leaver.stream("POST", f"/api/sessions/{sid}/turns", json=body) as response:
            assert "no-transform" in response.headers["cache-control"]      # or a compressing proxy holds the events back
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    seen.append(json.loads(line[6:]))
                    if seen[-1]["type"] == "message.delta":
                        break
        await leaver.aclose()                   # the socket is gone; the server is still releasing the reply
        assert seen[0]["data"]["request_id"] == rid
        assert not any(e["type"] == "turn.completed" for e in seen)

        # the turn finished anyway, and the request id finds it: same events as far as the client got, then the rest
        got = (await http.get(f"/api/sessions/{sid}/requests/{rid}")).json()
        assert got["known"] and got["status"] == "completed"
        assert [e["seq"] for e in got["events"]][:len(seen)] == [e["seq"] for e in seen]
        assert got["events"][-1]["type"] == "turn.completed"
        reply = next(e["data"]["text"] for e in got["events"] if e["type"] == "message.completed")
        assert "Monday to Friday" in reply
        assert (await http.get(f"/api/sessions/{sid}")).json()["messages"][-1]["text"] == reply

        # sending the same request again returns that turn; it does not run a second one
        again = frames((await http.post(f"/api/sessions/{sid}/turns", json=body)).text)
        assert [e["seq"] for e in again] == [e["seq"] for e in got["events"]]
        assert len((await http.get(f"/api/sessions/{sid}/traces")).json()["turns"]) == 1
        assert len([m for m in (await http.get(f"/api/sessions/{sid}")).json()["messages"] if m["role"] == "user"]) == 1

        # a request the server never received is reported as unknown, so the client knows a retry is safe
        unknown = (await http.get(f"/api/sessions/{sid}/requests/{uuid.uuid4().hex}")).json()
        assert unknown == {"known": False, "status": None, "events": []}


async def test_two_copies_of_one_request_run_one_turn(runtime):
    app = create_app(Settings(llm_mode="scripted"), manage_runtime=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
        sid = (await http.post("/api/sessions")).json()["session_id"]
        body = {"text": QUESTION, "request_id": uuid.uuid4().hex}
        first, second = await asyncio.gather(*(http.post(f"/api/sessions/{sid}/turns", json=body) for _ in range(2)))
        assert [e["seq"] for e in frames(first.text)] == [e["seq"] for e in frames(second.text)]
        assert len((await http.get(f"/api/sessions/{sid}/traces")).json()["turns"]) == 1
        assert (await http.post(f"/api/sessions/{sid}/turns", json={"text": "hi", "request_id": "short"})).status_code == 422


async def test_repeated_verification_request_uses_one_attempt(runtime):
    app = create_app(Settings(llm_mode="scripted"), manage_runtime=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
        sid = (await http.post("/api/sessions")).json()["session_id"]
        await http.post(f"/api/sessions/{sid}/turns", json={"text": "what plan am I on?"})
        body = {"email": "ava@northwind.test", "code": "000000", "request_id": uuid.uuid4().hex}
        for _ in range(3):
            await http.post(f"/api/sessions/{sid}/verification", json=body)
        assert (await http.get(f"/api/sessions/{sid}/state")).json()["identity"]["attempts"] == 1


async def test_turn_stopped_mid_run_leaves_a_terminal_record_and_no_running_graph(convo):
    turn = run_turn(convo.sid, {"type": "message", "text": QUESTION})
    async for event in turn:
        if event["type"] == "tool.started":
            break
    await turn.aclose()                         # what a voice barge-in or a vanished reader amounts to

    assert not rt.lock(convo.sid).locked()
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("graph-") and not t.done()]
    async with rt.maker() as db:
        stored = (await db.execute(select(EventRow).where(EventRow.session_id == convo.sid).order_by(EventRow.seq))).scalars().all()
        traces = (await db.execute(select(TurnRow).where(TurnRow.session_id == convo.sid))).scalars().all()
    last = stored[-1].payload
    assert last["type"] == "turn.completed" and last["data"]["status"] == "interrupted"
    assert [t.summary["status"] for t in traces] == ["interrupted"]

    await convo.send(QUESTION)                  # the conversation carries on normally afterwards
    assert "Monday to Friday" in convo.reply and convo.one("turn.completed")["status"] == "completed"
