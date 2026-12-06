"""What the inspector is given: where each span sits in the turn, what it was for, the grounding detail,
history after a reload, the demo reset, and the costs and latency of a voice call."""
import json

import httpx
import pytest
from conftest import RIGHT_CODE, db_url_for_test
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.agent.verifier import Verdict, Verifier
from app.config import Settings
from app.db import ActionLog, Customer, EventRow, SessionRow
from app.main import create_app
from app.obs import costs
from app.obs.trace import CostMeter
from app.runtime import rt

AVA = ("ava@northwind.test", RIGHT_CODE)


def frames(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


async def test_spans_carry_a_start_time_a_role_and_the_grounding_detail(convo):
    await convo.send("What are your support hours?")
    spans = convo.all("trace.span")
    assert all(isinstance(s["at"], int) and s["at"] >= 0 for s in spans)
    assert all(s["at"] + s["ms"] <= convo.one("turn.completed")["ms"] + 5 for s in spans)   # every span lies inside the turn
    assert {s["role"] for s in spans if s["kind"] == "llm"} == {"agent"}

    search = next(s for s in spans if s["kind"] == "retrieval")
    assert search["query"] and search["threshold"] == rt.settings.tau_retrieve and search["status"] == "ok"
    assert search["candidates"] and all({"title", "score", "kept"} <= set(c) for c in search["candidates"])
    assert any(c["kept"] for c in search["candidates"])
    assert "candidates" not in convo.one("tool.completed")["result"]                  # the model is not shown the rejects

    check = next(s for s in spans if s["kind"] == "verify")
    assert check["attempt"] == 1 and check["verdict"] == "grounded" and check["threshold"] == rt.settings.tau_ground
    assert check["checker"] == "rules" and check["decision"] == "released" and check["evidence"] >= 1


async def test_a_question_no_policy_covers_shows_what_was_considered(convo):
    await convo.send("Do you offer HIPAA compliance?")
    search = next(s for s in convo.all("trace.span") if s["kind"] == "retrieval")
    assert search["status"] == "NO_RELEVANT_POLICY" and not any(c["kept"] for c in search["candidates"])


async def test_checker_says_when_only_the_rules_ran():
    class Broken:
        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, prompt, config=None):
            raise TimeoutError("checker unreachable")

    class Agrees(Broken):
        async def ainvoke(self, prompt, config=None):
            assert config == {"tags": ["grounding-check"]}
            return Verdict(verdict="grounded", score=0.8)

    evidence, draft = ["Refunds are available within 30 days."], "You can get a refund within 30 days."
    assert (await Verifier(None).check(draft, evidence)).checker == "rules"
    assert (await Verifier(Agrees()).check(draft, evidence)).checker == "rules + model"
    fallen_back = await Verifier(Broken()).check(draft, evidence)
    assert fallen_back.checker.startswith("rules only") and fallen_back.verdict == "grounded"
    assert (await Verifier(Agrees()).check("It costs $999.", evidence)).checker.startswith("rules (failed")


async def test_history_rebuilds_turns_after_a_reload(runtime):
    app = create_app(Settings(llm_mode="scripted"), manage_runtime=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
        sid = (await http.post("/api/sessions")).json()["session_id"]
        live = frames((await http.post(f"/api/sessions/{sid}/turns", json={"text": "What are your support hours?"})).text)
        assert live[0]["data"]["text"] == "What are your support hours?"              # the message is kept with its turn
        await http.post(f"/api/sessions/{sid}/turns", json={"text": "hello"})

        got = (await http.get(f"/api/sessions/{sid}/history")).json()
        assert got["complete"]
        by_turn: dict[str, list[dict]] = {}
        for e in got["events"]:
            by_turn.setdefault(e["turn_id"], []).append(e)
        assert len(by_turn) == 2
        first = by_turn[live[0]["turn_id"]]
        assert sum(e["type"] == "message.delta" for e in first) == 1                  # only when the text began
        assert sum(e["type"] == "message.delta" for e in live) > 5
        assert [e["type"] for e in first if e["type"] != "message.delta"] == [e["type"] for e in live if e["type"] != "message.delta"]
        assert (await http.get(f"/api/sessions/{sid}/history?turns=1")).json()["events"][0]["turn_id"] != live[0]["turn_id"]

        # a conversation stored before messages were kept with their turn cannot be rebuilt: the page is told so
        async with rt.maker() as db:
            row = (await db.execute(select(EventRow).where(EventRow.session_id == sid).order_by(EventRow.seq))).scalars().first()
            row.payload = {**row.payload, "data": {"modality": "chat", "input": "message"}}
            await db.commit()
        assert not (await http.get(f"/api/sessions/{sid}/history")).json()["complete"]


async def test_demo_reset_restores_the_starting_point(runtime, convo):
    await convo.send("I'd like a refund for my last invoice")
    await convo.verify(*AVA)
    await convo.confirm()
    assert convo.one("action.executed")
    app = create_app(Settings(llm_mode="scripted"), manage_runtime=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
        assert (await http.post("/api/demo/reset")).json()["conversations_removed"] >= 1
        async with rt.maker() as db:
            assert not (await db.execute(select(ActionLog))).scalars().all() and not (await db.execute(select(SessionRow))).scalars().all()
            assert len((await db.execute(select(Customer))).scalars().all()) >= 4
        # the same request works again from the start
        sid = (await http.post("/api/sessions")).json()["session_id"]
        again = frames((await http.post(f"/api/sessions/{sid}/turns", json={"text": "I'd like a refund for my last invoice"})).text)
        assert any(e["type"] == "verification.requested" for e in again)
    off = create_app(Settings(llm_mode="scripted", enable_chaos=False, enable_console=False), manage_runtime=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=off), base_url="http://testserver") as http:
        assert (await http.post("/api/demo/reset")).status_code == 404
        # a shared demo: the console (every visitor's conversations) is off, the visitor's own inspector still works
        made = await http.post("/api/sessions", headers={"X-Forwarded-Proto": "https"})
        sid, features = made.json()["session_id"], made.json()["features"]
        assert "secure" in made.headers["set-cookie"].lower()                      # behind HTTPS the cookie is Secure
        assert features["debug_drawer"] and not features["console"] and not features["chaos"]
        for path in ("sessions", "notes", "tickets", "sessions/abcdef12/traces"):
            assert (await http.get(f"/api/console/{path}")).status_code == 404
        http.cookies.set("loopp_session", sid)                                      # the test transport is plain HTTP
        assert (await http.get(f"/api/sessions/{sid}/state")).status_code == 200
    plain = create_app(Settings(llm_mode="scripted"), manage_runtime=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=plain), base_url="http://testserver") as http:
        assert "secure" not in (await http.post("/api/sessions")).headers["set-cookie"].lower()
        assert (await http.get("/api/console/tickets")).status_code == 200


async def test_costs_outside_turns_add_up_and_count_toward_the_day(runtime):
    sid = await runtime.sessions.create()
    rt.pricing = {**rt.pricing, "speech": {"deepgram": {"per_minute": 0.0077}, "openai": {"per_minute": 0.015}},
                  "models": {**rt.pricing.get("models", {}), "tiny": {"input": 1.0, "output": 2.0}}}
    assert costs.speech_usd("deepgram", 120) == pytest.approx(0.0154) and costs.speech_usd("tones", 600) == 0
    before = rt.spend["usd"]
    await costs.add(sid, stt_seconds=120, stt_usd=costs.speech_usd("deepgram", 120))
    totals = await costs.add(sid, tts_seconds=60, tts_usd=costs.speech_usd("openai", 60), helper_usd=0.001)
    assert totals == {"stt_seconds": 120, "tts_seconds": 60, "stt_usd": 0.0154, "tts_usd": 0.015, "helper_usd": 0.001, "total_usd": 0.0314}
    assert await costs.get(sid) == totals and rt.spend["usd"] - before == pytest.approx(0.0314)

    class Message:
        usage_metadata = {"input_tokens": 1000, "output_tokens": 500}
        response_metadata = {"model_name": "tiny"}

    class Response:
        generations = [[type("G", (), {"message": Message()})()]]

    meter = CostMeter(rt.pricing)
    await meter.on_llm_end(Response())
    assert meter.usd == pytest.approx(0.002)


def test_voice_call_reports_the_wait_and_what_the_speech_cost(tmp_path):
    app = create_app(Settings(database_url=db_url_for_test(tmp_path), llm_mode="scripted", release_delay_ms=0))
    with TestClient(app, base_url="http://testserver") as c:
        sid = c.post("/api/sessions").json()["session_id"]
        rt.pricing = {**rt.pricing, "speech": {"tones": {"per_minute": 6.0}}}       # give the placeholder voice a price
        with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
            events, n = [], 0
            ws.send_text(json.dumps({"type": "say", "text": "What are your support hours?"}))
            while n < 600 and not (events and events[-1]["type"] == "voice.cost"):
                m = ws.receive()
                n += 1
                if m.get("text"):
                    events.append(json.loads(m["text"]))
            wait = next(e for e in events if e["type"] == "voice.latency")
            turn = next(e["turn_id"] for e in events if e["type"] == "turn.started")
            assert wait["turn_id"] == turn and wait["data"]["tts"] == "tones"
            assert 0 <= wait["data"]["heard_to_text_ms"] <= wait["data"]["heard_to_audio_ms"]
            cost = events[-1]["data"]
            assert cost["tts_seconds"] > 1 and cost["tts_usd"] == pytest.approx(cost["tts_seconds"] / 60 * 6.0, rel=0.01)
            done = next(e for e in events if e["type"] == "audio.meta" and e["data"].get("done"))
            ws.send_text(json.dumps({"type": "playback", "utterance": done["data"]["utterance"], "played_ms": 10**6, "done": True}))
            while json.loads(ws.receive().get("text") or "{}").get("data", {}).get("state") != "listening":
                pass
        snap = c.get(f"/api/sessions/{sid}").json()
        assert snap["extras"]["tts_usd"] == cost["tts_usd"] and snap["extras"]["total_usd"] >= cost["tts_usd"]
        stored = [e for e in c.get(f"/api/sessions/{sid}/history").json()["events"] if e["type"] == "voice.latency"]
        assert stored and stored[0]["turn_id"] == turn                                # kept, so a reload still shows it
