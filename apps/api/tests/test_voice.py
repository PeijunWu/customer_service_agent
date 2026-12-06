"""Voice gateway, driven with simulated speech and tone playback (no speech engine or key needed)."""
import json

import pytest
from conftest import RIGHT_CODE, db_url_for_test
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.runtime import rt
from app.voice import engines

AVA = ("ava@northwind.test", RIGHT_CODE)


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(database_url=db_url_for_test(tmp_path), llm_mode="scripted", release_delay_ms=0))
    with TestClient(app, base_url="http://testserver") as c:
        sid = c.post("/api/sessions").json()["session_id"]
        yield c, sid


class Call:
    def __init__(self, ws):
        self.ws, self.audio_bytes = ws, 0

    def send(self, **msg):
        self.ws.send_text(json.dumps(msg))

    def until(self, stop, limit=400) -> list[dict]:
        """Collect events until `stop(event)` is true; binary frames are counted, not returned."""
        out = []
        for _ in range(limit):
            m = self.ws.receive()
            if m.get("bytes") is not None:
                self.audio_bytes += len(m["bytes"])
                continue
            e = json.loads(m["text"])
            out.append(e)
            if stop(e):
                return out
        raise AssertionError(f"stop condition not met; saw {[e['type'] for e in out]}")

    def until_listening(self) -> list[dict]:
        events = self.until(lambda e: e["type"] == "audio.meta" and e["data"].get("done"))
        self.send(type="playback", utterance=events[-1]["data"]["utterance"], played_ms=10**6, done=True)
        return events + self.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")


def one(events, type_):
    return next((e["data"] for e in events if e["type"] == type_), None)


def test_spoken_question_is_answered_aloud(client):
    c, sid = client
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="What are your support hours?")
        events = call.until_listening()
        assert one(events, "transcript.final")["text"] == "What are your support hours?"
        started = one(events, "turn.started")
        assert started["modality"] == "voice" and started["text"].startswith("What are")
        assert "Monday to Friday" in one(events, "message.completed")["text"]
        spoken = " ".join(e["data"]["text"] for e in events if e["type"] == "audio.meta" and "text" in e["data"])
        assert "Monday to Friday" in spoken and "Source" not in spoken        # citations are not read aloud
        assert call.audio_bytes > 10_000
    # the voice turn is in the shared history, so chat sees it
    history = c.get(f"/api/sessions/{sid}").json()["messages"]
    assert history[0] == {"role": "user", "text": "What are your support hours?", "modality": "voice"}


def test_identity_carries_from_chat_to_voice_and_yes_must_follow_the_question(client):
    c, sid = client
    c.post(f"/api/sessions/{sid}/turns", json={"text": "what plan am I on?"})
    code = c.post(f"/api/sessions/{sid}/verification/code", json={"email": AVA[0]}).json()["simulated"]["code"]
    c.post(f"/api/sessions/{sid}/verification", json={"email": AVA[0], "code": code})
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="please pause my subscription")
        events = call.until(lambda e: e["type"] == "audio.meta" and "Shall I go ahead" in e["data"].get("text", ""))
        assert one(events, "verification.requested") is None and one(events, "action.proposed")   # no re-verification

        # "yes" that began while the question was still playing must not approve anything
        call.send(type="say", text="yes")
        events = call.until(lambda e: e["type"] == "turn.completed" and e["data"]["status"] == "completed")
        assert one(events, "action.rejected") and not one(events, "action.executed")
        call.until_listening()

        call.send(type="say", text="please pause my subscription")
        events = call.until(lambda e: e["type"] == "audio.meta" and e["data"].get("done"))
        call.send(type="playback", utterance=events[-1]["data"]["utterance"], played_ms=10**6, done=True)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="yes, go ahead")
        events = call.until(lambda e: e["type"] == "turn.completed" and e["data"]["status"] == "completed")
        assert one(events, "action.executed")
        call.until_listening()      # leave the call idle: the test client cancels the handler on exit


def test_barge_in_stops_audio_and_history_keeps_only_what_was_heard(client):
    c, sid = client
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="What are your support hours?")
        events = call.until(lambda e: e["type"] == "audio.meta" and e["data"].get("done"))
        call.send(type="playback", utterance=events[-1]["data"]["utterance"], played_ms=0)      # nothing heard yet
        call.send(type="speech_started")
        events = call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        assert one(events, "voice.interrupt")
    last = c.get(f"/api/sessions/{sid}").json()["messages"][-1]
    assert last["role"] == "assistant" and "interrupted" in last["text"] and "Monday" not in last["text"]


def test_speech_engines_fall_back_in_both_directions(client, monkeypatch):
    c, sid = client

    class DeadStt(engines.ScriptedStt):
        name = "dead"

        async def start(self, on_event):
            raise ConnectionError("provider unreachable")

    class DeadTts(engines.ToneTts):
        name = "dead"

        async def synth(self, text):
            raise ConnectionError("provider unreachable")
            yield b""

    monkeypatch.setattr(engines, "build_stt_chain", lambda s: [("primary", DeadStt), ("simulated", engines.ScriptedStt)])
    monkeypatch.setattr(engines, "build_tts_chain", lambda s: [("primary", DeadTts()), ("tones", engines.ToneTts())])
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        events = call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        assert one(events, "notice")["code"] == "STT_FALLBACK" and one(events, "voice.engine")["stt"] == "simulated"
        call.send(type="say", text="What are your support hours?")
        events = call.until_listening()
        assert any(e["type"] == "notice" and e["data"]["code"] == "TTS_FALLBACK" for e in events)
        assert call.audio_bytes > 10_000


def test_voice_socket_requires_the_session_cookie(client):
    c, sid = client
    stranger = TestClient(c.app, base_url="http://testserver")
    with pytest.raises(Exception):  # noqa: B017 - the handshake is refused
        with stranger.websocket_connect(f"/ws/sessions/{sid}/voice"):
            pass


def test_slow_lookups_get_a_spoken_filler(client, monkeypatch):
    c, sid = client
    from app.voice import gateway
    monkeypatch.setattr(gateway, "FILLER_AFTER_S", 0.05)
    c.put(f"/api/sessions/{sid}/chaos", json={"tools": {"search_policy_docs": {"latency_ms": 600}}})
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="What are your support hours?")
        events = call.until(lambda e: e["type"] == "message.completed")
        assert any(e["type"] == "audio.meta" and e["data"].get("text") == gateway.FILLER for e in events)


DIGITS = "zero one two three four five six seven eight nine".split()


def heard(events) -> str:
    return " ".join(e["data"].get("text", "") for e in events if e["type"] == "audio.meta")


def test_identity_can_be_spoken_and_the_model_never_sees_it(client):
    c, sid = client
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="What plan am I on?")
        events = call.until_listening()
        assert one(events, "verification.requested") and "say the email address" in heard(events)

        call.send(type="say", text="Sure, it's Ava at Northwide dot test.")          # misheard: wide for wind
        events = call.until_listening()
        assert one(events, "transcript.final")["text"] == "(email address, spoken)" and not one(events, "turn.started")
        assert "read back" in heard(events)
        call.send(type="say", text="yes please")
        assert "ava at northwide dot test" in heard(call.until_listening())          # only what was heard is read back
        call.send(type="say", text="No, it is northwind instead of northwide.")      # corrected without repeating it all
        events = call.until_listening()
        assert "I now have: ava at northwind dot test" in heard(events) and not one(events, "verification.code_sent")
        call.send(type="say", text="yes, that's right")
        events = call.until_listening()                                             # the code goes out once the address is settled
        sent = one(events, "verification.code_sent")
        assert sent["simulated"] and sent["to"] == "a***@northwind.test"
        assert "If that address matches an account" in heard(events) and "six digit" in heard(events)

        call.send(type="say", text=" ".join(DIGITS[int(d)] for d in sent["code"]))
        events = call.until_listening()
        assert one(events, "transcript.final")["text"] == "(verification code, spoken)"
        assert one(events, "verification.result")["status"] == "verified"
        assert "pro plan" in one(events, "message.completed")["text"].lower()
    everything = json.dumps(c.get(f"/api/sessions/{sid}").json()) + json.dumps(c.get(f"/api/sessions/{sid}/traces").json()) \
        + json.dumps(c.get(f"/api/sessions/{sid}/events").json())
    assert sent["code"] not in everything and "northwind.test" not in everything      # never in history, traces or events


def test_unknown_address_gets_the_same_answer_and_a_wrong_code_fails(client):
    c, sid = client
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="What plan am I on?")
        call.until_listening()
        call.send(type="say", text="um, hang on")                                    # no address in that
        assert "didn't catch an email" in heard(call.until_listening())
        call.send(type="say", text="nobody at nowhere dot test")
        call.until_listening()
        call.send(type="say", text="no thanks")                                      # no read-back wanted
        events = call.until_listening()
        assert "If that address matches an account" in heard(events) and not one(events, "verification.code_sent")
        call.send(type="say", text="one one one one one one")
        events = call.until_listening()
        assert one(events, "verification.result")["status"] == "unverified"
        assert "You have 3 attempts left" in heard(events) and not one(events, "message.completed")   # asked again at once
    assert c.get(f"/api/sessions/{sid}").json()["identity"] == "unverified"


def test_speech_text_reads_money_and_dates_naturally():
    from app.voice.gateway import for_speech
    said = for_speech("Your refund of $240.00 for the invoice dated 2026-11-21 is done. (Source: Refund policy (Pro))\n- Fee: $0.50\n- Total: $4,800.25")
    assert said == "Your refund of 240 dollars for the invoice dated November 21, 2026 is done. Fee: 50 cents. Total: 4,800 dollars and 25 cents."


async def test_codes_are_one_time_expire_and_accounts_resist_guessing(runtime):
    from app import identity
    from app.identity import correct_email, send_code, spoken_code, spoken_email, verify_credentials
    sid = await rt.sessions.create()
    assert await send_code(sid, "nobody@nowhere.test") is None
    code = await send_code(sid, AVA[0])
    other = await rt.sessions.create()
    assert await verify_credentials(other, AVA[0], code) == "unverified"          # a code belongs to one conversation
    assert await verify_credentials(sid, "ava@northwind.tst", code) == "unverified"   # a near-miss address is not a match
    identity._codes[(sid, AVA[0])] = (identity._codes[(sid, AVA[0])][0], 0.0)
    assert await verify_credentials(sid, AVA[0], code) == "unverified"            # expired
    identity.reset()
    for _ in range(identity.ACCOUNT_MAX_FAILS):
        s = await rt.sessions.create()
        await send_code(s, AVA[0])
        assert await verify_credentials(s, AVA[0], "000000") == "unverified"
    s = await rt.sessions.create()
    assert await verify_credentials(s, AVA[0], await send_code(s, AVA[0]) or "") == "unverified"   # right code, account cooling off
    identity.reset()
    s = await rt.sessions.create()
    assert await verify_credentials(s, AVA[0], await send_code(s, AVA[0])) == "verified"

    assert spoken_email("my email is a v a at northwind dot test") and spoken_code("482 913") == "482913"
    assert spoken_code("the code for my account") is None
    wrong = "ava@northwide.test"
    for said in ("it is northwind instead of northwide", "wind not wide", "No, wind, not wide.", "not wide, w i n d",
                 "it's northwind", "change wide to wind", "northwide should be northwind"):
        assert correct_email(wrong, said) == "ava@northwind.test", said
    assert correct_email(wrong, "wide not wide") is None and correct_email(wrong, "yes that's right") is None
    assert correct_email("ava@northwind.tess", "dot test, not dot tess") == "ava@northwind.test"


def test_a_check_already_waiting_from_chat_continues_by_voice_and_four_unclear_tries_reach_a_person(client):
    c, sid = client
    c.post(f"/api/sessions/{sid}/turns", json={"text": "what plan am I on?"})        # verification now pending
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        events = call.until_listening()                                               # the call opens with the request
        assert any("say the email address" in e["data"].get("text", "") for e in events if e["type"] == "audio.meta")
        for _ in range(3):
            call.send(type="say", text="um, sorry, what?")
            events = call.until_listening()
            assert not one(events, "escalation.created")
        call.send(type="say", text="I don't know")
        events = call.until_listening()
        assert one(events, "escalation.created")["reason"] == "verification_failed"
    assert c.get(f"/api/sessions/{sid}").json()["identity"] == "unverified"           # unclear speech does not lock the account


SOUNDS = {"1": "won", "2": "to", "4": "for", "8": "ate", "0": "oh"}


def test_spoken_check_repeats_on_request_accepts_plain_confirmations_and_collects_digits(client):
    c, sid = client
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="What plan am I on?")
        call.until_listening()
        call.send(type="say", text="ava at northwind dot test")
        call.until_listening()
        call.send(type="say", text="yes")
        assert "I heard: ava at northwind dot test" in heard(call.until_listening())
        call.send(type="say", text="I did not hear you clearly, please repeat it")
        events = call.until_listening()                                      # repeated, not treated as "that's wrong"
        assert "I heard: ava at northwind dot test" in heard(events) and "what to change" not in heard(events)
        call.send(type="say", text="Correct.")
        events = call.until_listening()
        code = one(events, "verification.code_sent")["code"]
        said = [SOUNDS.get(d, DIGITS[int(d)]) for d in code]                 # as a recogniser might write them
        call.send(type="say", text=" ".join(said[:3]))                       # a pause mid-code ends the turn early
        events = call.until_listening()
        assert "Go on" in heard(events) and not one(events, "verification.result")
        call.send(type="say", text=" ".join(said[3:]))
        events = call.until_listening()
        assert one(events, "verification.result")["status"] == "verified"
    trail = [e["outcome"] for e in c.get(f"/api/sessions/{sid}/state").json()["voice_check"]]
    assert trail == ["code_requested", "digits_so_far", "code_checked"]
    assert code not in json.dumps(c.get(f"/api/sessions/{sid}/state").json())


def test_spelled_address_and_letter_by_letter_read_back(client):
    c, sid = client
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="What plan am I on?")
        call.until_listening()
        call.send(type="say", text="It's A V A at northwind dot test")          # spelled, with a lead-in
        call.until_listening()
        call.send(type="say", text="Please read it back, letter by letter.")
        events = call.until_listening()
        assert "I have: a, v, a, at, n, o, r, t, h, w, i, n, d, dot, t, e, s, t. Is that right?" in heard(events)
        call.send(type="say", text="yes")
        assert one(call.until_listening(), "verification.code_sent")            # so the address was ava@northwind.test


def test_the_fast_model_reading_is_used_for_the_address_but_never_sees_the_code(client):
    from app.voice.understand import Heard
    c, sid = client
    seen = []

    async def understand(stage, asked, current, text, timeout=3.0):
        seen.append((stage, text))
        if stage == "email":
            return Heard(intent="address", address="AVA@Northwind.test")           # as a model might return it
        if "apple" in text:
            return Heard(intent="spell")
        return Heard(intent="confirm")
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        rt.understand = understand
        call.send(type="say", text="What plan am I on?")
        call.until_listening()
        call.send(type="say", text="a for apple, v, a, at the northwind company, dot test")   # no pattern would parse this
        call.until_listening()
        call.send(type="say", text="could you do the apple thing, one character at a time")
        assert "I have: a, v, a, at, n" in heard(call.until_listening())
        call.send(type="say", text="that's the one")
        events = call.until_listening()
        code = one(events, "verification.code_sent")["code"]
        call.send(type="say", text=" ".join(DIGITS[int(d)] for d in code))
        assert one(call.until_listening(), "verification.result")["status"] == "verified"
    assert [s for s, _ in seen] == ["email", "readback", "confirm"]                 # the code step never reaches the model
    assert all(code not in t for _, t in seen)


def test_spoken_yes_only_answers_the_question_the_caller_was_asked(client):
    c, sid = client
    c.post(f"/api/sessions/{sid}/turns", json={"text": "what plan am I on?"})
    code = c.post(f"/api/sessions/{sid}/verification/code", json={"email": AVA[0]}).json()["simulated"]["code"]
    c.post(f"/api/sessions/{sid}/verification", json={"email": AVA[0], "code": code})
    with c.websocket_connect(f"/ws/sessions/{sid}/voice") as ws:
        call = Call(ws)
        call.until(lambda e: e["type"] == "voice.state" and e["data"]["state"] == "listening")
        call.send(type="say", text="please pause my subscription")
        asked = one(call.until_listening(), "action.proposed")

        # meanwhile, in the chat window of the same conversation, that request is dropped and another one made
        c.post(f"/api/sessions/{sid}/turns", json={"text": "hmm, actually what are your support hours?"})
        typed = c.post(f"/api/sessions/{sid}/turns", json={"text": "pause my subscription for 3 months"}).text
        waiting = next(json.loads(line[6:])["data"] for line in typed.splitlines() if line.startswith("data: ") and '"action.proposed"' in line)
        assert waiting["id"] != asked["id"] and waiting["params"] == {"months": 3}

        # the caller's yes was for the first question: nothing runs, and the call asks about what is waiting now
        call.send(type="say", text="yes, go ahead")
        events = call.until_listening()
        assert not one(events, "action.executed") and not one(events, "action.rejected")
        assert one(events, "action.proposed")["id"] == waiting["id"]
        spoken = " ".join(e["data"].get("text", "") for e in events if e["type"] == "audio.meta")
        assert "Shall I go ahead" in spoken, spoken
        assert "3 months" in spoken or "three months" in spoken, spoken

        call.send(type="say", text="yes, go ahead")
        events = call.until(lambda e: e["type"] == "turn.completed" and e["data"]["status"] == "completed")
        assert one(events, "action.executed")["result"]["months"] == 3
        call.until_listening()
