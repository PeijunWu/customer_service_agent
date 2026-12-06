"""HTTP surface: sessions, turns over SSE, out-of-band verification, traces and chaos controls."""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlparse

from fastapi import Cookie, FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from . import history, identity
from .agent.runner import pending_interrupt, settled_request, stream_turn, visible_history
from .bootstrap import setup_runtime
from .config import REPO_ROOT, Settings
from .db import ConversationNote, Customer, EventRow, SessionRow, Ticket, TurnRow, demo_accounts, reset_demo_data
from .identity import CODE_SENT, MAX_ATTEMPTS, send_code, verify_credentials
from .obs import costs
from .runtime import rt
from .security.output import redact
from .voice import engines
from .voice.gateway import VoiceConnection

COOKIE = "loopp_session"


REQUEST_ID = r"^[A-Za-z0-9_-]{8,64}$"      # chosen by the client, one per request it sends


class TurnIn(BaseModel):
    type: Literal["message", "confirm_action"] = "message"
    text: str = Field(default="", max_length=4000)
    approved: bool = False
    proposal_id: str | None = Field(default=None, max_length=200)   # the proposal a yes or a confirmation answers
    request_id: str | None = Field(default=None, pattern=REQUEST_ID)


class CodeIn(BaseModel):
    email: str = Field(max_length=200)


class VerifyIn(BaseModel):
    email: str = Field(max_length=200)
    code: str = Field(max_length=32)
    request_id: str | None = Field(default=None, pattern=REQUEST_ID)


class ChaosIn(BaseModel):
    tools: dict[str, dict[str, int]] = {}
    llm_fail_next: int = Field(default=0, ge=0, le=10)


def sse(events):
    async def gen():
        async for e in events:
            yield f"id: {e['seq']}\nevent: {e['type']}\ndata: {json.dumps(e)}\n\n"
    # no-transform: a proxy in front (the Next.js rewrite in native mode) must not compress this stream, because
    # compressing buffers it and every event would then arrive together when the turn ends.
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})


def create_app(settings: Settings | None = None, *, manage_runtime: bool = True) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if manage_runtime:
            await setup_runtime(settings)
        yield
        if manage_runtime:
            await rt.stack.aclose()

    app = FastAPI(title="Loopp Support Agent", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    hosts = {h.strip() for h in settings.allowed_hosts.split(",") if h.strip()}

    @app.middleware("http")
    async def host_and_origin(request: Request, call_next):
        """Local-web defences: Host allowlist against DNS rebinding, Origin check against cross-site requests."""
        if request.headers.get("host", "") not in hosts:
            return JSONResponse({"detail": "host not allowed"}, status_code=400)
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin and urlparse(origin).netloc not in hosts:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    async def owned(session_id: str, cookie: str | None) -> dict:
        """The session cookie is the credential; the id in the path must match it."""
        if not cookie or cookie != session_id:
            raise HTTPException(403, "not your session")
        sess = await rt.sessions.get(session_id)
        if sess is None:
            raise HTTPException(404, "unknown session")
        return sess

    def features() -> dict:
        return {"mode": "scripted" if settings.scripted else "live", "debug_drawer": settings.enable_debug_drawer,
                "chaos": settings.enable_chaos, "console": settings.enable_debug_drawer and settings.enable_console,
                "voice": {"available": bool(engines.build_stt_chain(settings)),
                          "stt": [n for n, _ in engines.build_stt_chain(settings)], "tts": [n for n, _ in engines.build_tts_chain(settings)]},
                "quarantined_passages": len(rt.quarantined),
                "pricing": {"as_of": rt.pricing.get("as_of"), "verified": bool(rt.pricing.get("verified"))}}

    async def snapshot(session_id: str, sess: dict) -> dict:
        pending = await pending_interrupt(session_id)
        if pending:
            pending = {k: v for k, v in pending.items() if not k.startswith("_")}
            if pending.get("kind") == "action" and sess["identity"]["status"] != "verified":
                pending = None           # signed out since it was proposed: nothing to confirm here
            elif pending.get("kind") == "verification" and sess["identity"]["attempts"]:
                pending["attempts_left"] = max(0, MAX_ATTEMPTS - sess["identity"]["attempts"])
        return {"session_id": session_id, "messages": await visible_history(session_id),
                "identity": sess["identity"]["status"], "plan": (sess.get("subscription") or {}).get("tier"),
                "pending": pending, "locked": sess["locked"], "escalation": sess["escalation"], "features": features(),
                "extras": await costs.get(session_id)}      # speech and helper-model costs outside turns

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.post("/api/sessions")
    async def create_session(request: Request):
        session_id = await rt.sessions.create()
        body = await snapshot(session_id, await rt.sessions.get(session_id))
        response = JSONResponse(body)
        # Behind an HTTPS proxy the cookie is marked Secure, so it is never sent over plain HTTP.
        https = request.url.scheme == "https" or "https" in request.headers.get("x-forwarded-proto", "")
        response.set_cookie(COOKIE, session_id, httponly=True, samesite="strict", path="/", secure=https)
        return response

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str, settled: bool = False, loopp_session: str | None = Cookie(default=None)):
        await owned(session_id, loopp_session)
        if settled:                                   # after a hangup: let a turn that is being stopped unwind first
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(5), rt.lock(session_id):
                    pass
        return await snapshot(session_id, await rt.sessions.get(session_id))

    @app.post("/api/sessions/{session_id}/turns")
    async def post_turn(session_id: str, body: TurnIn, loopp_session: str | None = Cookie(default=None)):
        await owned(session_id, loopp_session)
        return sse(stream_turn(session_id, body.model_dump(exclude_none=True)))

    @app.post("/api/sessions/{session_id}/verification")
    async def post_verification(session_id: str, body: VerifyIn, loopp_session: str | None = Cookie(default=None)):
        await owned(session_id, loopp_session)

        async def check() -> dict:        # inside the turn's task: a repeated request does not use up another attempt
            return {"status": await verify_credentials(session_id, body.email, body.code)}

        payload = {"type": "verification_result", **({"request_id": body.request_id} if body.request_id else {})}
        return sse(stream_turn(session_id, payload, prepare=check))

    @app.get("/api/sessions/{session_id}/requests/{request_id}")
    async def get_request(session_id: str, request_id: str, loopp_session: str | None = Cookie(default=None)):
        """For a client whose stream ended without the turn's final event: what became of that request. Waits for
        the turn if it is still running. `known` is false when the request never reached the server."""
        await owned(session_id, loopp_session)
        if not re.match(REQUEST_ID, request_id):
            raise HTTPException(422)
        events = await settled_request(session_id, request_id)
        end = next((e for e in reversed(events or []) if e["type"] == "turn.completed"), None)
        return {"known": events is not None, "status": end["data"]["status"] if end else None, "events": events or []}

    @app.post("/api/sessions/{session_id}/verification/code")
    async def post_send_code(session_id: str, body: CodeIn, loopp_session: str | None = Cookie(default=None)):
        """Send a one-time code. The answer is the same whether or not the address has an account. Delivery is
        simulated: when a code was issued it is included for display in place of the customer's inbox."""
        await owned(session_id, loopp_session)
        code = await send_code(session_id, body.email)
        shown = {"to": redact(body.email.strip().lower()), "code": code} if code and settings.simulate_code_delivery else None
        return {"message": CODE_SENT, "simulated": shown}

    @app.get("/api/sessions/{session_id}/traces")
    async def get_traces(session_id: str, loopp_session: str | None = Cookie(default=None)):
        await owned(session_id, loopp_session)
        if not settings.enable_debug_drawer:
            raise HTTPException(404)
        async with rt.maker() as db:
            rows = (await db.execute(select(TurnRow).where(TurnRow.session_id == session_id).order_by(TurnRow.created_at))).scalars().all()
        return {"turns": [r.summary for r in rows][-50:]}

    @app.get("/api/sessions/{session_id}/events")
    async def get_events(session_id: str, after: int = 0, loopp_session: str | None = Cookie(default=None)):
        """Replay for a client whose stream dropped: everything after `after`, once the running turn has finished."""
        await owned(session_id, loopp_session)
        async with rt.lock(session_id):       # waits for a turn in progress
            async with rt.maker() as db:
                rows = (await db.execute(select(EventRow).where(EventRow.session_id == session_id, EventRow.seq > after)
                                         .order_by(EventRow.seq))).scalars().all()
        return {"events": [r.payload for r in rows]}

    @app.get("/api/sessions/{session_id}/history")
    async def get_history(session_id: str, turns: int = 30, loopp_session: str | None = Cookie(default=None)):
        """Stored events of the most recent turns, so the page and the inspector can be rebuilt after a reload. Waits
        for a turn in progress. `complete` is false for a conversation stored before messages were kept with their
        turn: the page then shows the plain transcript instead."""
        await owned(session_id, loopp_session)
        if not settings.enable_debug_drawer:
            raise HTTPException(404)
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(settings.turn_deadline_s + 5), rt.lock(session_id):
                pass
        async with rt.maker() as db:
            rows = (await db.execute(select(EventRow).where(EventRow.session_id == session_id)
                                     .order_by(EventRow.seq.desc()).limit(8000))).scalars().all()
        events = [r.payload for r in reversed(rows)]
        order = list(dict.fromkeys(e["turn_id"] for e in events if e["turn_id"]))
        keep, out, first_text = set(order[-max(1, min(turns, 100)):]), [], set()
        for e in events:
            if e["turn_id"] not in keep:
                continue
            if e["type"] == "message.delta":             # the whole text is in message.completed: keep only when it began
                if e["turn_id"] in first_text:
                    continue
                first_text.add(e["turn_id"])
                e = {**e, "data": {"text": ""}}
            out.append(e)
        complete = all("text" in e["data"] for e in out if e["type"] == "turn.started" and e["data"].get("input") == "message")
        return {"events": out, "complete": complete and bool(out)}

    @app.get("/api/sessions/{session_id}/state")
    async def get_state(session_id: str, loopp_session: str | None = Cookie(default=None)):
        sess = await owned(session_id, loopp_session)
        if not settings.enable_debug_drawer:
            raise HTTPException(404)
        ident = {**sess["identity"], "email": redact(sess["identity"]["email"] or "") or None}
        return {"identity": ident, "subscription": sess["subscription"], "contract": sess["contract"], "risk": sess["risk"],
                "locked": sess["locked"], "read_only_turn": sess["read_only_turn"], "retrieval": sess["retrieval"],
                "escalation": sess["escalation"], "chaos": sess["chaos"], "voice_check": sess.get("voice_check") or [], "costs_outside_turns": await costs.get(session_id), "pending": (await snapshot(session_id, sess))["pending"]}

    @app.get("/api/evals")
    async def get_evals():
        """Active thresholds and the last `make eval` / `make redteam` results, for the inspector."""
        if not settings.enable_debug_drawer:
            raise HTTPException(404)
        runs = []
        for name in ("golden", "redteam"):
            path = REPO_ROOT / "evals" / f"report-{name}.json"
            if path.exists():
                with contextlib.suppress(ValueError):
                    runs.append(json.loads(path.read_text(encoding="utf-8")))
        return {"thresholds": {"retrieval_min_score": settings.tau_retrieve, "grounding_min_confidence": settings.tau_ground,
                               "max_model_calls_per_turn": settings.max_model_calls, "max_turns_per_minute": settings.max_turns_per_minute,
                               "daily_spend_cap_usd": settings.daily_spend_cap_usd or None},
                "primary_model_breaker": rt.breaker.state if rt.breaker else None,
                "spend_today_usd": round(rt.spend["usd"], 4), "quarantined_passages": rt.quarantined, "last_runs": runs,
                "retrieval": await rt.index.stats()}

    @app.post("/api/sessions/{session_id}/close")
    async def close_session(session_id: str, loopp_session: str | None = Cookie(default=None)):
        """The customer is done with this conversation: write its handoff note to their account (if they verified)."""
        await owned(session_id, loopp_session)
        return {"noted": await history.write_note(session_id, force=True) is not None}

    @app.get("/api/console/sessions")
    async def console_sessions():
        """Recent conversations for the support console. Identified by a short prefix only: the full conversation id
        is the customer's session credential and is never listed. Demo view; a real deployment needs staff sign-in."""
        if not (settings.enable_debug_drawer and settings.enable_console):
            raise HTTPException(404)
        async with rt.maker() as db:
            rows = (await db.execute(select(SessionRow).where(SessionRow.id.in_(select(TurnRow.session_id)))      # skip never-used ones
                                     .order_by(SessionRow.created_at.desc()).limit(25))).scalars().all()
            counts = dict((await db.execute(select(TurnRow.session_id, func.count()).group_by(TurnRow.session_id))).all())
            names = {c.id: c.name for c in (await db.execute(select(Customer))).scalars().all()}
        return {"sessions": [{"session": r.id[:8], "started": r.created_at.isoformat(), "turns": counts.get(r.id, 0),
                              "identity": r.data["identity"]["status"], "customer": names.get(r.data["identity"].get("customer_id")),
                              "modality": r.data.get("modality"), "risk": r.data.get("risk", 0),
                              "voice_check": r.data.get("voice_check") or []} for r in rows if counts.get(r.id)]}

    @app.get("/api/console/sessions/{prefix}/traces")
    async def console_traces(prefix: str):
        """The stored turn traces of one conversation (prompts are already masked when stored)."""
        if not (settings.enable_debug_drawer and settings.enable_console) or not re.fullmatch(r"[0-9a-f]{8}", prefix):
            raise HTTPException(404)
        async with rt.maker() as db:
            ids = (await db.execute(select(SessionRow.id).where(SessionRow.id.like(prefix + "%")))).scalars().all()
            if len(ids) != 1:
                raise HTTPException(404)
            turns = (await db.execute(select(TurnRow).where(TurnRow.session_id == ids[0]).order_by(TurnRow.created_at))).scalars().all()
        return {"turns": [{**t.summary, "turn_id": t.id[:8], "at": t.created_at.isoformat()} for t in turns]}

    @app.get("/api/console/notes")
    async def console_notes():
        """Handoff notes by customer, for the support console. A demo view, like the ticket list."""
        if not (settings.enable_debug_drawer and settings.enable_console):
            raise HTTPException(404)
        async with rt.maker() as db:
            notes = (await db.execute(select(ConversationNote).where(ConversationNote.summary != "")
                                      .order_by(ConversationNote.created_at.desc()).limit(30))).scalars().all()
            names = {c.id: c.name for c in (await db.execute(select(Customer))).scalars().all()}
        return {"notes": [{"customer": names.get(n.customer_id, n.customer_id), "summary": n.summary, "open_items": n.open_items,
                           "updated_at": n.updated_at.isoformat(), "session": n.session_id[:8]} for n in notes]}

    @app.get("/api/console/tickets")
    async def console_tickets():
        """The human side of a handoff. A demo view: a real deployment would put this behind staff sign-in."""
        if not (settings.enable_debug_drawer and settings.enable_console):
            raise HTTPException(404)
        async with rt.maker() as db:
            tickets = (await db.execute(select(Ticket).order_by(Ticket.created_at.desc()).limit(50))).scalars().all()
            names = {c.id: c.name for c in (await db.execute(select(Customer))).scalars().all()}
        return {"tickets": [{"id": t.id, "reason": t.reason, "summary": redact(t.summary), "customer": names.get(t.customer_id, "not verified"),
                             "created_at": t.created_at.isoformat(), "session": t.session_id[:8]} for t in tickets]}

    @app.put("/api/sessions/{session_id}/chaos")
    async def put_chaos(session_id: str, body: ChaosIn, loopp_session: str | None = Cookie(default=None)):
        sess = await owned(session_id, loopp_session)
        if not settings.enable_chaos:
            raise HTTPException(404)
        sess["chaos"] = {"tools": {k: {kk: max(0, min(int(vv), 10_000)) for kk, vv in v.items() if kk in ("fail_next", "latency_ms")}
                                   for k, v in body.tools.items()}, "llm_fail_next": body.llm_fail_next}
        await rt.sessions.save(session_id, sess)
        return sess["chaos"]

    @app.websocket("/ws/sessions/{session_id}/voice")
    async def voice(ws: WebSocket, session_id: str):
        """Same checks as HTTP: allowed host, same-site origin, and the session cookie."""
        origin = ws.headers.get("origin")
        if (ws.headers.get("host", "") not in hosts or (origin and urlparse(origin).netloc not in hosts)
                or ws.cookies.get(COOKIE) != session_id or await rt.sessions.get(session_id) is None):
            await ws.close(code=4403)
            return
        await VoiceConnection(ws, session_id).run()

    @app.post("/api/demo/reset")
    async def reset_demo():
        """Put the demo back to its starting point: every conversation, note, ticket and action is removed and the
        demo customers are loaded again. A demo control, behind the same flag as failure injection."""
        if not settings.enable_chaos:
            raise HTTPException(404)
        async with rt.maker() as db:
            ids = (await db.execute(select(SessionRow.id))).scalars().all()
        forget = getattr(rt.graph.checkpointer, "adelete_thread", None)
        for sid_ in ids if forget else []:                # the stored conversations themselves
            with contextlib.suppress(Exception):
                await forget(sid_)
        await reset_demo_data(rt.engine, rt.maker, settings.seed_file)
        for store in (rt.traces, rt.seqs, rt.turn_times, rt.approvals):
            store.clear()
        identity.reset()
        return {"reset": True, "conversations_removed": len(ids)}

    @app.get("/api/demo/accounts")
    async def get_demo_accounts():
        if not settings.enable_debug_drawer:
            raise HTTPException(404)
        return {"accounts": await demo_accounts(settings.seed_file), "note": "Synthetic demo data."}

    return app


app = create_app()
