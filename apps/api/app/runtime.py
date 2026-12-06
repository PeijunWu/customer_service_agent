"""Process-wide runtime: database, session store, event buses and shared services.

Tools and middleware reach server-side state through `rt`, keyed by the session id that the
runner puts in the graph config. The model never supplies that id.
"""
from __future__ import annotations

import asyncio
import copy
import itertools
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from typing import Any

from langgraph.config import get_config
from sqlalchemy.ext.asyncio import async_sessionmaker

from .config import Settings
from .db import SessionRow


def new_session_data() -> dict:
    return {
        "identity": {"status": "unverified", "customer_id": None, "email": None, "attempts": 0},
        "subscription": None,
        "contract": None,
        "retrieval": [],
        "escalation": None,
        "risk": 0,
        "locked": False,
        "read_only_turn": False,
        "chaos": {"tools": {}, "llm_fail_next": 0},
    }


class SessionStore:
    def __init__(self, maker: async_sessionmaker):
        self.maker = maker

    async def create(self) -> str:
        sid = uuid.uuid4().hex + uuid.uuid4().hex[:8]
        async with self.maker() as db:
            db.add(SessionRow(id=sid, data=new_session_data()))
            await db.commit()
        return sid

    async def get(self, sid: str) -> dict | None:
        async with self.maker() as db:
            row = await db.get(SessionRow, sid)
            return copy.deepcopy(row.data) if row else None

    async def save(self, sid: str, data: dict) -> None:
        async with self.maker() as db:
            row = await db.get(SessionRow, sid)
            row.data = copy.deepcopy(data)
            await db.commit()

    async def patch(self, sid: str, **changes: Any) -> dict:
        data = await self.get(sid)
        data.update(changes)
        await self.save(sid, data)
        return data


class TurnBus:
    """Collects protocol events for one turn. `DONE` marks the end of the graph run."""

    DONE = object()

    def __init__(self, session_id: str, turn_id: str, seq: itertools.count):
        self.session_id, self.turn_id, self._seq = session_id, turn_id, seq
        self.t0 = time.perf_counter()
        self.cut: dict | None = None      # terminal event of a turn that was stopped before it finished
        self.q: asyncio.Queue = asyncio.Queue()
        self.spans: list[dict] = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0, "model_calls": 0}
        self.seen_tool_calls: set[str] = set()
        self.flags: list[dict] = []

    def make(self, type_: str, **data: Any) -> dict:
        return {"seq": next(self._seq), "session_id": self.session_id, "turn_id": self.turn_id,
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "type": type_, "data": data}

    def emit(self, type_: str, **data: Any) -> None:
        if type_ == "trace.span":
            # A span is reported when it ends: its start is now minus how long it took, measured from the turn's start.
            data.setdefault("at", max(0, round((time.perf_counter() - self.t0) * 1000) - int(data.get("ms") or 0)))
            self.spans.append(data)
        event = self.make(type_, **data)
        if type_ == "security.flag":
            self.flags.append(data)
        self.q.put_nowait(event)


class Runtime:
    settings: Settings
    maker: async_sessionmaker
    sessions: SessionStore
    index: Any = None
    graph: Any = None
    verifier: Any = None
    screener: Any = None
    understand: Any = None      # voice: reads what a caller meant while giving their address
    fast: Any = None
    pricing: dict = {}

    def __init__(self) -> None:
        self.buses: dict[str, TurnBus] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.seqs: dict[str, itertools.count] = {}
        self.traces: dict[str, list[dict]] = {}
        self.approvals: set[tuple[str, str]] = set()
        self.critical: set[str] = set()
        self.turn_times: dict[str, deque] = {}
        self.spend: dict = {"day": "", "usd": 0.0}
        self.quarantined: list[str] = []
        self.breaker: Any = None
        self.requests: dict[tuple[str, str], asyncio.Task] = {}   # chat turns in flight, by (session, request id)
        self.turn_tasks: set[asyncio.Task] = set()                # keeps detached turns alive until they finish

    def lock(self, sid: str) -> asyncio.Lock:
        return self.locks.setdefault(sid, asyncio.Lock())

    def seq(self, sid: str) -> itertools.count:
        return self.seqs.setdefault(sid, itertools.count(1))

    async def ensure_seq(self, sid: str) -> None:
        """After a restart, continue numbering after the last stored event so ids stay unique per session."""
        if sid not in self.seqs:
            from sqlalchemy import func, select

            from .db import EventRow

            async with self.maker() as db:
                last = (await db.execute(select(func.max(EventRow.seq)).where(EventRow.session_id == sid))).scalar()
            self.seqs.setdefault(sid, itertools.count((last or 0) + 1))

    def emit(self, sid: str, type_: str, **data: Any) -> None:
        bus = self.buses.get(sid)
        if bus:
            bus.emit(type_, **data)


rt = Runtime()


def sid() -> str:
    """Session id of the graph run currently executing. Set by the runner, never by the model."""
    return get_config()["configurable"]["thread_id"]
