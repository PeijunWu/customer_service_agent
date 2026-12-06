"""Costs that do not belong to one turn: speech in a voice call, and small model calls made outside turns
(reading a spoken address, writing the handoff note). Kept per conversation in their own table, so writing them
never touches the session record that turns read and write."""
from __future__ import annotations

from ..db import SessionCost
from ..runtime import rt

FIELDS = ("stt_seconds", "tts_seconds", "stt_usd", "tts_usd", "helper_usd")


def speech_usd(engine: str | None, seconds: float) -> float:
    """Estimated from a per-minute list price in pricing.yaml. Local and simulated engines cost nothing."""
    rate = ((rt.pricing.get("speech") or {}).get(engine or "") or {}).get("per_minute", 0.0)
    return round(seconds / 60 * rate, 6)


def _totals(data: dict) -> dict:
    out = {k: round(float(data.get(k, 0.0)), 6) for k in FIELDS}
    out["total_usd"] = round(out["stt_usd"] + out["tts_usd"] + out["helper_usd"], 6)
    return out


async def add(session_id: str, **amounts: float) -> dict:
    """Add to a conversation's running totals and to today's spend. Returns the new totals."""
    async with rt.lock("cost:" + session_id):
        async with rt.maker() as db:
            row = await db.get(SessionCost, session_id)
            if row is None:
                row = SessionCost(session_id=session_id, data={})
                db.add(row)
            data = dict(row.data or {})
            for key, value in amounts.items():
                if key in FIELDS and value:
                    data[key] = round(float(data.get(key, 0.0)) + float(value), 6)
            row.data = data
            await db.commit()
    rt.spend["usd"] += sum(float(amounts.get(k) or 0.0) for k in ("stt_usd", "tts_usd", "helper_usd"))
    return _totals(data)


async def get(session_id: str) -> dict:
    async with rt.maker() as db:
        row = await db.get(SessionCost, session_id)
    return _totals(row.data if row else {})
