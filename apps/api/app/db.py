"""Database models, engine setup and seed data (mock CRM plus runtime tables)."""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import yaml
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def now() -> datetime:
    return datetime.now(UTC)


def hash_code(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    email: Mapped[str] = mapped_column(String, unique=True, index=True)
    code_hash: Mapped[str] = mapped_column(String, default="")   # unused: verification uses one-time codes


class Subscription(Base):
    __tablename__ = "subscriptions"
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), primary_key=True)
    tier: Mapped[str] = mapped_column(String)
    seats: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String)
    renews_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_invoice_amount: Mapped[float] = mapped_column(Float)
    last_invoice_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Contract(Base):
    __tablename__ = "contracts"
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), primary_key=True)
    status: Mapped[str] = mapped_column(String)
    term_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    sla: Mapped[str] = mapped_column(String)


class ActionLog(Base):
    __tablename__ = "action_log"
    idempotency_key: Mapped[str] = mapped_column(String, primary_key=True)
    customer_id: Mapped[str] = mapped_column(String, index=True)
    session_id: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    params: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Ticket(Base):
    __tablename__ = "tickets"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    session_id: Mapped[str] = mapped_column(String, index=True)
    customer_id: Mapped[str | None] = mapped_column(String, nullable=True)
    reason: Mapped[str] = mapped_column(String)
    summary: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class SessionRow(Base):
    __tablename__ = "sessions"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    data: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ActiveSession(Base):
    """A customer has one verified conversation at a time: the one that verified most recently."""

    __tablename__ = "active_sessions"
    customer_id: Mapped[str] = mapped_column(String, primary_key=True)
    session_id: Mapped[str] = mapped_column(String)
    since: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class SessionCost(Base):
    """Running totals of what a conversation cost outside its turns: speech, and helper-model calls."""

    __tablename__ = "session_costs"
    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    data: Mapped[dict] = mapped_column(JSON, default=dict)


class ConversationNote(Base):
    """A brief handoff note per conversation, linked to the customer account once identity is verified."""

    __tablename__ = "conversation_notes"
    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    customer_id: Mapped[str] = mapped_column(String, index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    open_items: Mapped[list] = mapped_column(JSON, default=list)
    messages: Mapped[int] = mapped_column(Integer, default=0)       # how many messages the note covers
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class TurnRow(Base):
    __tablename__ = "turns"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    session_id: Mapped[str] = mapped_column(String, index=True)
    summary: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class EventRow(Base):
    """Every protocol event, so a client that lost its stream can replay what it missed."""

    __tablename__ = "events"
    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    payload: Mapped[dict] = mapped_column(JSON)


def make_engine(url: str, schema: str = "") -> AsyncEngine:
    if schema and url.startswith("postgresql"):
        # Tables go in `schema`; the vector type and operators are still found in public.
        return create_async_engine(url, future=True, connect_args={"options": f"-csearch_path={schema},public"})
    return create_async_engine(url, future=True)


async def init_db(engine: AsyncEngine, schema: str = "") -> None:
    async with engine.begin() as conn:
        if schema and engine.dialect.name == "postgresql":
            await conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
        await conn.run_sync(Base.metadata.create_all)


async def reset_demo_data(engine: AsyncEngine, maker: async_sessionmaker, seed_file) -> None:
    """Empty every application table (not the policy index) and load the demo customers again."""
    async with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            await conn.execute(table.delete())
    await seed(maker, seed_file)


async def seed(maker: async_sessionmaker, seed_file) -> int:
    """Load demo customers. Idempotent: existing rows are refreshed so relative dates stay current."""
    rows = yaml.safe_load(open(seed_file, encoding="utf-8"))
    t = now()
    async with maker() as db:
        for r in rows:
            s, c = r["subscription"], r["contract"]
            await db.merge(Customer(id=r["id"], name=r["name"], email=r["email"].lower(), code_hash=""))
            await db.merge(Subscription(
                customer_id=r["id"], tier=s["tier"], seats=s["seats"], status=s["status"],
                renews_at=t + timedelta(days=s["renews_in_days"]) if s["renews_in_days"] else None,
                last_invoice_amount=float(s["last_invoice_amount"]),
                last_invoice_at=t - timedelta(days=s["last_invoice_days_ago"]) if s["last_invoice_amount"] else None,
            ))
            await db.merge(Contract(
                customer_id=r["id"], status=c["status"], sla=c["sla"],
                term_end=t + timedelta(days=c["term_ends_in_days"]) if c["term_ends_in_days"] else None,
            ))
        await db.commit()
    return len(rows)


async def demo_accounts(seed_file) -> list[dict]:
    rows = yaml.safe_load(open(seed_file, encoding="utf-8"))
    return [{"name": r["name"], "email": r["email"], "tier": r["subscription"]["tier"],
             "contract": r["contract"]["status"]} for r in rows]


__all__ = ["ActionLog", "ActiveSession", "Base", "Contract", "ConversationNote", "Customer", "EventRow", "SessionCost", "SessionRow", "Subscription", "Ticket", "TurnRow",
           "demo_accounts", "hash_code", "init_db", "make_engine", "now", "seed", "select"]
