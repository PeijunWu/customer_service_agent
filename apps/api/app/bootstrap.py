"""Builds the runtime: database, seed data, policy index, models, verifier and graph."""
from __future__ import annotations

import logging
from contextlib import AsyncExitStack

from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.ext.asyncio import async_sessionmaker

from . import identity
from .agent.graph import build_graph
from .agent.scripted import ScriptedChatModel
from .agent.verifier import Verifier
from .config import Settings
from .db import init_db, make_engine, seed
from .obs.trace import load_pricing
from .rag.index import MemoryIndex, load_chunks, make_embedder
from .runtime import SessionStore, rt
from .security.screen import make_model_screen, screen
from .voice.understand import make_understander


def make_fallback(settings: Settings, timeout: float = 30):
    """The OpenAI backup model, built the same way for the agent and for `make doctor`."""
    from langchain_openai import ChatOpenAI

    extra = {"reasoning_effort": settings.fallback_reasoning_effort} if settings.fallback_reasoning_effort else {}
    return ChatOpenAI(model=settings.fallback_model, api_key=settings.openai_api_key, timeout=timeout, max_retries=0, **extra)


def make_models(settings: Settings):
    """Returns (primary, fallback, fast-or-None). Claude is the default, OpenAI the backup."""
    if settings.scripted:
        return ScriptedChatModel(), ScriptedChatModel(model_name="scripted-fallback"), None
    primary = fallback = fast = None
    if settings.anthropic_api_key:
        from langchain_anthropic import ChatAnthropic

        primary = ChatAnthropic(model=settings.agent_model, api_key=settings.anthropic_api_key, timeout=30, max_retries=0, max_tokens=1024)
        fast = ChatAnthropic(model=settings.fast_model, api_key=settings.anthropic_api_key, timeout=15, max_retries=1, max_tokens=512)
    if settings.openai_api_key and settings.fallback_model:
        fallback = make_fallback(settings)
    if primary is None:
        primary, fallback = fallback, None
    if primary is None:
        raise RuntimeError("LLM_MODE=live needs ANTHROPIC_API_KEY, or OPENAI_API_KEY with FALLBACK_MODEL")
    return primary, fallback, fast

log = logging.getLogger("loopp")


async def setup_runtime(settings: Settings | None = None, *, model=None, fallback=None, checkpointer=None):
    settings = settings or Settings()
    rt.__init__()
    rt.settings = settings
    engine = make_engine(settings.database_url, settings.db_schema)
    await init_db(engine, settings.db_schema)
    rt.maker = async_sessionmaker(engine, expire_on_commit=False)
    await seed(rt.maker, settings.seed_file)
    rt.sessions = SessionStore(rt.maker)
    rt.pricing = load_pricing(settings.pricing_file)
    chunks, embedder = load_chunks(settings.policies_dir), make_embedder(settings.embedding_provider, settings.embedding_model, settings.openai_api_key)
    # Ingestion scan: a policy passage that reads like an instruction to the model never reaches the index.
    rt.quarantined = [c.id for c in chunks if screen(c.text)["verdict"] == "attack"]
    if rt.quarantined:
        log.warning("Quarantined %d policy passage(s) that look like injected instructions: %s", len(rt.quarantined), ", ".join(rt.quarantined))
        chunks = [c for c in chunks if c.id not in rt.quarantined]
    rt.turn_times, rt.spend = {}, {"day": "", "usd": 0.0}
    identity.reset()
    rt.stack = AsyncExitStack()
    if settings.database_url.startswith("postgresql"):
        # Postgres: pgvector for the policy index and a durable checkpointer for session state.
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        from .rag.pg import PgIndex

        rt.index = PgIndex(engine, embedder, settings.tau_retrieve)
        await rt.index.ingest(chunks)
        if checkpointer is None:
            plain = settings.database_url.replace("+psycopg", "").replace("+asyncpg", "")
            checkpointer = await rt.stack.enter_async_context(AsyncPostgresSaver.from_conn_string(plain))
            await checkpointer.setup()
    else:
        rt.index = MemoryIndex(chunks, embedder, settings.tau_retrieve)
        if checkpointer is None and ":///" in settings.database_url and ":memory:" not in settings.database_url:
            # SQLite: keep conversation state in a sibling file so it survives an API restart.
            try:
                from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

                path = settings.database_url.split(":///", 1)[1] + ".graph"
                checkpointer = await rt.stack.enter_async_context(AsyncSqliteSaver.from_conn_string(path))
            except ImportError:      # environment not re-synced yet: run, but conversations reset on restart
                log.warning("langgraph-checkpoint-sqlite is not installed; conversation state is in memory only. Run `uv sync`.")
    if model is None:
        model, fallback, fast = make_models(settings)
    else:
        fast = None
    rt.verifier = Verifier(fast)
    rt.fast = fast
    rt.understand = make_understander(fast) if fast is not None else None
    rt.screener = make_model_screen(fast) if fast is not None else None
    rt.graph = build_graph(model, fallback, checkpointer or InMemorySaver(), settings, fast)
    rt.engine = engine
    return rt
