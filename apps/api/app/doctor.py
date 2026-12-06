"""Preflight: what is configured, what will run degraded, and whether the configured models answer.

    uv run python -m app.doctor
"""
from __future__ import annotations

import asyncio

from .config import REPO_ROOT, Settings
from .voice import engines

OK, WARN, BAD = "ok  ", "warn", "FAIL"


async def check_models(s: Settings) -> list[tuple[str, str, str]]:
    rows = []
    if s.anthropic_api_key:
        from langchain_anthropic import ChatAnthropic

        for label, model in (("agent model", s.agent_model), ("fast model", s.fast_model)):
            try:
                await ChatAnthropic(model=model, api_key=s.anthropic_api_key, max_tokens=1, timeout=15, max_retries=0).ainvoke("ping")
                rows.append((OK, f"Claude {label}", model))
            except Exception as exc:  # noqa: BLE001 - report every failure the same way
                rows.append((BAD, f"Claude {label}", f"{model}: {str(exc)[:120]}"))
    if s.openai_api_key and s.fallback_model:
        from .bootstrap import make_fallback
        from .tools.crm import TOOLS

        try:
            # With the agent's tools attached, as in a real turn: a model can answer a bare prompt and still refuse tools.
            await make_fallback(s, timeout=15).bind_tools(TOOLS).ainvoke("ping")
            rows.append((OK, "OpenAI backup model", f"{s.fallback_model} (with tools)"))
        except Exception as exc:  # noqa: BLE001
            rows.append((BAD, "OpenAI backup model", f"{s.fallback_model}: {str(exc)[:120]}"))
    if s.deepgram_api_key:
        # Open and close the same streaming connection the voice gateway uses. A usage-only key (the console's
        # default) cannot list projects, so that is not a valid test of it.
        try:
            import websockets

            url = f"wss://api.deepgram.com/v2/listen?model={s.stt_model}&encoding=linear16&sample_rate=16000"
            async with websockets.connect(url, additional_headers={"Authorization": f"Token {s.deepgram_api_key}"}, open_timeout=10):
                rows.append((OK, "Deepgram key", f"streaming connection accepted ({s.stt_model})"))
        except Exception as exc:  # noqa: BLE001
            rows.append((BAD, "Deepgram key", f"{s.stt_model}: {str(exc)[:120]}"))
    if s.speech_url:
        try:
            import websockets

            async with websockets.connect(s.speech_url.replace("http", "ws", 1).rstrip("/") + "/tts", open_timeout=3):
                rows.append((OK, "Local speech service", s.speech_url))
        except Exception as exc:  # noqa: BLE001
            rows.append((BAD, "Local speech service", f"{s.speech_url}: {str(exc)[:100]} (start it with `make speech`)"))
    return rows


async def check_storage(s: Settings) -> list[tuple[str, str, str]]:
    """Database, vector index and embedding model: what the retrieval side is actually running on."""
    rows = []
    if s.database_url.startswith("postgresql"):
        from sqlalchemy import text

        from .db import make_engine

        engine = make_engine(s.database_url)
        try:
            async with engine.connect() as conn:
                version = (await conn.execute(text("show server_version"))).scalar()
                ext = (await conn.execute(text("select extversion from pg_extension where extname = 'vector'"))).scalar()
                has = (await conn.execute(text("select to_regclass('chunks')"))).scalar()
                info = (await conn.execute(text("select count(*), array_agg(distinct embedder) from chunks"))).one() if has else None
            rows.append((OK, "Database", f"PostgreSQL {version}"))
            rows.append((OK, "Vector database", f"pgvector {ext}") if ext else
                        (BAD, "Vector database", "pgvector extension is not enabled: run `make db-setup`"))
            rows.append((OK, "Policy index", f"{info[0]} passages, embedder {', '.join(info[1] or [])}") if info and info[0] else
                        (WARN, "Policy index", "empty; it is built when the API starts, or run `make ingest`"))
        except Exception as exc:  # noqa: BLE001
            rows.append((BAD, "Database", f"cannot connect: {str(exc)[:110]}"))
        finally:
            await engine.dispose()
    else:
        rows.append((WARN, "Database", "SQLite file. Works, but the policy index is held in memory, not in a vector database; "
                                       "run `make db-setup` and set DATABASE_URL for Postgres + pgvector"))
    if s.embedding_provider == "hash":
        rows.append((WARN, "Embeddings", "hash: a keyword-level stand-in. Set EMBEDDING_PROVIDER=local (or openai), then `make calibrate`"))
    elif s.embedding_provider == "local":
        try:
            import fastembed  # noqa: F401
            rows.append((OK, "Embeddings", f"local model {s.embedding_model} (downloaded on first use)"))
        except ImportError:
            rows.append((BAD, "Embeddings", "EMBEDDING_PROVIDER=local but fastembed is not installed: run `uv sync` in apps/api"))
    else:
        rows.append((OK if s.openai_api_key else BAD, "Embeddings", f"{s.embedding_provider} ({'key set' if s.openai_api_key else 'OPENAI_API_KEY missing'})"))
    return rows


def main() -> int:
    s = Settings()
    rows: list[tuple[str, str, str]] = [
        (OK if (REPO_ROOT / ".env").exists() else WARN, ".env file", "found" if (REPO_ROOT / ".env").exists() else "missing; defaults in use"),
        (WARN if s.scripted else OK, "LLM mode", "scripted (no API key): deterministic stand-in model" if s.scripted else "live"),
    ]
    if not s.scripted:
        rows.append((OK if s.anthropic_api_key else WARN, "Primary model", s.agent_model if s.anthropic_api_key else "no ANTHROPIC_API_KEY: OpenAI is primary"))
        rows.append((OK if s.openai_api_key and s.fallback_model else WARN, "Backup model",
                     s.fallback_model if s.openai_api_key else "no OPENAI_API_KEY: no fallback, and speaking uses the local engine"))
    stt, tts = [n for n, _ in engines.build_stt_chain(s)], [n for n, _ in engines.build_tts_chain(s)]
    rows.append((OK if stt and stt[0] != "simulated" else WARN, "Listening", " → ".join(stt) or "none: voice disabled, chat works"))
    rows.append((OK if tts and tts[0] != "tones" else WARN, "Speaking", " → ".join(tts) or "none: answers shown as text"))
    rows += asyncio.run(check_storage(s))
    rows += asyncio.run(check_models(s))
    for status, name, detail in rows:
        print(f"[{status}] {name:<22} {detail}")
    failed = [r for r in rows if r[0] == BAD]
    print(f"\n{'Problems found: ' + str(len(failed)) if failed else 'No blocking problems.'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
