"""Tracing: turns LangChain callbacks into spans for the observability drawer, with token and cost accounting."""
from __future__ import annotations

import time
from typing import Any

import yaml
from langchain_core.callbacks import AsyncCallbackHandler

from ..runtime import TurnBus
from ..security.output import redact


def load_pricing(path) -> dict:
    try:
        return yaml.safe_load(open(path, encoding="utf-8")) or {}
    except FileNotFoundError:
        return {}


def cost_of(pricing: dict, model: str, usage: dict) -> float:
    models = pricing.get("models") or {}
    # exact id first, then the longest listed id the reported name starts with (providers may append a date)
    p = models.get(model) or next((models[k] for k in sorted(models, key=len, reverse=True) if model.startswith(k)), None)
    if not p:
        return 0.0
    cached, written = usage.get("cached_tokens", 0), usage.get("cache_write_tokens", 0)
    fresh = max(0, usage.get("input_tokens", 0) - cached - written)       # input_tokens is the total, cache included
    return round((fresh * p.get("input", 0) + cached * p.get("cached_input", p.get("input", 0))
                  + written * p.get("cache_write", p.get("input", 0)) + usage.get("output_tokens", 0) * p.get("output", 0)) / 1_000_000, 6)


def _content(m) -> str:
    c = m.content
    return c if isinstance(c, str) else "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)


def usage_of(msg) -> tuple[str, dict]:
    """Model name and token usage of one response, in the shape `cost_of` takes."""
    um = getattr(msg, "usage_metadata", None) or {}
    raw = (getattr(msg, "response_metadata", None) or {}).get("usage") or {}
    details = um.get("input_token_details") or {}
    usage = {"input_tokens": um.get("input_tokens", 0), "output_tokens": um.get("output_tokens", 0),
             "cached_tokens": details.get("cache_read", 0) or raw.get("cache_read_input_tokens", 0) or 0,
             "cache_write_tokens": details.get("cache_creation", 0) or raw.get("cache_creation_input_tokens", 0) or 0}
    meta = getattr(msg, "response_metadata", None) or {}
    return meta.get("model_name") or meta.get("model") or "unknown", usage


class CostMeter(AsyncCallbackHandler):
    """Adds up what a model call cost, and keeps nothing else: for calls whose content must stay out of traces."""

    def __init__(self, pricing: dict):
        self.pricing, self.usd = pricing, 0.0

    async def on_llm_end(self, response, **kwargs) -> None:
        model, usage = usage_of(response.generations[0][0].message)
        self.usd = round(self.usd + cost_of(self.pricing, model, usage), 6)


class TraceHandler(AsyncCallbackHandler):
    def __init__(self, bus: TurnBus, pricing: dict, fallback_model: str = "", fast_model: str = ""):
        self.bus, self.pricing, self.fallback_model, self.fast_model = bus, pricing, fallback_model, fast_model
        self._open: dict[Any, tuple[float, list, list]] = {}

    def _role(self, model: str, tags: list) -> str:
        """What the call was for, so a reader of the timeline does not have to guess from the model name."""
        if "input-screen" in tags:
            return "input screen"
        if "grounding-check" in tags:
            return "grounding check"
        if model.endswith("-fallback") or (self.fallback_model and model.startswith(self.fallback_model)):
            return "backup model"
        if self.fast_model and model.startswith(self.fast_model):
            return "summary of earlier turns"
        return "agent"

    async def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, **kwargs) -> None:
        prompt = [{"role": m.type, "content": redact(_content(m))[:4000],
                   **({"tool_calls": [t["name"] for t in m.tool_calls]} if getattr(m, "tool_calls", None) else {})}
                  for m in messages[0]]
        self._open[run_id] = (time.perf_counter(), prompt, list(tags or []))

    async def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        t0, prompt, tags = self._open.pop(run_id, (time.perf_counter(), [], []))
        msg = response.generations[0][0].message
        model, usage = usage_of(msg)
        cached = usage["cached_tokens"]
        cost = cost_of(self.pricing, model, usage)
        u = self.bus.usage
        u["input_tokens"] += usage["input_tokens"]
        u["output_tokens"] += usage["output_tokens"]
        u["cached_tokens"] += cached
        u["cost_usd"] = round(u["cost_usd"] + cost, 6)
        u["model_calls"] += 1
        u["model"] = model
        if model.endswith("-fallback") or (self.fallback_model and model.startswith(self.fallback_model)):
            u["fallback_used"] = True
        self.bus.emit("trace.span", kind="llm", name=model, role=self._role(model, tags), ms=round((time.perf_counter() - t0) * 1000), ok=True,
                      prompt=prompt, output=redact(_content(msg))[:4000],
                      tool_calls=[{"name": t["name"], "args": t["args"]} for t in getattr(msg, "tool_calls", [])],
                      usage=usage, cost_usd=cost)

    async def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        t0, prompt, tags = self._open.pop(run_id, (time.perf_counter(), [], []))
        self.bus.emit("trace.span", kind="llm", name="model call", role=self._role("", tags), ms=round((time.perf_counter() - t0) * 1000), ok=False,
                      prompt=prompt, output=str(error)[:500])
