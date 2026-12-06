"""Circuit breaker for the primary model.

Sits between the fallback and retry middleware. After `threshold` consecutive failed calls (each already
retried), calls to the primary fail immediately for `cooldown_s`, so the fallback model answers without
the customer waiting through a timeout on every turn. After the cooldown one call is let through; success
closes the breaker, failure opens it again.
"""
from __future__ import annotations

import time

from langchain.agents.middleware import AgentMiddleware


class CircuitOpen(RuntimeError):
    pass


class BreakerMiddleware(AgentMiddleware):
    def __init__(self, primary, threshold: int = 3, cooldown_s: float = 30.0, clock=time.monotonic):
        super().__init__()
        self.primary, self.threshold, self.cooldown_s, self.clock = primary, threshold, cooldown_s, clock
        self.failures, self.open_until = 0, 0.0

    @property
    def state(self) -> str:
        if self.failures < self.threshold:
            return "closed"
        return "open" if self.clock() < self.open_until else "half-open"

    async def awrap_model_call(self, request, handler):
        if request.model is not self.primary:      # the fallback model is never short-circuited
            return await handler(request)
        if self.state == "open":
            raise CircuitOpen("primary model paused after repeated failures")
        try:
            result = await handler(request)
        except Exception:
            self.failures += 1
            if self.failures >= self.threshold:
                self.open_until = self.clock() + self.cooldown_s
            raise
        self.failures = 0
        return result
