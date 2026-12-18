"""Model prices and a running spend meter.

Prices are USD per 1M tokens (list prices, Dec 2026). Check them against the providers' pricing pages and
override any of them without a code change: MODEL_PRICES='{"model-id": [input, output], ...}'.
Claude Haiku 5.5 has a second tier for prompts over 100K input tokens; the answer path is kept below it by
CONTEXT_TOKEN_BUDGET, and `cost()` applies the higher tier if a call ever crosses it.

The meter is a process-wide running total. An ingestion job reads it at the start and stops once its own
share passes MAX_JOB_COST_USD. Questions asked while a job runs also count, so the cap errs on the safe side.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager

log = logging.getLogger(__name__)

# model -> (input $/1M, output $/1M)
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (3.00, 15.00),   # only for the --compare eval against the old setup
    "gemini-embedding-2": (0.20, 0.0),
}
LONG_PROMPT_PRICES: dict[str, tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),  # (threshold, input, output) for prompts over the threshold
}


def prices() -> dict[str, tuple[float, float]]:
    out = dict(DEFAULT_PRICES)
    raw = os.environ.get("MODEL_PRICES", "").strip()
    if raw:
        try:
            out.update({k: (float(v[0]), float(v[1])) for k, v in json.loads(raw).items()})
        except Exception:
            log.warning("MODEL_PRICES is not valid JSON of {model: [input, output]}; using defaults")
    return out


def cost(model: str, input_tokens: int, output_tokens: int = 0) -> float | None:
    """USD for one call, or None when the model has no known price (set MODEL_PRICES for it)."""
    p = prices().get(model)
    if p is None:
        return None
    tier = LONG_PROMPT_PRICES.get(model)
    if tier and input_tokens > tier[0]:
        p = tier[1:]
    return (input_tokens * p[0] + output_tokens * p[1]) / 1_000_000


class _Meter:
    """Running spend (USD) plus, for per-question reporting, tokens and calls per step."""

    def __init__(self):
        self._lock = threading.Lock()
        self.total = 0.0
        self.input_tokens = self.output_tokens = self.calls = 0
        self.steps: dict[str, dict] = {}

    def add(self, usd: float | None, step: str | None = None, model: str = "", input_tokens: int = 0,
            output_tokens: int = 0) -> None:
        with self._lock:
            self.total += usd or 0.0
            self.calls += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            if step:
                st = self.steps.setdefault(step, {"model": model, "calls": 0, "input_tokens": 0, "output_tokens": 0,
                                                  "cost_usd": 0.0})
                st["calls"] += 1
                st["input_tokens"] += input_tokens
                st["output_tokens"] += output_tokens
                st["cost_usd"] += usd or 0.0

    def summary(self) -> dict:
        with self._lock:
            return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                    "total_tokens": self.input_tokens + self.output_tokens, "cost_usd": round(self.total, 6),
                    "steps": {k: {**v, "cost_usd": round(v["cost_usd"], 6)} for k, v in self.steps.items()}}


meter = _Meter()
_tracker: contextvars.ContextVar[_Meter | None] = contextvars.ContextVar("cost_tracker", default=None)


@contextmanager
def track() -> Iterator[_Meter]:
    """Spend of the calls made inside the block, in this thread (used for the per-question eval cost)."""
    m = _Meter()
    tok = _tracker.set(m)
    try:
        yield m
    finally:
        _tracker.reset(tok)


def record(model: str, input_tokens: int, output_tokens: int = 0, step: str | None = None,
           billed_input_tokens: int | None = None) -> float | None:
    """Count one model call. `input_tokens` is what was sent; `billed_input_tokens` (when given) is the
    cache-weighted count the price applies to."""
    usd = cost(model, input_tokens if billed_input_tokens is None else billed_input_tokens, output_tokens)
    meter.add(usd, step, model, input_tokens, output_tokens)
    t = _tracker.get()
    if t is not None:
        t.add(usd, step, model, input_tokens, output_tokens)
    return usd
