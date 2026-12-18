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
    def __init__(self):
        self._lock = threading.Lock()
        self.total = 0.0

    def add(self, usd: float | None) -> None:
        if usd:
            with self._lock:
                self.total += usd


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


def record(model: str, input_tokens: int, output_tokens: int = 0) -> float | None:
    usd = cost(model, input_tokens, output_tokens)
    meter.add(usd)
    t = _tracker.get()
    if t is not None:
        t.add(usd)
    return usd
