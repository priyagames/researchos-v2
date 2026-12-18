"""LangSmith tracing for every stage (ingest, extract, embed, retrieve, rerank, generate).

`span(name, **meta)` opens a LangSmith run when LANGSMITH_API_KEY is set and LANGSMITH_TRACING is on, and is a
no-op otherwise, so tracing can never break the pipeline. `generation(...)` / `embedding(...)` record a model
call; `update(usage_details=...)` attaches token counts and the cost from core/pricing.py, so LangSmith shows
spend per question and per article even for models missing from its own price list.
Metadata is kept small: ids, counts and timings. No article full text and no secrets are sent.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from . import pricing
from .config import get_settings

log = logging.getLogger(__name__)


@lru_cache
def client():
    s = get_settings()
    key = s.langsmith_api_key.get_secret_value()
    if not (key and s.langsmith_tracing):
        return None
    try:
        from langsmith import Client
        return Client(api_key=key, api_url=s.langsmith_endpoint or None)
    except Exception:  # optional dependency or bad config: tracing off, app keeps working
        log.warning("LangSmith unavailable; tracing disabled")
        return None


class _NoSpan:
    trace_id: str | None = None

    def update(self, **_: Any) -> None:
        pass


class _Run:
    """Adapter keeping the old `update(metadata=..., usage_details=..., output=...)` call shape."""

    def __init__(self, rt, model: str | None = None):
        self._rt, self._model = rt, model
        self.trace_id = str(rt.trace_id) if rt is not None else None
        self._outputs: dict[str, Any] = {}

    def update(self, metadata: dict | None = None, usage_details: dict | None = None, output: Any = None,
               **_: Any) -> None:
        try:
            if metadata:
                self._rt.add_metadata(metadata)
            if output is not None:
                self._outputs.update(output if isinstance(output, dict) else {"output": output})
            if usage_details is not None:
                tin, tout = int(usage_details.get("input", 0)), int(usage_details.get("output", 0))
                usage: dict[str, Any] = {"input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout}
                usd = pricing.cost(self._model or "", tin, tout)
                if usd is not None:  # LangSmith shows these instead of looking the model up in its own price table
                    in_usd = pricing.cost(self._model or "", tin, 0) or 0.0  # same prompt-length tier as usd
                    usage.update(input_cost=in_usd, output_cost=max(usd - in_usd, 0.0), total_cost=usd)
                self._outputs["usage_metadata"] = usage
        except Exception:
            pass

    def _finish(self):
        if self._outputs:
            try:
                self._rt.add_outputs(self._outputs)
            except Exception:
                pass


@contextmanager
def _run(name: str, run_type: str, model: str | None, metadata: dict[str, Any]) -> Iterator[Any]:
    c = client()
    if c is None:
        yield _NoSpan()
        return
    s = get_settings()
    meta = dict(metadata)
    if model:
        meta.update(ls_model_name=model, ls_provider="google" if model.startswith("gemini") else "anthropic")
    t0 = time.time()
    try:
        import langsmith as ls
        ctx = ls.tracing_context(enabled=True, client=c, project_name=s.langsmith_project)
        ctx.__enter__()
    except Exception:
        yield _NoSpan()
        return
    try:
        with ls.trace(name, run_type=run_type, metadata=meta, client=c, project_name=s.langsmith_project) as rt:
            run = _Run(rt, model)
            try:
                yield run
            finally:
                run.update(metadata={"latency_s": round(time.time() - t0, 3)})
                run._finish()
    finally:
        ctx.__exit__(None, None, None)


@contextmanager
def span(name: str, **metadata: Any) -> Iterator[Any]:
    with _run(name, "chain", None, metadata) as r:
        yield r


@contextmanager
def generation(name: str, model: str, **metadata: Any) -> Iterator[Any]:
    with _run(name, "llm", model, metadata) as r:
        yield r


@contextmanager
def embedding(name: str, model: str, **metadata: Any) -> Iterator[Any]:
    with _run(name, "embedding", model, metadata) as r:
        yield r


def current_trace_id() -> str | None:
    if client() is None:
        return None
    try:
        from langsmith.run_helpers import get_current_run_tree
        rt = get_current_run_tree()
        return str(rt.trace_id) if rt is not None else None
    except Exception:
        return None


def flush() -> None:
    c = client()
    if c is not None:
        try:
            c.flush()
        except Exception:
            pass
