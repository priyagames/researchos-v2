"""Reranking without a self-hosted cross-encoder.

RERANK_BACKEND:
- llm: ONE call to the cheap LLM per question (RERANK_MODEL, default the extraction model: claude-haiku-5-5).
  The candidate pool, each passage cut to ~RERANK_CHUNK_TOKENS, is scored 0-10 for how directly it answers the
  question. If the call fails, the fused order is kept (same as `none`) and the failure is recorded in the trace.
- none: keep the fused order (useful to measure recall before vs after rerank).

Scores are saved per (model, question, passage) in MongoDB (`decision_cache`, see core/decisions.py) as well as
in-process, so the same question ranks the same passages the same way on every run and costs nothing the second
time. Claude's API no longer takes a temperature, so this is what makes paper selection reproducible.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from contextvars import ContextVar
from functools import lru_cache
from typing import Protocol

from ..core.config import Settings, get_settings
from ..core.tracing import span

log = logging.getLogger(__name__)

rerank_status: ContextVar[dict | None] = ContextVar("rerank_status", default=None)

def rerank_status_now() -> dict:
    return dict(rerank_status.get() or {})


class Reranker(Protocol):
    name: str

    def score(self, query: str, docs: Sequence[str]) -> list[float]: ...


SYSTEM = (
    "You rank passages from biomedical research articles by how directly each one helps answer a research "
    "question. Score every passage from 0 to 10: 10 = reports findings, data or methods that directly answer the "
    "question; 5 = relevant background or a related population/model; 0 = unrelated. Direct evidence from human, "
    "animal, ex vivo and in vitro studies all counts as relevant. Judge only from the passage text.")

SCHEMA = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "score": {"type": "number"}},
        "required": ["id", "score"]}}},
    "required": ["scores"],
}


def _clip(text: str, tokens: int) -> str:
    words = text.split()
    limit = max(20, int(tokens * 0.75))  # ~0.75 words per token
    return " ".join(words[:limit]) + (" …" if len(words) > limit else "")


class LLMReranker:
    def __init__(self, llm, model: str, chunk_tokens: int = 300, cache_size: int = 20000, store=None):
        self._llm, self.name, self._tokens, self._store = llm, model, chunk_tokens, store
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._max, self._lock = cache_size, threading.Lock()

    @staticmethod
    def _h(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def score(self, query, docs):
        docs = list(docs)
        if not docs:
            return []
        from ..core import decisions
        qn = decisions.norm_question(query)
        qh = self._h(qn)
        keys = [(qh, self._h(d)) for d in docs]
        with self._lock:
            cached = {k: self._cache[k] for k in keys if k in self._cache}
        stored_key = {k: decisions.key("rerank", self.name, qn, k[1]) for k in keys if k not in cached}
        if stored_key:
            got_stored = decisions.get_many(self._store, list(stored_key.values()))
            for k, sk in stored_key.items():
                if sk in got_stored:
                    cached[k] = float(got_stored[sk])
        todo = [i for i, k in enumerate(keys) if k not in cached]
        rerank_status.set({"backend": "llm", "model": self.name, "api_calls": 0,
                           "cache_hits": len(keys) - len(todo), "cache_only": len(todo) == 0})
        if todo:
            passages = "\n\n".join(f"[{n}] {_clip(docs[i], self._tokens)}" for n, i in enumerate(todo))
            user = (f"Question: {query}\n\nPassages:\n{passages}\n\n"
                    f"Return a score for every passage id from 0 to {len(todo) - 1}.")
            rerank_status.set({"backend": "llm", "model": self.name, "api_calls": 1,
                               "cache_hits": len(keys) - len(todo), "cache_only": False})
            out = self._llm.structured(SYSTEM, user, tool_name="rerank_scores", schema=SCHEMA,
                                       max_tokens=60 + 16 * len(todo), model=self.name)
            got: dict[int, float] = {}
            for row in out.get("scores") or []:
                try:
                    got[int(row["id"])] = float(row["score"])
                except (KeyError, TypeError, ValueError):
                    continue
            new: dict[str, float] = {}
            with self._lock:
                for n, i in enumerate(todo):
                    s = got.get(n, -1.0)  # an id the model skipped sinks below every scored passage
                    cached[keys[i]] = s
                    self._cache[keys[i]] = s
                    if n in got:  # only real scores are saved; a skipped id is retried next time
                        new[decisions.key("rerank", self.name, qn, keys[i][1])] = s
                    if len(self._cache) > self._max:
                        self._cache.popitem(last=False)
            decisions.put_many(self._store, "rerank", new)
        # tie-break on the fused order so equal scores keep retrieval's ranking
        n = len(docs)
        return [cached[k] + (n - i) * 1e-6 for i, k in enumerate(keys)]


class NoReranker:
    name = "none"

    def score(self, query, docs):
        rerank_status.set({"backend": "none", "model": "none", "api_calls": 0,
                           "cache_hits": 0, "cache_only": False})
        return [float(-i) for i in range(len(docs))]  # preserves input order


class TracedReranker:
    def __init__(self, inner: Reranker):
        self.inner, self.name = inner, inner.name

    def score(self, query, docs):
        with span("rerank", model=self.name, n=len(docs)) as sp:
            try:
                result = self.inner.score(query, docs)
                return result
            except Exception as exc:  # never fail a question because reranking failed
                log.warning("rerank failed (%s); keeping fused order", exc)
                sp.update(metadata={"rerank_failed": type(exc).__name__, "fallback": "fused order"})
                rerank_status.set({"backend": "llm", "model": self.name, "api_calls": 0,
                                   "cache_hits": 0, "cache_only": False, "failed": type(exc).__name__})
                return NoReranker().score(query, docs)


def build_reranker(s: Settings, llm=None, store=None) -> Reranker:
    b = s.rerank_backend
    if b == "none":
        return NoReranker()
    if b == "llm":
        if llm is None:
            from ..core.llm import get_llm
            llm = get_llm()
        return TracedReranker(LLMReranker(llm, s.effective_rerank_model, s.rerank_chunk_tokens, store=store))
    raise ValueError(f"unknown RERANK_BACKEND={b!r} (llm | none)")


@lru_cache
def get_reranker() -> Reranker:
    return build_reranker(get_settings())
