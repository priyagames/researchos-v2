"""Embeddings through the Gemini API (no self-hosted models).

Backends (EMBED_BACKEND):
- gemini: gemini-embedding-2 at EMBED_DIM (768 by default).
  * gemini-embedding-2 merges a plain list of inputs into ONE embedding, so every text is sent as its own
    `Content` object to get one vector per text.
  * It does not take `task_type`; the task goes into the text. Chunks use the document format
    "title: {title} | text: {content}" (built by ingestion.pipeline.embed_header; plain texts get "title: none"),
    questions use "task: question answering | query: {question}".
  * Vectors are L2-normalized here as well (the API already normalizes truncated sizes; this is a no-op then).
- hash: deterministic, offline; tests only, not semantically meaningful.

`CachedEmbedder` (wired in services.py) stores each vector under sha256(model + dim + kind + text), so
re-ingesting the same PDF or re-running an eval does not pay for the same embedding twice.
The dimension always comes from EMBED_DIM and is checked against what the API returns.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import lru_cache
from typing import Protocol

from ..core import pricing
from ..core.config import Settings, get_settings
from ..core.tracing import embedding

log = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: Sequence[str], *, kind: str = "document") -> list[list[float]]: ...


def _check(name: str, got: int, want: int) -> None:
    if got != want:
        raise RuntimeError(f"{name} produces {got}-d vectors but EMBED_DIM={want}")


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class GeminiEmbedder:
    QUERY_FORMAT = "task: question answering | query: {}"
    DOC_FORMAT = "title: none | text: {}"

    def __init__(self, api_key: str, model: str, dim: int, batch_size: int = 50, client=None,
                 max_wait_s: float = 300, sleep=time.sleep):
        from google.genai import types
        self._types = types
        if client is None:
            from google import genai
            if not api_key:
                raise RuntimeError("EMBED_BACKEND=gemini needs GEMINI_API_KEY")
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=6)))
        self._c = client
        self.dim, self.name, self.batch_size = dim, model, max(1, min(batch_size, 100))
        self.max_wait_s, self._sleep = max_wait_s, sleep

    @staticmethod
    def _retry_delay(exc) -> float | None:
        """Seconds Gemini asks us to wait (RetryInfo.retryDelay, e.g. "23s"), if it says."""
        try:
            for d in (exc.details or {}).get("error", {}).get("details", []):
                if "RetryInfo" in d.get("@type", "") and d.get("retryDelay"):
                    return float(str(d["retryDelay"]).rstrip("s"))
        except Exception:
            pass
        return None

    def _call(self, contents, cfg):
        """Rate limits (429 RESOURCE_EXHAUSTED, typical on the free tier) are waited out, as Gemini asks, for up
        to max_wait_s in total; then the error is raised with a hint. Re-running the job is cheap: vectors that
        were already made are cached."""
        waited, attempt = 0.0, 0
        while True:
            try:
                return self._c.models.embed_content(model=self.name, contents=contents, config=cfg)
            except Exception as exc:
                if getattr(exc, "code", None) != 429:
                    raise
                delay = self._retry_delay(exc) or min(60.0, 5.0 * 2 ** attempt)
                if waited + delay > self.max_wait_s:
                    asked = self._retry_delay(exc)
                    why = (f"Gemini asked to wait {int(asked)}s, longer than EMBED_MAX_WAIT_S={int(self.max_wait_s)}s: "
                           "usually the free tier's DAILY quota is used up" if asked and asked > self.max_wait_s
                           else f"still rate-limited after waiting {int(waited)}s")
                    raise RuntimeError(
                        f"Gemini 429 RESOURCE_EXHAUSTED ({why}). Enable billing for this API key in AI Studio "
                        "(or wait for the quota to reset), then upload the same PDF again: chunks already embedded "
                        "are cached and not paid for again.") from exc
                log.warning("Gemini 429 rate limit: waiting %.0fs before retrying (%d texts)", delay, len(contents))
                self._sleep(delay)
                waited += delay
                attempt += 1

    def format(self, text: str, kind: str) -> str:
        if kind == "query":
            return self.QUERY_FORMAT.format(text)
        return text if text.startswith("title: ") else self.DOC_FORMAT.format(text)

    def embed(self, texts, *, kind="document"):
        texts = list(texts)
        out: list[list[float]] = []
        types = self._types
        cfg = types.EmbedContentConfig(output_dimensionality=self.dim)
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            # one Content per text -> one embedding per text (a plain list would be merged into one embedding)
            contents = [types.Content(parts=[types.Part.from_text(text=self.format(t, kind))]) for t in batch]
            resp = self._call(contents, cfg)
            vecs = [list(e.values) for e in resp.embeddings]
            if len(vecs) != len(batch):
                raise RuntimeError(f"{self.name} returned {len(vecs)} vectors for {len(batch)} texts")
            for v in vecs:
                _check(self.name, len(v), self.dim)
            out.extend(_unit(v) for v in vecs)
        return out


class HashEmbedder:
    """Character-trigram hashing. Tests and CI only."""

    def __init__(self, dim: int = 256):
        self.dim, self.name = dim, "hash"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        t = f"  {re.sub(r'[^a-z0-9 ]', ' ', text.lower())}  "
        for i in range(len(t) - 2):
            v[int(hashlib.md5(t[i:i + 3].encode()).hexdigest()[:8], 16) % self.dim] += 1.0
        return _unit(v)

    def embed(self, texts, *, kind="document"):
        return [self._vec(t) for t in texts]


class TracedEmbedder:
    """One LangSmith embedding run per call, with an estimated token count and cost (the Gemini API does not
    report token usage for embeddings, so tokens are estimated as characters / 4)."""

    def __init__(self, inner: Embedder):
        self.inner, self.dim, self.name = inner, inner.dim, inner.name

    def embed(self, texts, *, kind="document"):
        texts = list(texts)
        with embedding("embed", self.name, kind=kind, n=len(texts)) as run:
            vecs = self.inner.embed(texts, kind=kind)
            tokens = sum(approx_tokens(t) for t in texts)
            if self.name != "hash":
                pricing.record(self.name, tokens, step="embed_" + kind)
            run.update(usage_details={"input": tokens, "output": 0})
            return vecs


class CachedEmbedder:
    """Mongo-backed cache in front of any embedder; only the texts not seen before reach the API."""

    def __init__(self, inner: Embedder, collection):
        self.inner, self.dim, self.name, self._col = inner, inner.dim, inner.name, collection

    def key(self, text: str, kind: str) -> str:
        return hashlib.sha256(f"{self.name}|{self.dim}|{kind}|{text}".encode()).hexdigest()

    def embed(self, texts, *, kind="document"):
        from ..db.mongo import from_stored_vector, to_stored_vector
        texts = list(texts)
        keys = [self.key(t, kind) for t in texts]
        found = {d["_id"]: from_stored_vector(d["v"]) for d in self._col.find({"_id": {"$in": list(set(keys))}})}
        missing = [i for i, k in enumerate(keys) if found.get(k) is None]
        if missing:
            todo = list(dict.fromkeys(keys[i] for i in missing))
            text_of = {keys[i]: texts[i] for i in missing}
            vecs = self.inner.embed([text_of[k] for k in todo], kind=kind)
            now = datetime.now(UTC)
            for k, v in zip(todo, vecs, strict=True):
                found[k] = v
                self._col.update_one({"_id": k}, {"$set": {"v": to_stored_vector(v), "model": self.name,
                                                           "dim": self.dim, "at": now}}, upsert=True)
        return [found[k] for k in keys]


def build_embedder(s: Settings) -> Embedder:
    b = s.embed_backend
    if b == "hash":
        inner: Embedder = HashEmbedder(s.embed_dim)
    elif b == "gemini":
        inner = GeminiEmbedder(s.gemini_api_key.get_secret_value(), s.embed_model, s.embed_dim, s.embed_batch_size,
                               max_wait_s=s.embed_max_wait_s)
    else:
        raise ValueError(f"unknown EMBED_BACKEND={b!r} (gemini | hash)")
    return TracedEmbedder(inner)


@lru_cache
def get_embedder() -> Embedder:
    return build_embedder(get_settings())
