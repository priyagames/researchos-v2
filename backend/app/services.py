"""Lazily built shared components (Mongo db, Neo4j writer, LLM, embedder, reranker).

The API, ingestion jobs, CLI and eval all use one `Services` object. Tests inject fakes.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .core.config import Settings, get_settings


class Services:
    def __init__(self, settings: Settings | None = None, db=None, llm=None, embedder=None, reranker=None,
                 graph_write: Callable[..., Any] | None = None, graph_read: Callable[..., list] | None = None,
                 epmc=None, normalizer=None, graph_write_many: Callable[..., Any] | None = None):
        self._settings, self._db, self._llm, self._embedder, self._reranker = settings, db, llm, embedder, reranker
        self._gw, self._gr, self._epmc, self._norm = graph_write, graph_read, epmc, normalizer
        self._resolver = None
        self._gwm = graph_write_many
        self._gw_injected = graph_write is not None

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = get_settings()
        return self._settings

    @property
    def db(self):
        if self._db is None:
            from .db import mongo
            self._db = mongo.db()
        return self._db

    @property
    def llm(self):
        if self._llm is None:
            from .core.llm import get_llm
            self._llm = get_llm()
        return self._llm

    @property
    def embedder(self):
        if self._embedder is None:
            from .models_ml.embedder import CachedEmbedder, get_embedder
            emb = get_embedder()
            if self.settings.embed_cache:
                from .db import mongo
                emb = CachedEmbedder(emb, self.db[mongo.EMBED_CACHE])
            self._embedder = emb
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from .models_ml.reranker import build_reranker
            # share this Services' LLM, so a test or the --compare eval swaps the reranker model with it
            llm_based = self.settings.rerank_backend == "llm"
            store = None
            if llm_based and self.settings.decision_cache:
                from .core.decisions import COLLECTION
                store = self.db[COLLECTION]
            self._reranker = build_reranker(self.settings, llm=self.llm if llm_based else None, store=store)
        return self._reranker

    @property
    def graph_write(self):
        if self._gw is None:
            from .db import neo4j
            self._gw = neo4j.write
        return self._gw

    @property
    def graph_write_many(self):
        if self._gwm is None and not self._gw_injected:  # real Neo4j: transactional batch
            from .db import neo4j
            self._gwm = neo4j.write_many
        return self._gwm  # None with an injected graph_write (tests): writer falls back to single statements

    @property
    def graph_read(self):
        if self._gr is None:
            from .db import neo4j
            self._gr = neo4j.run
        return self._gr

    @property
    def epmc(self):
        if self._epmc is None:
            from .ingestion.europepmc import EuropePMC
            self._epmc = EuropePMC(self.settings.raw_dir, self.settings.contact_email)
        return self._epmc

    @property
    def resolver(self):
        """NCBI id conversion, for turning a DOI found in an uploaded PDF into a PMID."""
        if self._resolver is None:
            from .ingestion.id_resolver import IdResolver
            self._resolver = IdResolver(self.settings.contact_email)
        return self._resolver

    @property
    def normalizer(self):
        if self._norm is None:
            from .graph.normalizer import Normalizer
            self._norm = Normalizer(self.db["entity_cache"])
        return self._norm


_default: Services | None = None


def get_services() -> Services:
    global _default
    if _default is None:
        _default = Services()
    return _default
