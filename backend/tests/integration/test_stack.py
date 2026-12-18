"""Integration test against a real stack (MongoDB Atlas Local + Neo4j). CI starts both as service
containers; run with RUN_INTEGRATION=1.

Ingests 5 synthetic fixture articles, then checks chunks, vectors, Atlas search indexes, the Neo4j graph
(with provenance) and a full /api/ask round trip. Embeddings are hash vectors and Claude is the FakeLLM,
so no model download or API key is needed.
"""
from __future__ import annotations

import os
import time

import pytest

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 with the stack running")]


class MultiEPMC:
    """Five synthetic articles derived from the fixture, each with its own PMID."""

    def __init__(self, base_xml):
        self.base = base_xml
        self.pmids = [str(910000 + i) for i in range(5)]

    def _xml(self, pmid):
        return self.base.replace("900002", pmid)

    def metadata(self, pmid=None, pmcid=None, doi=None, use_cache=True):
        if pmid not in self.pmids:
            return None
        return {"pmid": pmid, "pmcid": f"PMC{pmid}", "isOpenAccess": "Y", "title": f"Synthetic article {pmid}",
                "abstractText": "Empagliflozin reduced cardiac fibrosis in mice.", "pubYear": "2024"}

    def fulltext_xml(self, pmcid, pmid, use_cache=True):
        return self._xml(pmid)


def test_stack_end_to_end(tmp_path):
    from app.core.config import Settings
    from app.db import bootstrap, mongo, neo4j
    from app.generation.answer import answer_question
    from app.graph.normalizer import Normalizer
    from app.ingestion.corpus_check import CorpusEntry
    from app.ingestion.pipeline import Ingestor
    from app.models_ml.embedder import HashEmbedder
    from app.models_ml.reranker import NoReranker
    from app.services import Services

    from conftest import FIX, FakeLLM

    s = Settings(mongodb_db="researchos_v2_it", embed_dim=64, embed_backend="hash", embed_model="hash",
                 rerank_backend="none", raw_dir=str(tmp_path / "raw"), reports_dir=str(tmp_path / "rep"),
                 chunk_min_tokens=20, chunk_max_tokens=60)
    mongo.client().drop_database("researchos_v2_it")
    db = mongo.client()["researchos_v2_it"]
    neo4j.write("MATCH (n) DETACH DELETE n")
    epmc = MultiEPMC((FIX / "jats_full.xml").read_text())
    svc = Services(settings=s, db=db, llm=FakeLLM(), embedder=HashEmbedder(64), reranker=NoReranker(),
                   graph_write=neo4j.write, graph_read=neo4j.run, epmc=epmc)
    svc._norm = Normalizer(None, online=False)

    import app.db.bootstrap as b
    b.get_settings = lambda: s  # bootstrap reads EMBED_DIM from settings
    rep = bootstrap.bootstrap_mongo(db, wait=True)
    assert "chunk_vec" in rep["search_indexes"]
    bootstrap.bootstrap_neo4j()

    targets = [CorpusEntry(i, None, None, p, None, None, None, "none", "pending", None, ["Q6"], None, "it")
               for i, p in enumerate(epmc.pmids, 1)]
    summary = Ingestor(svc).run(targets)
    assert summary["articles_by_status"] == {"graphed": 5}
    assert db[mongo.CHUNKS].count_documents({"embedding": {"$ne": None}}) == summary["chunks_total"] > 5
    assert summary["neo4j"]["nodes"] > 0

    rels = neo4j.run("MATCH ()-[r:AFFECTS]->() RETURN r.pmid AS pmid, r.chunk_id AS c, r.extracted_by AS by")
    assert len(rels) == 5 and all(r["c"] and r["by"] for r in rels)
    Ingestor(svc).run(targets, force=True)  # idempotent graph
    assert len(neo4j.run("MATCH ()-[r:AFFECTS]->() RETURN r")) == 5

    time.sleep(5)  # let Atlas Local sync the new documents into the search indexes
    res = answer_question(svc, "Does empagliflozin reduce cardiac fibrosis in mice?")
    assert res.citations and res.retrieval_mode in ("rankFusion", "python_rrf")
    assert res.graph_facts
