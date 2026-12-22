"""Shared fixtures. All articles here are SYNTHETIC test text, not real publications.

- MongoDB: mongomock (no Atlas Search, so hybrid search is replaced by a fake in pipeline tests).
- Neo4j: a recording fake `write` function; Cypher is exercised in the CI integration test.
- Claude: FakeLLM returns scripted tool outputs keyed on the passages it is shown.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import mongomock
import pytest
from mongomock.gridfs import enable_gridfs_integration

enable_gridfs_integration()  # uploaded PDFs live in GridFS

os.environ.setdefault("NORMALIZE_ONLINE", "0")
os.environ.setdefault("ROS_WEB_AUTOCREATE", "0")
os.environ["LANGSMITH_API_KEY"] = ""  # tests never trace

from app.core.config import Settings  # noqa: E402
from app.db import mongo  # noqa: E402
from app.models_ml.embedder import HashEmbedder  # noqa: E402
from app.models_ml.reranker import NoReranker  # noqa: E402
from app.services import Services  # noqa: E402

FIX = Path(__file__).parent / "fixtures"

# pymongo >= 4.11 passes sort= to bulk update ops; older mongomock does not accept it
from mongomock.collection import BulkOperationBuilder  # noqa: E402

_orig_add_update = BulkOperationBuilder.add_update


def _add_update(self, *args, sort=None, **kwargs):
    return _orig_add_update(self, *args, **kwargs)


BulkOperationBuilder.add_update = _add_update


class FakeLLM:
    answer_model = "fake-claude"
    extraction_model = "fake-claude"

    def __init__(self):
        self.calls: list[str] = []
        self.prompts: dict[str, str] = {}
        self.rewrite = "ok"
        self.in_scope = True
        self.claim_verdict = "supported"  # what verify_claims reports back for every claim

    def structured(self, system, user, *, tool_name, schema, max_tokens=4000, model=None):
        self.calls.append(tool_name)
        self.prompts[tool_name] = user
        if tool_name == "record_graph":
            return self._graph(user)
        if tool_name == "question_scope":
            return {"in_scope": self.in_scope, "subject": "test"}
        if tool_name == "question_entities":
            return {"entities": [{"name": "empagliflozin", "label": "Drug", "synonyms": []},
                                 {"name": "cardiac fibrosis", "label": "Condition", "synonyms": []}]}
        if tool_name == "answer_plan":
            return {"aspects": [{"aspect": "empagliflozin and cardiac fibrosis", "keywords": "fibrosis",
                                 "query": "empagliflozin cardiac fibrosis"}]}
        if tool_name == "verify_scope_claims":
            numeric_ids = [int(n) for n in re.findall(r"^(\d+)\. ", user, re.M)]
            check_results = [{"id": i, "verdict": self.claim_verdict, "missing_qualifier": ""} for i in numeric_ids]
            return {"checks": check_results}
        if tool_name == "verify_claims":
            claims = re.findall(r"^### (C\d+)\nCLAIM: (.*)$", user, re.M)
            verdicts = [{"id": i, "support": "no" if "UNSUPPORTED" in claim else "yes", "reason": "test"}
                        for i, claim in claims]
            return {"verdicts": verdicts}
        if tool_name == "answer":
            keys = re.findall(r"\[PMID:[^\]]+\]", user)
            first = next((k for k in keys if "900002" in k), keys[0] if keys else "")
            return {"answer_markdown": f"## Animal\n- Empagliflozin reduced cardiac fibrosis in TAC mice {first}.\n"
                                       f"- A made-up claim [PMID:123456 §Results].",
                    "conflicts": [], "insufficient_evidence": False, "gaps": []}
        raise AssertionError(tool_name)

    def complete(self, system, user, **kw):
        self.calls.append(kw.get("name", "complete"))
        self.prompts[kw.get("name", "complete")] = user
        return self.rewrite

    @staticmethod
    def _graph(user: str) -> dict:
        chunks = dict(re.findall(r'<chunk id="([^"]+)"[^>]*>\n(.*?)\n</chunk>', user, re.S))
        res = next((cid for cid, t in chunks.items() if "reduced cardiac fibrosis in TAC mice" in t), None)
        out = {"studies": [], "entities": [], "relations": []}
        if not res:
            return out
        out["studies"] = [{"ref": "S1", "type": "animal", "design": "TAC mouse model", "species": "mouse", "n": 10,
                           "chunk_id": res, "evidence": "Empagliflozin reduced cardiac fibrosis in TAC mice."},
                          {"ref": "S2", "type": "ex_vivo", "design": "Langendorff", "chunk_id": res,
                           "evidence": "this quote is not in the passage at all"}]  # must be dropped
        out["entities"] = [{"name": "empagliflozin", "label": "Drug", "synonyms": ["Jardiance"]},
                           {"name": "cardiac fibrosis", "label": "Condition", "synonyms": ["myocardial fibrosis"]},
                           {"name": "TAC mice", "label": "Population", "synonyms": []}]
        out["relations"] = [
            {"type": "TESTS", "source": "S1", "target": "empagliflozin", "chunk_id": res,
             "evidence": "Empagliflozin reduced cardiac fibrosis in TAC mice."},
            {"type": "AFFECTS", "source": "empagliflozin", "target": "cardiac fibrosis", "study_ref": "S1",
             "direction": "decrease", "chunk_id": res, "evidence": "Empagliflozin reduced cardiac fibrosis in TAC mice.",
             "confidence": 0.9},
            {"type": "AFFECTS", "source": "empagliflozin", "target": "cardiac fibrosis", "chunk_id": "nope:results:9",
             "evidence": "Empagliflozin reduced cardiac fibrosis"},  # unknown chunk: dropped
            {"type": "PARTICIPATES_IN", "source": "empagliflozin", "target": "cardiac fibrosis", "chunk_id": res,
             "evidence": "Empagliflozin reduced cardiac fibrosis in TAC mice."},  # wrong label pair: dropped
        ]
        return out


class FakeEPMC:
    """Europe PMC stand-in: one open-access full-text article and one abstract-only article."""

    def __init__(self):
        self.xml = (FIX / "jats_full.xml").read_text()

    def metadata(self, pmid=None, pmcid=None, doi=None, use_cache=True):
        if pmid == "900002" or pmcid == "PMC900002":
            return {"pmid": "900002", "pmcid": "PMC900002", "doi": "10.9999/syn.2024.002", "isOpenAccess": "Y",
                    "title": "Synthetic study: empagliflozin attenuates fibrosis after transverse aortic constriction in mice",
                    "abstractText": "Empagliflozin reduced cardiac fibrosis in mice.", "pubYear": "2024",
                    "journalInfo": {"journal": {"title": "Synthetic Journal of Cardiology"}}, "license": "cc by",
                    "meshHeadingList": {"meshHeading": [{"descriptorName": "Animals"}, {"descriptorName": "Mice"}]}}
        if pmid == "900001":
            return {"pmid": "900001", "isOpenAccess": "N", "title": "Synthetic trial: empagliflozin in HFrEF",
                    "abstractText": "We randomised 3730 patients with heart failure to empagliflozin or placebo. "
                                    "Empagliflozin reduced cardiovascular death.", "pubYear": "2025",
                    "pubTypeList": {"pubType": ["Randomized Controlled Trial"]}}
        return None

    def fulltext_xml(self, pmcid, pmid, use_cache=True):
        return self.xml if pmcid == "PMC900002" else None


class FakeGraph:
    def __init__(self):
        self.writes: list[tuple[str, dict]] = []

    def write(self, cypher, **params):
        self.writes.append((cypher, params))

    def read(self, cypher, **params):
        if "queryNodes" in cypher:
            return [{"id": "LOCAL:drug:empagliflozin", "label": "Drug", "name": "empagliflozin", "score": 2.0}]
        if "SUPPORTED_BY" in cypher:
            return [{"pmid": "900002", "study_id": "900002:S1", "study_type": "animal", "design": "TAC", "species": "mouse",
                     "n": 10, "chunk_ids": ["900002:results:0"], "via": ["TESTS"]}]
        if "AFFECTS" in cypher:
            return [{"source": "empagliflozin", "source_label": "Drug", "rel": "AFFECTS", "target": "cardiac fibrosis",
                     "target_label": "Condition", "direction": "decrease", "effect_size": None, "p_value": None,
                     "pmid": "900002", "chunk_id": "900002:results:0", "confidence": 0.9, "study_type": "animal",
                     "evidence": "Empagliflozin reduced cardiac fibrosis in TAC mice."}]
        if "count(" in cypher:
            return [{"c": len(self.writes)}]
        return []


@pytest.fixture
def settings(tmp_path):
    return Settings(embed_backend="hash", embed_dim=64, embed_model="hash", rerank_backend="none",
                    anthropic_api_key="x", claude_model="fake-claude", raw_dir=str(tmp_path / "raw"),
                    reports_dir=str(tmp_path / "reports"), pdf_dir=str(tmp_path / "pdfs"), max_articles=200,
                    chunk_min_tokens=20, chunk_max_tokens=60)


@pytest.fixture
def ingested(svc, monkeypatch):
    """A small ingested corpus (one full-text article, one abstract-only) with hybrid search faked, since
    mongomock has no Atlas Search. Shared by the answer-quality and accuracy-check tests."""
    from test_pipeline import target

    from app.ingestion.pipeline import Ingestor
    from app.retrieval import pipeline as rp

    def hybrid(db, query, qvec, filters=None, limit=60, **kw):
        docs = list(db[mongo.CHUNKS].find(rp._mongo_post_filter(filters or {})))
        for d in docs:
            d.pop("embedding", None)
            d["score"] = 1.0
        return {"chunks": docs[:limit], "mode": "test", "vector": [], "text": []}
    monkeypatch.setattr(rp, "hybrid_search", hybrid)
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    import app.services as services
    monkeypatch.setattr(services, "_default", svc)
    return svc


@pytest.fixture
def svc(settings):
    g = FakeGraph()
    s = Services(settings=settings, db=mongomock.MongoClient(tz_aware=True)["researchos_v2_test"], llm=FakeLLM(),
                 embedder=HashEmbedder(64), reranker=NoReranker(), graph_write=g.write, graph_read=g.read,
                 epmc=FakeEPMC())
    from app.graph.normalizer import Normalizer
    s._norm = Normalizer(None, online=False)
    s.fake_graph = g
    return s
