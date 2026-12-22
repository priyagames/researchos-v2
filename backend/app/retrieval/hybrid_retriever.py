"""Hybrid chunk retrieval in MongoDB Atlas: vector ($vectorSearch on `chunk_vec`) + BM25 ($search on
`chunk_text`), fused with `$rankFusion` when the cluster supports it, otherwise run separately and
fused with RRF (k=60) in Python. Which path ran is reported in `mode` (and traced)."""
from __future__ import annotations

import logging
from typing import Any

from pymongo.errors import OperationFailure

from ..core.tracing import span
from ..db import mongo
from .fusion import rrf

log = logging.getLogger(__name__)
PROJECT = {"embedding": 0}
_rank_fusion_supported: bool | None = None


def mql_filter(f: dict | None) -> dict:
    f = f or {}
    out: dict[str, Any] = {}
    if f.get("pmids"):
        out["pmid"] = {"$in": list(f["pmids"])}
    if f.get("study_types"):
        out["study_type"] = {"$in": list(f["study_types"])}
    if f.get("sections"):
        out["section"] = {"$in": list(f["sections"])}
    yr = {}
    if f.get("year_from"):
        yr["$gte"] = int(f["year_from"])
    if f.get("year_to"):
        yr["$lte"] = int(f["year_to"])
    if yr:
        out["year"] = yr
    if f.get("full_text_only"):
        out["full_text_available"] = True
    return out


def search_filter(f: dict | None) -> list[dict]:
    f = f or {}
    clauses: list[dict] = []
    for key, path in (("pmids", "pmid"), ("study_types", "study_type"), ("sections", "section")):
        if f.get(key):
            clauses.append({"in": {"path": path, "value": list(f[key])}})
    yr = {}
    if f.get("year_from"):
        yr["gte"] = int(f["year_from"])
    if f.get("year_to"):
        yr["lte"] = int(f["year_to"])
    if yr:
        clauses.append({"range": {"path": "year", **yr}})
    return clauses


def _vector_stage(qvec, flt, num_candidates, limit):
    st = {"index": "chunk_vec", "path": "embedding", "queryVector": qvec, "numCandidates": num_candidates, "limit": limit}
    if flt:
        st["filter"] = flt
    return {"$vectorSearch": st}


def _search_stage(q, clauses):
    text = {"text": {"query": q, "path": "text"}}
    if clauses:
        return {"$search": {"index": "chunk_text", "compound": {"must": [text], "filter": clauses}}}
    return {"$search": {"index": "chunk_text", **text}}


def hybrid_search(db, query: str, qvec: list[float], filters: dict | None = None, limit: int = 60,
                  per_pipeline: int = 100, num_candidates: int = 400) -> dict:
    """Returns {"chunks": [...ranked docs with score...], "mode": "rankFusion"|"python_rrf", "vector": ids, "text": ids}."""
    global _rank_fusion_supported
    coll = db[mongo.CHUNKS]
    flt, clauses = mql_filter(filters), search_filter(filters)
    with span("hybrid_search", filtered=bool(flt), limit=limit) as sp:
        if _rank_fusion_supported is not False:
            pipeline = [
                {"$rankFusion": {"input": {"pipelines": {
                    "vector": [_vector_stage(qvec, flt, num_candidates, per_pipeline)],
                    "text": [_search_stage(query, clauses), {"$limit": per_pipeline}],
                }}, "scoreDetails": True}},
                {"$limit": limit},
                {"$addFields": {"score": {"$meta": "score"}}}, {"$project": PROJECT},
            ]
            try:
                docs = list(coll.aggregate(pipeline))
                _rank_fusion_supported = True
                if docs:
                    sp.update(metadata={"mode": "rankFusion", "n": len(docs)})
                    return {"chunks": docs, "mode": "rankFusion", "vector": [], "text": []}
                log.info("$rankFusion returned no candidates; retrying vector and text search separately")
            except OperationFailure as exc:
                log.info("$rankFusion unavailable (%s); using Python RRF", exc.code)
                _rank_fusion_supported = False
        vec_docs = list(coll.aggregate([_vector_stage(qvec, flt, num_candidates, per_pipeline),
                                        {"$addFields": {"vscore": {"$meta": "vectorSearchScore"}}}, {"$project": PROJECT}]))
        try:
            txt_docs = list(coll.aggregate([_search_stage(query, clauses), {"$limit": per_pipeline},
                                            {"$addFields": {"tscore": {"$meta": "searchScore"}}}, {"$project": PROJECT}]))
        except OperationFailure as exc:  # keyword index missing or building: vector-only is still useful
            log.warning("$search failed (%s); vector results only", exc.code)
            txt_docs = []
        by_id = {d["_id"]: d for d in txt_docs}
        by_id.update({d["_id"]: {**by_id.get(d["_id"], {}), **d} for d in vec_docs})
        fused = rrf([[d["_id"] for d in vec_docs], [d["_id"] for d in txt_docs]], k=60)[:limit]
        docs = [{**by_id[i], "score": s} for i, s in fused]
        sp.update(metadata={"mode": "python_rrf", "n": len(docs), "vector": len(vec_docs), "text": len(txt_docs)})
        return {"chunks": docs, "mode": "python_rrf", "vector": [d["_id"] for d in vec_docs],
                "text": [d["_id"] for d in txt_docs]}
