"""Graph retrieval (Neo4j): question -> entities -> evidence paths -> candidate PMIDs, chunk_ids and
structured facts with provenance."""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from ..core.llm import OutputTruncated
from ..core.tracing import span
from ..graph import queries

log = logging.getLogger(__name__)

QUESTION_SYSTEM = """List the specific biomedical entities in a cardiovascular research question: drugs, genes/proteins
(use official gene symbols too), conditions, outcomes, biomarkers, populations, pathways. Include common synonyms
and abbreviations. Do not include generic words such as "mechanism", "role", "evidence" or "studies"."""
QUESTION_SCHEMA = {"type": "object", "properties": {"entities": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string"},
    "label": {"type": "string", "enum": list(queries.ENTITY_LABELS)},
    "synonyms": {"type": "array", "items": {"type": "string"}}}, "required": ["name", "label"]}}},
    "required": ["entities"]}

STOP = set("""what which how are is the of in and or for to with by on from a an role key involved does do
evidence studies study research mechanism mechanisms molecular strongly associated development most between""".split())


def question_terms(question: str, llm=None, cache=None) -> list[dict]:
    """cache: the decision_cache collection; the same question then always maps to the same entities."""
    if llm is not None:
        from ..core import decisions
        ck = decisions.key("question_entities", getattr(llm, "extraction_model", ""),
                           decisions.norm_question(question))
        hit = decisions.get_many(cache, [ck]).get(ck)
        if hit:
            return hit
        try:
            raw = llm.structured(QUESTION_SYSTEM, question, tool_name="question_entities", schema=QUESTION_SCHEMA,
                                 max_tokens=2000)
            ents = raw.get("entities") or []
            if ents:
                decisions.put_many(cache, "question_entities", {ck: ents})
                return ents
        except OutputTruncated as exc:
            # Entities are a list: the ones that arrived before the cut-off are still usable, unlike a truncated
            # answer. Use them and say so, rather than falling back to keywords and losing the graph entirely.
            ents = exc.partial.get("entities") or []
            log.warning("question entity extraction cut off after %d tokens; using the %d entities that arrived",
                        exc.max_tokens, len(ents))
            if ents:
                return ents
        except Exception as exc:
            log.warning("question entity extraction failed: %s", exc)
    words = [w for w in re.findall(r"[A-Za-z0-9\-β]+", question) if w.lower() not in STOP and len(w) > 2]
    return [{"name": w, "label": None, "synonyms": []} for w in words]


def graph_retrieve(question: str, read: Callable[..., list], llm=None, max_entities: int = 12,
                   max_studies: int = 80, max_facts: int = 40, cache=None) -> dict[str, Any]:
    with span("graph_retrieve") as sp:
        terms = question_terms(question, llm, cache)
        names = [t["name"] for t in terms] + [s for t in terms for s in (t.get("synonyms") or [])]
        lq = queries.lucene_terms(names)
        if not lq:
            return {"entities": [], "pmids": [], "chunk_ids": [], "studies": [], "facts": [], "terms": terms}
        try:
            ents = read(queries.FIND_ENTITIES, q=lq, limit=max_entities)
        except Exception as exc:  # graph down or index missing: degrade to hybrid-only retrieval
            log.warning("graph lookup failed: %s", exc)
            return {"entities": [], "pmids": [], "chunk_ids": [], "studies": [], "facts": [], "terms": terms,
                    "error": type(exc).__name__}
        ids = [e["id"] for e in ents]
        try:
            studies = read(queries.EVIDENCE_PATHS, ids=ids, limit=max_studies) if ids else []
            facts = read(queries.FACTS, ids=ids, limit=max_facts) if ids else []
        except Exception as exc:  # a graph query problem must not break the question: hybrid search still runs
            log.warning("graph evidence query failed: %s", exc)
            return {"entities": ents, "pmids": [], "chunk_ids": [], "studies": [], "facts": [], "terms": terms,
                    "error": type(exc).__name__}
        pmids = list(dict.fromkeys([s["pmid"] for s in studies] + [f["pmid"] for f in facts if f.get("pmid")]))
        chunk_ids = list(dict.fromkeys([c for s in studies for c in s["chunk_ids"]] + [f["chunk_id"] for f in facts]))
        sp.update(metadata={"entities": len(ents), "studies": len(studies), "facts": len(facts), "pmids": len(pmids)})
        return {"entities": ents, "pmids": pmids, "chunk_ids": chunk_ids, "studies": studies, "facts": facts, "terms": terms}
