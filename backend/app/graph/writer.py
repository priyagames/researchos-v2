"""MERGE an article's graph into Neo4j with provenance (spec §7).

Nodes: Article, Study, Chunk (pointer only; text stays in MongoDB), entity labels.
Every relationship carries pmid, chunk_id, extracted_by and confidence. All writes are MERGE, so
re-ingesting an article updates rather than duplicates. Before writing, the article's previous
Study nodes and evidence edges are removed (`clear_article`) so a re-extraction cannot leave stale facts.
"""
from __future__ import annotations

from collections.abc import Callable

from .extractor import ArticleGraph

WriteFn = Callable[..., object]

CLEAR = """
MATCH (a:Article {pmid: $pmid})
OPTIONAL MATCH (a)-[:REPORTS]->(s:Study)
DETACH DELETE s
WITH DISTINCT a
OPTIONAL MATCH ()-[r]->() WHERE r.pmid = $pmid
DELETE r
"""

ARTICLE = """
MERGE (a:Article {pmid: $pmid})
SET a.title = $title, a.year = $year, a.journal = $journal, a.full_text_available = $full_text
WITH a
UNWIND $chunks AS c
MERGE (ch:Chunk {chunk_id: c.chunk_id})
SET ch.pmid = $pmid, ch.section = c.section
"""

STUDIES = """
MATCH (a:Article {pmid: $pmid})
UNWIND $studies AS s
MERGE (st:Study {study_id: s.study_id})
SET st.pmid = $pmid, st.type = s.type, st.design = s.design, st.species = s.species, st.n = s.n,
    st.population = s.population, st.evidence = s.evidence
MERGE (a)-[r:REPORTS]->(st)
SET r.pmid = $pmid, r.chunk_id = s.chunk_ids[0], r.extracted_by = $by, r.confidence = 1.0
WITH st, s
UNWIND s.chunk_ids AS cid
MATCH (ch:Chunk {chunk_id: cid})
MERGE (st)-[sb:SUPPORTED_BY]->(ch)
SET sb.pmid = $pmid, sb.chunk_id = cid, sb.extracted_by = $by, sb.confidence = 1.0
"""


def entity_merge(label: str) -> str:
    return f"""
UNWIND $rows AS e
MERGE (n:{label} {{id: e.id}})
ON CREATE SET n.name = e.name
WITH n, e, reduce(acc = [], x IN coalesce(n.synonyms, []) + e.synonyms |
     CASE WHEN x IS NULL OR x IN acc THEN acc ELSE acc + x END) AS syn
SET n.synonyms = syn[..30], n.synonyms_text = reduce(t = '', x IN syn[..30] | t + ' ' + x)
SET n += e.xrefs
"""


def rel_merge(rtype: str, src_label: str, tgt_label: str) -> str:
    src_key = "study_id" if src_label == "Study" else "id"
    return f"""
UNWIND $rows AS r
MATCH (s:{src_label} {{{src_key}: r.src}})
MATCH (t:{tgt_label} {{id: r.tgt}})
MERGE (s)-[x:{rtype} {{pmid: r.pmid, chunk_id: r.chunk_id}}]->(t)
SET x.extracted_by = r.by, x.confidence = r.confidence, x.study_id = r.study_id, x.direction = r.direction,
    x.effect_size = r.effect_size, x.p_value = r.p_value, x.evidence = r.evidence
"""


def write_article(write: WriteFn, g: ArticleGraph, article: dict, chunk_meta: list[dict], extracted_by: str,
                  write_many: Callable[[list[tuple[str, dict]]], object] | None = None) -> dict:
    """Build every statement for one article, then run them in ONE transaction when `write_many` is given, so a
    crash leaves either the old graph or the new one, never half of each."""
    stmts: list[tuple[str, dict]] = []
    pmid = g.pmid
    stmts.append((CLEAR, {"pmid": pmid}))
    stmts.append((ARTICLE, {"pmid": pmid, "title": article.get("title"), "year": article.get("year"),
                            "journal": article.get("journal"), "full_text": bool(article.get("full_text_available")),
                            "chunks": [{"chunk_id": c["chunk_id"], "section": c["section"]} for c in chunk_meta]}))
    valid_chunks = {c["chunk_id"] for c in chunk_meta}
    studies = [{"study_id": s.study_id, "type": s.type, "design": s.design, "species": s.species, "n": s.n,
                "population": s.population, "evidence": s.evidence,
                "chunk_ids": [c for c in s.chunk_ids if c in valid_chunks]} for s in g.studies]
    studies = [s for s in studies if s["chunk_ids"]]
    if studies:
        stmts.append((STUDIES, {"pmid": pmid, "studies": studies, "by": extracted_by}))

    by_label: dict[str, list[dict]] = {}
    id_of: dict[tuple[str, str], str] = {}
    for e in g.entities:
        if not e.id:
            continue
        id_of[(e.label, e.name)] = e.id
        by_label.setdefault(e.label, []).append({"id": e.id, "name": e.name, "synonyms": e.synonyms[:20],
                                                 "xrefs": {k: str(v) for k, v in e.xrefs.items()}})
    for label, rows in by_label.items():
        stmts.append((entity_merge(label), {"rows": rows}))

    groups: dict[tuple[str, str, str], list[dict]] = {}
    written = 0
    for r in g.relations:
        if r.chunk_id not in valid_chunks:  # spec: drop relations lacking a chunk_id
            continue
        src = r.source if r.source_label == "Study" else id_of.get((r.source_label, r.source))
        tgt = id_of.get((r.target_label, r.target))
        if not src or not tgt:
            continue
        groups.setdefault((r.type, r.source_label, r.target_label), []).append({
            "src": src, "tgt": tgt, "pmid": pmid, "chunk_id": r.chunk_id, "by": extracted_by,
            "confidence": r.confidence, "study_id": r.study_id, "direction": r.direction,
            "effect_size": r.effect_size, "p_value": r.p_value, "evidence": r.evidence})
    for (rtype, sl, tl), rows in groups.items():
        stmts.append((rel_merge(rtype, sl, tl), {"rows": rows}))
        written += len(rows)
    if write_many is not None:
        write_many(stmts)
    else:
        for cypher, params in stmts:
            write(cypher, **params)
    return {"studies": len(studies), "entities": sum(len(v) for v in by_label.values()), "relations": written}
