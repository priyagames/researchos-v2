"""MERGE an article's graph into Neo4j with provenance (spec §7).

Nodes: Article, Study, Chunk (pointer only; text stays in MongoDB), entity labels.
Every relationship carries pmid, chunk_id, extracted_by and confidence. All writes are MERGE, so
re-ingesting an article updates rather than duplicates. Before writing, the article's previous
Study nodes and evidence edges are removed (`clear_article`) so a re-extraction cannot leave stale facts.
"""
from __future__ import annotations

from collections.abc import Callable

from .concepts import UnionFind, merge_ids
from .extractor import ArticleGraph, norm
from .queries import ENTITY_ID_PREFIX, ENTITY_LABELS, ENTITY_PRIORITY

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


LABEL_LIST = ":".join(ENTITY_LABELS)
_SET_TYPE_LABEL = "\n".join(f"FOREACH (_ IN CASE WHEN etype = '{lbl}' THEN [1] ELSE [] END | SET n:{lbl})"
                            for lbl in ENTITY_LABELS)

# One node per entity name, whatever type each paper extracted it as. The node's type is the highest-priority type
# seen across all papers (ENTITY_PRIORITY); its type label is reset to match, since a later paper can raise it.
ENTITY_MERGE = f"""
UNWIND $rows AS e
MERGE (n:Entity {{id: e.id}})
ON CREATE SET n.name = e.name
WITH n, e, reduce(acc = [], x IN coalesce(n.entity_types, []) + e.types |
     CASE WHEN x IS NULL OR x IN acc THEN acc ELSE acc + x END) AS types,
     reduce(acc = [], x IN coalesce(n.synonyms, []) + e.synonyms |
     CASE WHEN x IS NULL OR x IN acc THEN acc ELSE acc + x END) AS syn
WITH n, e, types, syn, [t IN $priority WHERE t IN types][0] AS etype
SET n.entity_types = types, n.entity_type = etype,
    n.synonyms = syn[..30], n.synonyms_text = reduce(t = '', x IN syn[..30] | t + ' ' + x),
    n.keys = reduce(acc = [], x IN coalesce(n.keys, []) + e.keys | CASE WHEN x IN acc THEN acc ELSE acc + x END),
    n.merge_ids = reduce(acc = [], x IN coalesce(n.merge_ids, []) + e.merge_ids |
                         CASE WHEN x IN acc THEN acc ELSE acc + x END),
    n.merged_from = reduce(acc = [], x IN coalesce(n.merged_from, []) + e.merged |
                           CASE WHEN x IN acc THEN acc ELSE acc + x END)[..50],
    n.ontology_id = CASE WHEN n.ontology_id IS NULL OR e.top = etype THEN coalesce(e.ontology_id, n.ontology_id)
                         ELSE n.ontology_id END
SET n += e.xrefs
REMOVE n:{LABEL_LIST}
WITH n, etype
{_SET_TYPE_LABEL}
"""

# Existing nodes an article's entities are the same concept as: same normalised name or same merge id.
RESOLVE = """
UNWIND $rows AS e
MATCH (x:Entity)
WHERE x.id = e.id OR any(k IN e.keys WHERE k IN coalesce(x.keys, []))
   OR any(m IN e.merge_ids WHERE m IN coalesce(x.merge_ids, []))
RETURN e.id AS req, collect(DISTINCT x.id) AS ids
"""


def entity_key(name: str) -> str:
    """The id an entity name maps to, or "" for a name with no identity of its own (never merged)."""
    k = norm(name)
    return f"{ENTITY_ID_PREFIX}{k}" if k else ""


def entity_rows(entities, read: Callable[..., list] | None = None) -> tuple[list[dict], dict[tuple[str, str], str]]:
    """Group an article's entities into concepts: same normalised name, or same merge id (concepts.merge_ids).
    With `read`, each concept is matched to an existing node by the same rules, so a new paper joins it."""
    rank = {lbl: i for i, lbl in enumerate(ENTITY_PRIORITY)}
    ents = [e for e in entities if norm(e.name) and e.label in rank]
    uf = UnionFind()
    owner: dict[str, int] = {}
    mids_of = []
    for i, e in enumerate(ents):
        uf.find(i)
        mids = merge_ids(e.name, {**e.xrefs, **({"hgnc": e.id} if str(e.id or "").startswith("HGNC:") else {})})
        mids_of.append(mids)
        for tag in [f"k:{norm(e.name)}", *(f"m:{m}" for m in mids)]:
            if tag in owner:
                uf.union(owner[tag], i)
            else:
                owner[tag] = i
    comps: dict[int, list[int]] = {}
    for i in range(len(ents)):
        comps.setdefault(uf.find(i), []).append(i)

    rows = []
    for members in comps.values():
        es = sorted(members, key=lambda i: (rank[ents[i].label], ents[i].name))
        top = ents[es[0]]
        onto = next((ents[i].id for i in es if ents[i].id and not str(ents[i].id).startswith("LOCAL:")), None)
        syn, xrefs, keys, mids, merged = [], {}, [], [], []
        for i in es:
            x = ents[i]
            for v in [x.name, *x.synonyms[:20]]:
                if v and v not in syn:
                    syn.append(v)
            for k, v in x.xrefs.items():
                xrefs.setdefault(k, str(v))
            if norm(x.name) not in keys:
                keys.append(norm(x.name))
            for m in mids_of[i]:
                if m not in mids:
                    mids.append(m)
            merged += x.merged
        for i in es[1:]:
            x = ents[i]
            if norm(x.name) != norm(top.name):
                shared = sorted(set(mids_of[i]) & set(mids))
                merged.append(f"{x.name} | same {shared[0] if shared else 'concept'}")
        for k, v in top.xrefs.items():  # the top type's ontology data wins
            xrefs[k] = str(v)
        rows.append({"id": entity_key(top.name), "name": top.name,
                     "types": list(dict.fromkeys(ents[i].label for i in es)), "top": top.label, "ontology_id": onto,
                     "synonyms": syn[:20], "xrefs": xrefs, "keys": keys, "merge_ids": mids,
                     "merged": list(dict.fromkeys(merged)), "_members": es})

    if read is not None and rows:
        found = {r["req"]: sorted(r["ids"]) for r in read(RESOLVE, rows=[{k: r[k] for k in ("id", "keys", "merge_ids")}
                                                                       for r in rows])}
        for r in rows:
            ids = found.get(r["id"]) or []
            if ids and r["id"] not in ids:
                r["id"] = ids[0]
        rows = _combine_same_id(rows)

    id_of = {(ents[i].label, ents[i].name): r["id"] for r in rows for i in r["_members"]}
    for r in rows:
        r.pop("_members", None)
    return rows, id_of


def _combine_same_id(rows: list[dict]) -> list[dict]:
    """Two concepts of one article can resolve to the same existing node: write them as one row."""
    by_id: dict[str, dict] = {}
    for r in rows:
        if r["id"] not in by_id:
            by_id[r["id"]] = r
            continue
        a = by_id[r["id"]]
        for k in ("types", "synonyms", "keys", "merge_ids", "merged", "_members"):
            a[k] = list(dict.fromkeys(a[k] + r[k]))
        a["xrefs"] = {**r["xrefs"], **a["xrefs"]}
        a["merged"].append(f"{r['name']} | same concept as {a['name']}")
    return list(by_id.values())


def rel_merge(rtype: str, src_label: str, tgt_label: str) -> str:
    src = "(s:Study {study_id: r.src})" if src_label == "Study" else "(s:Entity {id: r.src})"
    return f"""
UNWIND $rows AS r
MATCH {src}
MATCH (t:Entity {{id: r.tgt}})
MERGE (s)-[x:{rtype} {{pmid: r.pmid, chunk_id: r.chunk_id}}]->(t)
SET x.extracted_by = r.by, x.confidence = r.confidence, x.study_id = r.study_id, x.direction = r.direction,
    x.effect_size = r.effect_size, x.p_value = r.p_value, x.evidence = r.evidence
"""


def write_article(write: WriteFn, g: ArticleGraph, article: dict, chunk_meta: list[dict], extracted_by: str,
                  write_many: Callable[[list[tuple[str, dict]]], object] | None = None,
                  read: Callable[..., list] | None = None) -> dict:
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

    ent_rows, id_of = entity_rows(g.entities, read)
    if ent_rows:
        stmts.append((ENTITY_MERGE, {"rows": ent_rows, "priority": list(ENTITY_PRIORITY)}))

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
    return {"studies": len(studies), "entities": len(ent_rows), "relations": written}
