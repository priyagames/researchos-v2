"""Cypher query library (read side)."""
from __future__ import annotations

import re

ENTITY_LABELS = ("Drug", "Gene", "Condition", "Outcome", "Biomarker", "Population", "Pathway", "Procedure")
# One node per entity name. When papers extract the same name as different types (BMP10 as Gene in one paper and
# Biomarker in another), the node gets the first of these types as its label; every type seen is kept in
# `entity_types`. All entity nodes also carry the shared label `Entity`, keyed by id = "ENT:<normalised name>".
ENTITY_PRIORITY = ("Gene", "Procedure", "Drug", "Pathway", "Condition", "Biomarker", "Outcome", "Population")
ENTITY_ID_PREFIX = "ENT:"
# Read queries take an entity's type from `entity_type`, falling back to its first label for older nodes.

# Full-text lookup of question terms against entity names and synonyms (index from bootstrap).
FIND_ENTITIES = """
CALL db.index.fulltext.queryNodes('entity_names', $q) YIELD node, score
RETURN node.id AS id, coalesce(node.entity_type, labels(node)[0]) AS label, node.name AS name, score
ORDER BY score DESC LIMIT $limit
"""

ENTITIES_BY_ID = """
MATCH (n) WHERE n.id IN $ids RETURN n.id AS id, coalesce(n.entity_type, labels(n)[0]) AS label, n.name AS name
"""

# Studies and evidence chunks connected to the question entities, directly or through one entity hop.
EVIDENCE_PATHS = """
UNWIND $ids AS eid
MATCH (e {id: eid})
CALL (e) {
  MATCH (st:Study)-[r]->(e) RETURN st, type(r) AS via
  UNION
  MATCH (e)-[f]-(o) WHERE f.study_id IS NOT NULL
  MATCH (st:Study {study_id: f.study_id})
  RETURN st, type(f) AS via
}
WITH st, count(DISTINCT e) AS hits, collect(DISTINCT via) AS via
MATCH (st)-[:SUPPORTED_BY]->(c:Chunk)
WITH st, hits, via, collect(DISTINCT c.chunk_id) AS chunk_ids
RETURN st.pmid AS pmid, st.study_id AS study_id, st.type AS study_type, st.design AS design,
       st.species AS species, st.n AS n, chunk_ids, via, hits
ORDER BY hits DESC, CASE st.type WHEN 'review' THEN 1 WHEN 'other' THEN 1 ELSE 0 END, size(chunk_ids) DESC, st.study_id
LIMIT $limit
"""

# Structured facts between question entities and their neighbours, with provenance.
FACTS = """
UNWIND $ids AS eid
MATCH (e {id: eid})-[r]-(o)
WHERE type(r) IN ['AFFECTS','ASSOCIATED_WITH','REGULATES','PARTICIPATES_IN'] AND r.chunk_id IS NOT NULL
WITH DISTINCT r, startNode(r) AS s, endNode(r) AS t
WITH r, s, t, (CASE WHEN s.id IN $ids THEN 1 ELSE 0 END) + (CASE WHEN t.id IN $ids THEN 1 ELSE 0 END) AS hits
OPTIONAL MATCH (st:Study {study_id: r.study_id})
RETURN s.name AS source, coalesce(s.entity_type, labels(s)[0]) AS source_label, type(r) AS rel, t.name AS target, coalesce(t.entity_type, labels(t)[0]) AS target_label,
       r.direction AS direction, r.effect_size AS effect_size, r.p_value AS p_value, r.pmid AS pmid,
       r.chunk_id AS chunk_id, r.confidence AS confidence, st.type AS study_type, r.evidence AS evidence, hits
ORDER BY hits DESC, r.confidence DESC, r.pmid, r.chunk_id LIMIT $limit
"""

NEIGHBOURHOOD = """
MATCH (e {id: $id})
OPTIONAL MATCH (e)-[r]-(o)
WITH e, r, o LIMIT $limit
RETURN e.id AS id, coalesce(e.entity_type, labels(e)[0]) AS label, e.name AS name, e.synonyms AS synonyms,
       collect(CASE WHEN r IS NULL THEN null ELSE {rel: type(r), outgoing: startNode(r) = e,
               other_id: coalesce(o.id, o.study_id, o.pmid, o.chunk_id), other_label: coalesce(o.entity_type, labels(o)[0]),
               other_name: coalesce(o.name, o.design, o.title, o.chunk_id), pmid: r.pmid, chunk_id: r.chunk_id,
               direction: r.direction, study_type: o.type} END) AS edges
"""

COUNTS_BY_LABEL = """
CALL db.labels() YIELD label
CALL (label) { MATCH (n) WHERE label IN labels(n) RETURN count(n) AS c }
RETURN label, c ORDER BY c DESC
"""

_LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')


def lucene_terms(terms: list[str]) -> str:
    """Build a safe Lucene query: each term quoted and escaped, OR-ed together."""
    parts = []
    for t in terms:
        t = _LUCENE_SPECIAL.sub(r"\\\1", t.strip())
        if len(t) >= 2:
            parts.append(f'"{t}"')
    return " OR ".join(parts[:25])
