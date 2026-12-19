"""Merge entity nodes that share a name into one node (one-off migration for graphs written before the change).

Before, an entity's node was keyed by its type, so a name extracted as Gene in one paper and as Biomarker in
another became two nodes (BMP10 x3, Serotonin x3, ...). Now every entity is one node keyed by its normalised name
(`id = "ENT:<name>"`, shared label `Entity`), typed by the highest-priority type seen (queries.ENTITY_PRIORITY).

This script brings an existing graph to that shape without re-extracting anything (no LLM cost):
  1. groups entity nodes by normalised name,
  2. moves every relationship of the duplicates onto one surviving node (provenance kept; exact duplicates
     with the same type, pmid and chunk_id are merged; edges between two duplicates of the same name are dropped),
  3. deletes the duplicates,
  4. gives every entity node its new id, the Entity label, entity_type/entity_types, merged synonyms and ontology ids,
  5. adds the Entity id constraint.

It only connects to the Neo4j instance in your .env, and the new-instance guard refuses the old researchoscv one.
Reports by default; changes the graph only with --apply. Safe to run twice: the second run finds nothing to merge.

    python3 -m app.graph.merge_entities           # dry run: what would be merged
    python3 -m app.graph.merge_entities --apply   # do it
"""
from __future__ import annotations

import argparse
import re

from .extractor import norm
from .queries import ENTITY_ID_PREFIX, ENTITY_LABELS, ENTITY_PRIORITY
from .writer import _SET_TYPE_LABEL, LABEL_LIST

READ_ENTITIES = """
MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels)
RETURN elementId(n) AS eid, [l IN labels(n) WHERE l IN $labels] AS labels, n.entity_types AS types,
       properties(n) AS props, COUNT { (n)--() } AS degree
"""

REL_TYPES = "MATCH (o)-[r]-() WHERE elementId(o) IN $olds RETURN DISTINCT type(r) AS t"

# Relationship types are spelled into the statements (Cypher cannot parameterise them), so they are checked first.
_REL_TYPE_OK = re.compile(r"^[A-Z][A-Z0-9_]*$")


def move_rels(rtype: str) -> list[str]:
    """Copy one type of relationship from the duplicates (`$olds`) to the survivor (`$new`), both directions."""
    out = []
    for pattern, merged in (("(o)-[r:{t}]->(x)", "(s)-[y:{t} {{pmid: r.pmid, chunk_id: r.chunk_id}}]->(x)"),
                            ("(x)-[r:{t}]->(o)", "(x)-[y:{t} {{pmid: r.pmid, chunk_id: r.chunk_id}}]->(s)")):
        p, m = pattern.format(t=rtype), merged.format(t=rtype)
        out.append(f"""
MATCH (s) WHERE elementId(s) = $new
MATCH {p} WHERE elementId(o) IN $olds AND NOT elementId(x) IN $group
  AND r.pmid IS NOT NULL AND r.chunk_id IS NOT NULL
MERGE {m}
SET y += properties(r)
""")
        out.append(f"""
MATCH (s) WHERE elementId(s) = $new
MATCH {p} WHERE elementId(o) IN $olds AND NOT elementId(x) IN $group
  AND (r.pmid IS NULL OR r.chunk_id IS NULL)
CREATE {p.replace("(o)", "(s)").replace("[r:", "[y:")}
SET y += properties(r)
""")
    return out


DELETE_OLDS = "MATCH (o) WHERE elementId(o) IN $olds DETACH DELETE o"

FINALISE = f"""
UNWIND $rows AS e
MATCH (n) WHERE elementId(n) = e.eid
SET n:Entity, n.id = e.id, n.name = e.name, n.entity_types = e.types, n.entity_type = e.etype,
    n.ontology_id = e.ontology_id, n.synonyms = e.synonyms, n.synonyms_text = e.synonyms_text
SET n += e.xrefs
REMOVE n:{LABEL_LIST}
WITH n, e.etype AS etype
{_SET_TYPE_LABEL}
"""

CONSTRAINT = "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE"
XREF_KEYS = ("hgnc", "rxnorm", "mesh_id", "mesh_label", "symbol")


def plan(nodes: list[dict]) -> tuple[list[dict], int]:
    """Group nodes by normalised name. Returns one entry per name and the count of nodes with no usable name."""
    rank = {lbl: i for i, lbl in enumerate(ENTITY_PRIORITY)}
    groups: dict[str, list[dict]] = {}
    skipped = 0
    for n in nodes:
        k = norm(n["props"].get("name"))
        if not k:
            skipped += 1
            continue
        groups.setdefault(k, []).append(n)
    out = []
    for k, members in sorted(groups.items()):
        types: list[str] = []
        for m in members:
            for t in (m.get("types") or []) + m["labels"]:
                if t in rank and t not in types:
                    types.append(t)
        types.sort(key=lambda t: rank[t])
        etype = types[0]
        # survivor: a node already of the winning type, then the best connected
        members = sorted(members, key=lambda m: (etype not in m["labels"], -m["degree"]))
        survivor = members[0]
        syn: list[str] = []
        xrefs: dict[str, str] = {}
        ontos: list[tuple[bool, str]] = []
        for m in members:
            p = m["props"]
            for v in [p.get("name"), *(p.get("synonyms") or [])]:
                if v and v not in syn:
                    syn.append(v)
            for key in XREF_KEYS:
                if p.get(key) is not None:
                    xrefs.setdefault(key, str(p[key]))
            old = p.get("ontology_id") or p.get("id")
            if old and not str(old).startswith(("LOCAL:", ENTITY_ID_PREFIX)):
                ontos.append((etype not in m["labels"], str(old)))
        onto = sorted(ontos)[0][1] if ontos else None  # the winning type's ontology id first
        syn = syn[:30]
        out.append({"key": k, "eid": survivor["eid"], "olds": [m["eid"] for m in members[1:]],
                    "names": [m["props"].get("name") for m in members],
                    "row": {"eid": survivor["eid"], "id": f"{ENTITY_ID_PREFIX}{k}", "name": survivor["props"].get("name"),
                            "types": types, "etype": etype, "ontology_id": onto, "synonyms": syn,
                            "synonyms_text": "".join(" " + s for s in syn), "xrefs": xrefs},
                    "labels": [lbl for m in members for lbl in m["labels"]]})
    return out, skipped


def apply(read, write, groups: list[dict], batch: int = 200) -> dict:
    merged = removed = 0
    for g in groups:
        if not g["olds"]:
            continue
        group = [g["eid"], *g["olds"]]
        for row in read(REL_TYPES, olds=g["olds"]):
            t = row["t"]
            if not _REL_TYPE_OK.match(t):
                raise ValueError(f"unexpected relationship type {t!r}")
            for stmt in move_rels(t):
                write(stmt, new=g["eid"], olds=g["olds"], group=group)
        write(DELETE_OLDS, olds=g["olds"])
        merged += 1
        removed += len(g["olds"])
    rows = [g["row"] for g in groups]
    for i in range(0, len(rows), batch):
        write(FINALISE, rows=rows[i:i + batch])
    write(CONSTRAINT)
    return {"names_merged": merged, "nodes_removed": removed, "entity_nodes": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="change the graph (default: dry run)")
    args = ap.parse_args()
    from ..core.config import get_settings
    from ..db import neo4j
    s = get_settings()
    s.assert_new_instances()
    nodes = neo4j.run(READ_ENTITIES, labels=list(ENTITY_LABELS))
    groups, skipped = plan(nodes)
    dups = [g for g in groups if g["olds"]]
    print(f"Neo4j: {s.neo4j_uri.split('@')[-1]}  database: {s.neo4j_database}")
    print(f"entity nodes: {len(nodes)}  ->  after merge: {len(groups)}  (names with duplicates: {len(dups)},"
          f" nodes without a usable name left as they are: {skipped})")
    for g in sorted(dups, key=lambda g: -len(g["olds"]))[:40]:
        print(f"  {g['row']['name']!r}: {len(g['olds']) + 1} nodes {sorted(set(g['labels']))} -> {g['row']['etype']}")
    if len(dups) > 40:
        print(f"  ... and {len(dups) - 40} more")
    if not args.apply:
        print("\nDry run: nothing changed. Re-run with --apply to merge.")
        return
    out = apply(neo4j.run, neo4j.write, groups)
    print("\ndone:", out)


if __name__ == "__main__":
    main()
