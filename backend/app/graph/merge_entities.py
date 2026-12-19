"""Merge entity nodes that are the same concept into one node (migration for graphs written before the change).

Before, an entity's node was keyed by its type, so a name extracted as Gene in one paper and as Biomarker in
another became two nodes (BMP10 x3, Serotonin x3, ...). Now every entity is one node keyed by its normalised name
(`id = "ENT:<name>"`, shared label `Entity`), typed by the highest-priority type seen (queries.ENTITY_PRIORITY).

This script brings an existing graph to that shape without re-extracting anything (no LLM cost):
  1. groups entity nodes into concepts: same normalised name, same exact ontology id (RxNorm, HGNC, or a MeSH
     heading that IS the name), or an abbreviation every paper using it defines the same way (never for genes);
     see graph/concepts.py,
  2. moves every relationship of the duplicates onto one surviving node (provenance kept; exact duplicates
     with the same type, pmid and chunk_id are merged; edges between two duplicates of the same name are dropped),
  3. deletes the duplicates,
  4. gives every entity node its new id, the Entity label, entity_type/entity_types, merged synonyms and ontology
     ids, and a `merged_from` audit line for each name folded in ("Estrogens | same MESH:D004967"),
  5. adds the Entity id constraint.

It only connects to the Neo4j instance in your .env, and the new-instance guard refuses the old researchoscv one.
Reports by default; changes the graph only with --apply. Safe to run twice: the second run finds nothing to merge.

    python3 -m app.graph.merge_entities           # dry run: what would be merged
    python3 -m app.graph.merge_entities --apply   # do it
"""
from __future__ import annotations

import argparse
import re

from .concepts import UnionFind, merge_ids, paper_abbreviations
from .extractor import norm
from .queries import ENTITY_ID_PREFIX, ENTITY_LABELS, ENTITY_PRIORITY
from .writer import _SET_TYPE_LABEL, LABEL_LIST

READ_ENTITIES = """
MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels)
RETURN elementId(n) AS eid, [l IN labels(n) WHERE l IN $labels] AS labels, n.entity_types AS types,
       properties(n) AS props, COUNT { (n)--() } AS degree,
       COLLECT { MATCH (n)-[r]-() WHERE r.pmid IS NOT NULL RETURN DISTINCT r.pmid } AS pmids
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
    n.ontology_id = e.ontology_id, n.synonyms = e.synonyms, n.synonyms_text = e.synonyms_text,
    n.keys = e.keys, n.merge_ids = e.merge_ids,
    n.merged_from = reduce(acc = [], x IN coalesce(n.merged_from, []) + e.merged |
                           CASE WHEN x IN acc THEN acc ELSE acc + x END)[..50]
SET n += e.xrefs
REMOVE n:{LABEL_LIST}
WITH n, e.etype AS etype
{_SET_TYPE_LABEL}
"""

CONSTRAINT = "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE"
XREF_KEYS = ("hgnc", "rxnorm", "mesh_id", "mesh_label", "symbol")


def plan(nodes: list[dict], defs: dict[str, dict[str, str]] | None = None) -> tuple[list[dict], dict]:
    """Group entity nodes into concepts. Three rules, all exact:
      name          same normalised name (BMP10 as Gene, Biomarker, Drug)
      ontology id   same RxNorm / HGNC id, or same MeSH id when the MeSH heading is the name (concepts.merge_ids)
      abbreviation  the node's name is an abbreviation that every paper defining it expands the same way
                    (`defs`: {pmid: {short form: long form}}); never for genes
    Returns the groups and a report: {"no_name": n, "abbreviation_conflicts": [...]}."""
    defs = defs or {}
    rank = {lbl: i for i, lbl in enumerate(ENTITY_PRIORITY)}
    report: dict = {"no_name": 0, "abbreviation_conflicts": []}
    items = []
    for n in nodes:
        p = n["props"]
        name = p.get("name")
        if not norm(name):
            report["no_name"] += 1
            continue
        types = [t for t in (n.get("types") or []) + n["labels"] if t in rank]
        it = {"node": n, "name": name, "display": name, "key": norm(name), "abbrev": None, "types": types,
              "mids": list(dict.fromkeys([*(p.get("merge_ids") or []), *merge_ids(name, p)]))}
        if "Gene" not in types:
            longs: dict[str, tuple[str, list[str]]] = {}
            for pmid in n.get("pmids") or []:
                for sf, lf in (defs.get(pmid) or {}).items():
                    if norm(sf) == it["key"] and norm(lf) != it["key"]:
                        longs.setdefault(norm(lf), (lf, []))[1].append(pmid)
            if len(longs) == 1:
                lk, (lf, pmids) = next(iter(longs.items()))
                it.update(key=lk, display=lf, abbrev=f"{name} | abbreviation defined in PMID {', '.join(sorted(pmids))}")
            elif len(longs) > 1:
                report["abbreviation_conflicts"].append({"name": name, "long_forms": sorted(v[0] for v in longs.values())})
        items.append(it)

    uf = UnionFind()
    owner: dict[str, int] = {}
    for i, it in enumerate(items):
        uf.find(i)
        for tag in [f"k:{it['key']}", *(f"m:{m}" for m in it["mids"])]:
            if tag in owner:
                uf.union(owner[tag], i)
            else:
                owner[tag] = i
    comps: dict[int, list[int]] = {}
    for i in range(len(items)):
        comps.setdefault(uf.find(i), []).append(i)

    out = []
    for members in comps.values():
        its = [items[i] for i in members]
        types = sorted({t for it in its for t in it["types"]}, key=lambda t: rank[t])
        etype = types[0]
        # survivor: of the winning type, not an abbreviation, best connected
        its.sort(key=lambda it: (etype not in it["node"]["labels"], it["abbrev"] is not None, -it["node"]["degree"],
                                 it["name"]))
        sv = its[0]
        all_mids = list(dict.fromkeys(m for it in its for m in it["mids"]))
        syn: list[str] = []
        xrefs: dict[str, str] = {}
        ontos: list[tuple[bool, str]] = []
        merged: list[str] = []
        layers: set[str] = set()
        for it in its:
            p = it["node"]["props"]
            for v in [it["display"], it["name"], *(p.get("synonyms") or [])]:
                if v and v not in syn:
                    syn.append(v)
            for key in XREF_KEYS:
                if p.get(key) is not None:
                    xrefs.setdefault(key, str(p[key]))
            old = p.get("ontology_id") or p.get("id")
            if old and not str(old).startswith(("LOCAL:", ENTITY_ID_PREFIX)):
                ontos.append((etype not in it["node"]["labels"], str(old)))
            if it["abbrev"]:
                merged.append(it["abbrev"])
                layers.add("abbreviation")
            if it is sv:
                continue
            if it["key"] == sv["key"]:
                if it["abbrev"] is None:
                    layers.add("name")
                    merged.append(f"{it['name']} | same name")
            else:
                shared = sorted(set(it["mids"]) & set(m for o in its if o is not it for m in o["mids"]))
                if shared:
                    layers.add("ontology id")
                    merged.append(f"{it['name']} | same {shared[0]}")
        onto = sorted(ontos)[0][1] if ontos else None
        syn = syn[:30]
        keys = list(dict.fromkeys(it["key"] for it in its))
        out.append({"key": sv["key"], "eid": sv["node"]["eid"], "olds": [it["node"]["eid"] for it in its[1:]],
                    "names": [it["name"] for it in its], "layers": sorted(layers),
                    "row": {"eid": sv["node"]["eid"], "id": f"{ENTITY_ID_PREFIX}{sv['key']}", "name": sv["display"],
                            "types": types, "etype": etype, "ontology_id": onto, "synonyms": syn,
                            "synonyms_text": "".join(" " + s for s in syn), "xrefs": xrefs, "keys": keys,
                            "merge_ids": all_mids, "merged": list(dict.fromkeys(merged))},
                    "labels": [lbl for it in its for lbl in it["node"]["labels"]]})
    return out, report


def paper_definitions(db, pmids: set[str]) -> dict[str, dict[str, str]]:
    from ..db import mongo
    by: dict[str, list[dict]] = {}
    for c in db[mongo.CHUNKS].find({"pmid": {"$in": sorted(pmids)}}, {"pmid": 1, "text": 1}):
        by.setdefault(c["pmid"], []).append(c)
    return {p: paper_abbreviations(cs) for p, cs in by.items()}


def apply(read, write, groups: list[dict], batch: int = 200) -> dict:
    merged = removed = 0  # concepts that absorbed other nodes, nodes deleted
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
    return {"concepts_merged": merged, "nodes_removed": removed, "entity_nodes": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="change the graph (default: dry run)")
    args = ap.parse_args()
    from ..core.config import get_settings
    from ..db import neo4j
    s = get_settings()
    s.assert_new_instances()
    nodes = neo4j.run(READ_ENTITIES, labels=list(ENTITY_LABELS))
    from ..db import mongo
    defs = paper_definitions(mongo.db(), {p for n in nodes for p in (n.get("pmids") or [])})
    groups, report = plan(nodes, defs)
    changed = [g for g in groups if g["olds"] or g["layers"]]
    print(f"Neo4j: {s.neo4j_uri.split('@')[-1]}  database: {s.neo4j_database}")
    print(f"entity nodes: {len(nodes)}  ->  after merge: {len(groups)}  (concepts changed: {len(changed)},"
          f" nodes without a usable name left as they are: {report['no_name']})")
    for layer in ("name", "ontology id", "abbreviation"):
        gs = [g for g in changed if layer in g["layers"]]
        print(f"\n{layer}: {len(gs)}")
        for g in sorted(gs, key=lambda g: (-len(g["olds"]), g["row"]["name"]))[:40]:
            print(f"  -> {g['row']['name']!r} ({g['row']['etype']})")
            for line in g["row"]["merged"]:
                print(f"       {line}")
        if len(gs) > 40:
            print(f"  ... and {len(gs) - 40} more")
    if report["abbreviation_conflicts"]:
        print("\nabbreviations defined differently by different papers (left as they are):")
        for c in report["abbreviation_conflicts"]:
            print(f"  {c['name']}: {c['long_forms']}")
    if not args.apply:
        print("\nDry run: nothing changed. Re-run with --apply to merge.")
        return
    out = apply(neo4j.run, neo4j.write, groups)
    print("\ndone:", out)


if __name__ == "__main__":
    main()
