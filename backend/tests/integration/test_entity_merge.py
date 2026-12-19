"""Entity merge against a real Neo4j (CI service container; run with RUN_INTEGRATION=1).

Builds a graph the old way (one node per name AND type), runs the migration, then writes new articles with the
current writer and checks that every name stays one node with the right type label.
"""
from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 with the stack running")]

OLD_GRAPH = """
CREATE (g:Gene {id: 'HGNC:20869', name: 'BMP10', hgnc: 'HGNC:20869', synonyms: ['BMP-10']})
CREATE (b:Biomarker {id: 'LOCAL:biomarker:bmp10', name: 'BMP10'})
CREATE (d:Drug {id: 'MESH:C1', name: 'BMP10'})
CREATE (p:Pathway {id: 'MESH:P1', name: 'SMAD signalling'})
CREATE (c:Condition {id: 'MESH:D2', name: 'PAH'})
CREATE (e1:Drug {id: 'MESH:D004967', name: 'Estrogen', mesh_id: 'D004967', mesh_label: 'Estrogens'})
CREATE (e2:Drug {id: 'MESH:D004967b', name: 'Estrogens', mesh_id: 'D004967', mesh_label: 'Estrogens'})
CREATE (ab:Condition {id: 'LOCAL:condition:pah', name: 'PAH'})
CREATE (lf:Condition {id: 'MESH:D000081029', name: 'Pulmonary arterial hypertension'})
CREATE (e2)-[:AFFECTS {pmid: '5', chunk_id: '5:results:0'}]->(lf)
CREATE (g)-[:ASSOCIATED_WITH {pmid: '5', chunk_id: '5:results:1'}]->(ab)
CREATE (s:Study {study_id: '1:s1', pmid: '1', type: 'animal'})
CREATE (s)-[:TESTS {pmid: '1', chunk_id: '1:results:0', study_id: '1:s1'}]->(d)
CREATE (g)-[:REGULATES {pmid: '1', chunk_id: '1:results:1', direction: 'increase'}]->(p)
CREATE (b)-[:REGULATES {pmid: '2', chunk_id: '2:results:0'}]->(p)
CREATE (b)-[:ASSOCIATED_WITH {pmid: '2', chunk_id: '2:results:1'}]->(c)
CREATE (b)-[:ASSOCIATED_WITH {pmid: '2', chunk_id: '2:results:2'}]->(g)
"""


def test_merge_then_write():
    from app.db import bootstrap, neo4j
    from app.graph import merge_entities as m
    from app.graph.extractor import ArticleGraph, EntityX, RelationX
    from app.graph.queries import ENTITY_LABELS, NEIGHBOURHOOD
    from app.graph.writer import write_article

    neo4j.write("MATCH (n) DETACH DELETE n")
    bootstrap.bootstrap_neo4j()
    neo4j.write(OLD_GRAPH)

    defs = {"5": {"PAH": "pulmonary arterial hypertension"}}
    groups, _ = m.plan(neo4j.run(m.READ_ENTITIES, labels=list(ENTITY_LABELS)), defs)
    out = m.apply(neo4j.run, neo4j.write, groups)
    assert out == {"concepts_merged": 3, "nodes_removed": 4, "entity_nodes": 5}
    est = neo4j.run("MATCH (n:Entity) WHERE 'estrogens' IN n.keys RETURN n.name AS name, n.merged_from AS m, "
                    "COUNT { (n)--() } AS deg")
    assert len(est) == 1 and len(est[0]["m"]) == 1 and est[0]["m"][0].endswith("| same MESH:D004967") and est[0]["deg"] == 1
    pah = neo4j.run("MATCH (n:Entity {id: 'ENT:pulmonary arterial hypertension'}) RETURN n.synonyms AS syn, "
                    "n.merged_from AS m, COUNT { (n)--() } AS deg")
    assert len(pah) == 1 and "PAH" in pah[0]["syn"] and pah[0]["deg"] == 2
    assert pah[0]["m"] == ["PAH | abbreviation defined in PMID 5"]

    rows = neo4j.run("MATCH (n:Entity {id: 'ENT:bmp10'}) RETURN labels(n) AS l, n.entity_types AS t, "
                     "n.ontology_id AS o, n.synonyms AS syn")
    assert len(rows) == 1 and sorted(rows[0]["l"]) == ["Entity", "Gene"]
    assert rows[0]["t"] == ["Gene", "Drug", "Biomarker"] and rows[0]["o"] == "HGNC:20869" and "BMP-10" in rows[0]["syn"]
    assert neo4j.run("MATCH (n) WHERE n.name = 'BMP10' RETURN count(n) AS c")[0]["c"] == 1
    # provenance moved, both REGULATES edges kept (different chunks), the edge between two duplicates dropped
    rels = neo4j.run("MATCH (n:Entity {id: 'ENT:bmp10'})-[r]-(o) RETURN type(r) AS t, r.chunk_id AS c, "
                     "coalesce(o.name, o.study_id) AS o ORDER BY c")
    assert [(r["t"], r["c"]) for r in rels] == [("TESTS", "1:results:0"), ("REGULATES", "1:results:1"),
                                                ("REGULATES", "2:results:0"), ("ASSOCIATED_WITH", "2:results:1"),
                                                ("ASSOCIATED_WITH", "5:results:1")]
    assert neo4j.run("MATCH (n)-[r]->(n) RETURN count(r) AS c")[0]["c"] == 0
    # second run: nothing left to merge
    groups2, _ = m.plan(neo4j.run(m.READ_ENTITIES, labels=list(ENTITY_LABELS)), defs)
    assert not [g for g in groups2 if g["olds"]]

    # new writes: BMP10 as Biomarker keeps the Gene label; Serotonin moves Biomarker -> Drug
    for pmid, label in (("3", "Biomarker"), ("4", "Drug")):
        g = ArticleGraph(pmid, entities=[EntityX("BMP10", "Biomarker", id="LOCAL:biomarker:bmp10"),
                                         EntityX("Serotonin", label, id=f"X:{label}"),
                                         EntityX("SMAD signalling", "Pathway", id="MESH:P1")],
                         relations=[RelationX("REGULATES", "Serotonin", "SMAD signalling", label, "Pathway",
                                              f"{pmid}:results:0", "q")])
        write_article(neo4j.write, g, {"title": "t"}, [{"chunk_id": f"{pmid}:results:0", "section": "results"}],
                      "x", write_many=neo4j.write_many, read=neo4j.run)
    sero = neo4j.run("MATCH (n {name: 'Serotonin'}) RETURN labels(n) AS l, n.entity_type AS t, n.entity_types AS ts")
    assert len(sero) == 1 and sorted(sero[0]["l"]) == ["Drug", "Entity"] and sero[0]["ts"] == ["Biomarker", "Drug"]
    bmp = neo4j.run("MATCH (n {name: 'BMP10'}) RETURN labels(n) AS l")
    assert len(bmp) == 1 and sorted(bmp[0]["l"]) == ["Entity", "Gene"]
    hood = neo4j.run(NEIGHBOURHOOD, id="ENT:serotonin", limit=10)
    assert hood[0]["label"] == "Drug" and {e["other_label"] for e in hood[0]["edges"]} == {"Pathway"}
    assert neo4j.run("MATCH (n:Pathway {name: 'SMAD signalling'}) RETURN count(n) AS c")[0]["c"] == 1

    # a new paper's "Estrogens" joins the existing node through the shared MeSH id
    g = ArticleGraph("6", entities=[EntityX("Estrogens", "Drug", xrefs={"mesh_id": "D004967", "mesh_label": "Estrogens"}),
                                    EntityX("SMAD signalling", "Pathway")],
                     relations=[RelationX("REGULATES", "Estrogens", "SMAD signalling", "Drug", "Pathway", "6:results:0", "q")])
    write_article(neo4j.write, g, {"title": "t"}, [{"chunk_id": "6:results:0", "section": "results"}], "x",
                  write_many=neo4j.write_many, read=neo4j.run)
    assert neo4j.run("MATCH (n:Entity) WHERE n.name STARTS WITH 'Estrogen' RETURN count(n) AS c")[0]["c"] == 1
