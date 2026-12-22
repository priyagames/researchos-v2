"""Idempotent bootstrap: MongoDB collections + indexes, Neo4j constraints.

    python -m app.db.bootstrap            # MongoDB
    python -m app.db.bootstrap --neo4j    # Neo4j only
    python -m app.db.bootstrap --all

Atlas M0 allows only a few search indexes, so exactly two are created: `chunk_vec` (vector) and
`chunk_text` (Atlas Search, lucene.english). If `chunk_vec` exists with a different dimension than
EMBED_DIM it is left alone and reported; pass --recreate-vector to drop and rebuild it.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

from pymongo import ASCENDING, IndexModel
from pymongo.database import Database
from pymongo.operations import SearchIndexModel

from ..core.config import get_settings
from . import mongo

log = logging.getLogger(__name__)

ENTITY_LABELS = ("Drug", "Gene", "Condition", "Outcome", "Biomarker", "Population", "Pathway", "Procedure")


def vector_index_definition(dim: int) -> dict:
    return {"fields": [
        {"type": "vector", "path": "embedding", "numDimensions": dim, "similarity": "cosine"},
        {"type": "filter", "path": "pmid"},
        {"type": "filter", "path": "study_type"},
        {"type": "filter", "path": "section"},
        {"type": "filter", "path": "year"},
        {"type": "filter", "path": "full_text_available"},
    ]}


TEXT_INDEX_DEFINITION = {
    "analyzer": "lucene.english",
    "searchAnalyzer": "lucene.english",
    "mappings": {"dynamic": False, "fields": {
        "text": {"type": "string", "analyzer": "lucene.english"},
        "pmid": {"type": "token"},
        "study_type": {"type": "token"},
        "section": {"type": "token"},
        "year": {"type": "number"},
    }},
}

REGULAR_INDEXES = {
    mongo.CHUNKS: [IndexModel([("pmid", ASCENDING)]), IndexModel([("chunk_id", ASCENDING)], unique=True),
                   IndexModel([("pmid", ASCENDING), ("order", ASCENDING)])],
    mongo.ARTICLES: [IndexModel([("ingest_status", ASCENDING)]), IndexModel([("pmcid", ASCENDING)]),
                     IndexModel([("question_ids", ASCENDING)])],
    mongo.ANSWERS: [IndexModel([("created_at", ASCENDING)])],
    mongo.QUERIES: [IndexModel([("created_at", ASCENDING)])],
    "conversations": [IndexModel([("updated_at", ASCENDING)])],
    "scope_cache": [IndexModel([("created_at", ASCENDING)])],
    mongo.EVAL_QUESTIONS: [IndexModel([("q_id", ASCENDING)], unique=True)],
    mongo.INGEST_JOBS: [IndexModel([("created_at", ASCENDING)])],
}


def bootstrap_mongo(database: Database | None = None, recreate_vector: bool = False, wait: bool = False) -> dict:
    s = get_settings()
    d = mongo.db(database)
    report: dict = {"database": d.name, "created_collections": [], "search_indexes": {}}
    existing = set(d.list_collection_names())
    for name in mongo.ALL_COLLECTIONS:
        if name not in existing:
            d.create_collection(name)
            report["created_collections"].append(name)
    for name, models in REGULAR_INDEXES.items():
        d[name].create_indexes(models)

    chunks = d[mongo.CHUNKS]
    try:
        current = {ix["name"]: ix for ix in chunks.list_search_indexes()}
    except Exception as exc:  # plain mongod without Atlas Search (e.g. mongomock): skip, report
        report["search_indexes"] = {"skipped": f"{type(exc).__name__}: search indexes need Atlas or atlas-local"}
        return report

    vec = current.get("chunk_vec")
    if vec is not None:
        dims = [f.get("numDimensions") for f in (vec.get("latestDefinition") or {}).get("fields", []) if f.get("type") == "vector"]
        if dims and dims[0] != s.embed_dim:
            if recreate_vector:
                chunks.drop_search_index("chunk_vec")
                _wait_gone(chunks, "chunk_vec")
                vec = None
            else:
                report["search_indexes"]["chunk_vec"] = f"EXISTS with {dims[0]} dims but EMBED_DIM={s.embed_dim}; rerun with --recreate-vector"
    if vec is None:
        chunks.create_search_index(SearchIndexModel(definition=vector_index_definition(s.embed_dim),
                                                    name="chunk_vec", type="vectorSearch"))
        report["search_indexes"]["chunk_vec"] = f"created ({s.embed_dim} dims)"
    else:
        report["search_indexes"].setdefault("chunk_vec", "exists")
    if "chunk_text" not in current:
        chunks.create_search_index(SearchIndexModel(definition=TEXT_INDEX_DEFINITION, name="chunk_text", type="search"))
        report["search_indexes"]["chunk_text"] = "created"
    else:
        report["search_indexes"]["chunk_text"] = "exists"
    if wait:
        _wait_ready(chunks, ("chunk_vec", "chunk_text"))
    return report


def _wait_gone(coll, name: str, timeout: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout and any(ix["name"] == name for ix in coll.list_search_indexes()):
        time.sleep(5)


def _wait_ready(coll, names: tuple[str, ...], timeout: int = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = {ix["name"]: ix.get("status") for ix in coll.list_search_indexes()}
        if all(st.get(n) == "READY" for n in names):
            return
        time.sleep(5)
    log.warning("search indexes not READY after %ss", timeout)


NEO4J_CONSTRAINTS = [
    "CREATE CONSTRAINT article_pmid IF NOT EXISTS FOR (n:Article) REQUIRE n.pmid IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT study_id IF NOT EXISTS FOR (n:Study) REQUIRE n.study_id IS UNIQUE",
    *[f"CREATE CONSTRAINT {lbl.lower()}_id IF NOT EXISTS FOR (n:{lbl}) REQUIRE n.id IS UNIQUE" for lbl in ENTITY_LABELS],
    *[f"CREATE INDEX {lbl.lower()}_name IF NOT EXISTS FOR (n:{lbl}) ON (n.name)" for lbl in ENTITY_LABELS],
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
    "CREATE INDEX study_type IF NOT EXISTS FOR (n:Study) ON (n.type)",
    "CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (n:Entity) ON EACH [n.name, n.synonyms_text]",
]


def bootstrap_neo4j() -> dict:
    from . import neo4j
    # The entity name index once listed each type label; it now covers the shared Entity label, so a new type
    # (Procedure) is searchable without another index change. Rebuild it if it still has the old shape.
    old = neo4j.run("SHOW FULLTEXT INDEXES YIELD name, labelsOrTypes WHERE name = 'entity_names' RETURN labelsOrTypes")
    if old and old[0]["labelsOrTypes"] != ["Entity"]:
        neo4j.write("DROP INDEX entity_names IF EXISTS")
    for stmt in NEO4J_CONSTRAINTS:
        neo4j.write(stmt)
    return {"neo4j_constraints": len(NEO4J_CONSTRAINTS), "instance": get_settings().neo4j_instance_name}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Create researchos-v2 collections, indexes and constraints")
    p.add_argument("--neo4j", action="store_true", help="Neo4j only")
    p.add_argument("--all", action="store_true", help="MongoDB and Neo4j")
    p.add_argument("--recreate-vector", action="store_true")
    p.add_argument("--wait", action="store_true", help="wait until search indexes are READY")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    out = {}
    if not a.neo4j or a.all:
        out["mongo"] = bootstrap_mongo(recreate_vector=a.recreate_vector, wait=a.wait)
    if a.neo4j or a.all:
        out["neo4j"] = bootstrap_neo4j()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
