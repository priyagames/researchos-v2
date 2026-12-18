"""Delete ALL data in this app's MongoDB database and Neo4j graph, keeping the structure.

    python3 -m app.db.reset            # shows what will be deleted, then asks you to type the database name
    python3 -m app.db.reset --dry-run  # only shows the counts

Kept: collections, the Atlas vector/text search indexes and the Neo4j constraints/indexes, so there is no need
to run bootstrap again. Deleted: every document in every collection (articles, chunks, uploads, embed_cache,
answers, eval data, jobs, ...) and every Neo4j node and relationship. This cannot be undone.
Refuses to run against the original researchoscv instances.
"""
from __future__ import annotations

import argparse

from ..core.config import get_settings

NEO4J_BATCH = """
MATCH (n) WITH n LIMIT $batch
DETACH DELETE n
RETURN count(*) AS deleted
"""


def mongo_counts(db) -> dict[str, int]:
    return {name: db[name].estimated_document_count() for name in sorted(db.list_collection_names())}


def clear_mongo(db) -> dict[str, int]:
    return {name: db[name].delete_many({}).deleted_count for name in sorted(db.list_collection_names())}


def neo4j_counts(read) -> dict[str, int]:
    return {"nodes": read("MATCH (n) RETURN count(n) AS c")[0]["c"],
            "relationships": read("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]}


def clear_neo4j(read, batch: int = 5000) -> int:
    """Deletes in batches, each its own transaction, so a large graph cannot exhaust a small instance's memory."""
    total = 0
    while True:
        n = read(NEO4J_BATCH, batch=batch)[0]["deleted"]
        total += n
        if n < batch:
            return total


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="only show what would be deleted")
    a = p.parse_args(argv)
    s = get_settings()
    s.assert_new_instances()
    from . import mongo, neo4j
    db = mongo.db()

    def read_write(cypher, **params):
        with neo4j.driver().session(database=s.neo4j_database) as sess:
            return [r.data() for r in sess.run(cypher, **params)]

    mc, nc = mongo_counts(db), neo4j_counts(read_write)
    print(f"MongoDB database '{s.mongodb_db}':")
    for name, n in mc.items():
        print(f"  {name:<16} {n} documents")
    print(f"Neo4j database '{s.neo4j_database}': {nc['nodes']} nodes, {nc['relationships']} relationships")
    if a.dry_run:
        return 0
    if not any(mc.values()) and not nc["nodes"]:
        print("Nothing to delete.")
        return 0
    answer = input(f"\nThis permanently deletes ALL of the above. Type the database name '{s.mongodb_db}' to confirm: ")
    if answer.strip() != s.mongodb_db:
        print("Not confirmed; nothing was deleted.")
        return 1
    deleted = clear_mongo(db)
    print(f"MongoDB: deleted {sum(deleted.values())} documents ({', '.join(f'{k}={v}' for k, v in deleted.items() if v)})")
    print(f"Neo4j: deleted {clear_neo4j(read_write)} nodes (and their relationships)")
    print("Collections, search indexes and constraints are kept; no need to run bootstrap again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
