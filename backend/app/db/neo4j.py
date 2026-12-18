"""Neo4j driver and session helpers (AuraDB instance `researchoscv`, database `neo4j`).

Cloud connections must use `neo4j+s://` (TLS); a plain bolt:// URI is accepted only for a local
host (a local test instance), never for a remote one.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from neo4j import Driver, GraphDatabase

from ..core.config import get_settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "neo4j", "researchos-v2-neo4j"}


def check_uri(uri: str) -> None:
    u = urlparse(uri)
    if u.scheme in ("neo4j+s", "bolt+s"):
        return
    if u.hostname in LOCAL_HOSTS:
        return
    raise RuntimeError(f"NEO4J_URI must use neo4j+s:// (TLS) for remote host {u.hostname}")


@lru_cache
def driver() -> Driver:
    s = get_settings()
    s.assert_new_instances()  # never connect to the original researchoscv instance
    check_uri(s.neo4j_uri)
    # notifications_min_severity=OFF: Neo4j otherwise logs a warning for every optional property key that no
    # node or relationship has yet (e.g. study_id before the first extraction), which floods the logs
    return GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password.get_secret_value()),
                                max_connection_lifetime=300, notifications_min_severity="OFF")


def run(cypher: str, **params: Any) -> list[dict[str, Any]]:
    s = get_settings()
    records, _, _ = driver().execute_query(cypher, params, database_=s.neo4j_database)
    return [r.data() for r in records]


def write(cypher: str, **params: Any) -> Any:
    s = get_settings()
    _, summary, _ = driver().execute_query(cypher, params, database_=s.neo4j_database, routing_="w")
    return summary.counters


def write_many(statements: list[tuple[str, dict[str, Any]]]) -> None:
    """Run several statements in one write transaction (all or nothing), with the driver's retries."""
    s = get_settings()

    def work(tx):
        for cypher, params in statements:
            tx.run(cypher, params).consume()
    with driver().session(database=s.neo4j_database) as session:
        session.execute_write(work)


def ping() -> bool:
    try:
        driver().verify_connectivity()
        return True
    except Exception:
        return False


def counts() -> dict[str, int]:
    try:
        n = run("MATCH (n) RETURN count(n) AS c")[0]["c"]
        r = run("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
        return {"nodes": n, "relationships": r}
    except Exception:
        return {}
