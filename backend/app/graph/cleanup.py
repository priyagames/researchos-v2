"""Remove entity nodes nothing points at any more.

Re-extracting an article clears its own Study nodes and evidence edges (`writer.CLEAR`), but entity nodes are
shared between articles, so they are never deleted there - correctly, since another article may still cite them.
That leaves orphans behind whenever an article is re-extracted or an entity id changes (a normaliser lookup that
now resolves, or a change to how names are normalised). Orphans are harmless to answers, because every retrieval
path starts from a Study or an edge, but they inflate the graph and muddy entity search.

Reports by default; deletes only with --delete. Chunk, Article and Study nodes are never touched.

    python -m app.graph.cleanup            # count orphans
    python -m app.graph.cleanup --delete   # remove them
"""
from __future__ import annotations

import argparse
import logging

from ..services import get_services
from .queries import ENTITY_LABELS

log = logging.getLogger(__name__)

COUNT = """
MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) AND NOT (n)--()
RETURN coalesce(n.entity_type, labels(n)[0]) AS label, count(*) AS n
"""

DELETE = """
MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) AND NOT (n)--()
WITH n LIMIT $batch
DELETE n
"""


def orphan_counts(read) -> dict[str, int]:
    return {r["label"]: r["n"] for r in read(COUNT, labels=list(ENTITY_LABELS))}


def deleted_count(result: object) -> int:
    """A write returns Neo4j's SummaryCounters, not rows, so the count comes from the counters."""
    return int(getattr(result, "nodes_deleted", 0) or 0)


def delete_orphans(write, batch: int = 1000) -> int:
    """Deletes in batches so a large clean-up cannot exhaust the transaction memory of a small instance.

    Each batch commits on its own, so an interrupted run leaves the graph consistent and re-running simply
    picks up whatever is still orphaned.
    """
    total = 0
    while True:
        n = deleted_count(write(DELETE, labels=list(ENTITY_LABELS), batch=batch))
        total += n
        if n < batch:
            return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delete", action="store_true", help="remove the orphans (default: only report)")
    ap.add_argument("--batch", type=int, default=1000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    svc = get_services()
    counts = orphan_counts(svc.graph_read)
    total = sum(counts.values())
    print(f"orphan entity nodes: {total}")
    for label, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {label:<12} {n}")
    if not total:
        return
    if not args.delete:
        print("\nnothing deleted. Re-run with --delete to remove them.")
        return
    print(f"deleted {delete_orphans(svc.graph_write, args.batch)} orphan entity nodes")


if __name__ == "__main__":
    main()
