"""MongoDB client and collection accessors (database `researchos_v2`).

Writes go through `bulk_upsert`, which batches (INGEST_BATCH_SIZE) and retries with backoff,
because Atlas M0 allows roughly 100 operations per second.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

from pymongo import MongoClient, UpdateOne
from pymongo.database import Database
from pymongo.errors import AutoReconnect, BulkWriteError, NetworkTimeout, OperationFailure

from ..core.config import get_settings

log = logging.getLogger(__name__)

ARTICLES, CHUNKS = "articles", "chunks"
USERS, PROJECTS, QUERIES, ANSWERS = "users", "projects", "queries", "answers"
EVAL_QUESTIONS, EVAL_RUNS, INGEST_JOBS = "eval_questions", "eval_runs", "ingest_jobs"
EMBED_CACHE = "embed_cache"
DECISION_CACHE = "decision_cache"  # saved question-entity and rerank decisions (core/decisions.py)  # sha256(model|dim|kind|text) -> vector, so the same text is never paid for twice
ALL_COLLECTIONS = (ARTICLES, CHUNKS, USERS, PROJECTS, QUERIES, ANSWERS, EVAL_QUESTIONS, EVAL_RUNS, INGEST_JOBS,
                   EMBED_CACHE, DECISION_CACHE)


@lru_cache
def client() -> MongoClient:
    s = get_settings()
    s.assert_new_instances()  # never connect to the original researchoscv databases
    return MongoClient(s.mongodb_uri.get_secret_value(), appname=s.app_name, retryWrites=True,
                       serverSelectionTimeoutMS=10000, tz_aware=True)


def db(database: Database | None = None) -> Database:
    if database is not None:
        return database
    get_settings().assert_new_instances()
    return client()[get_settings().mongodb_db]


def _retry(fn, attempts: int = 5):
    for i in range(attempts):
        try:
            return fn()
        except (AutoReconnect, NetworkTimeout) as exc:
            wait = min(30, 2 ** i)
            log.warning("mongo %s; retry in %ss", type(exc).__name__, wait)
            time.sleep(wait)
        except OperationFailure as exc:  # Atlas rate limiting on shared tiers
            if exc.code not in (8000, 16500, 50) or i == attempts - 1:
                raise
            time.sleep(min(30, 2 ** i))
    return fn()


def bulk_upsert(coll, docs: Iterable[dict[str, Any]], batch_size: int | None = None,
                fields: tuple[str, ...] | None = None) -> int:
    """Upsert by _id in batches. `fields` limits the $set to those keys (e.g. embeddings only)."""
    size = batch_size or get_settings().ingest_batch_size
    batch: list[UpdateOne] = []
    n = 0

    def flush():
        nonlocal batch, n
        if not batch:
            return
        ops = batch
        try:
            _retry(lambda: coll.bulk_write(ops, ordered=False))
        except BulkWriteError as exc:
            log.error("bulk write errors: %s", exc.details.get("writeErrors", [])[:3])
            raise
        n += len(ops)
        batch = []

    for d in docs:
        body = {k: v for k, v in d.items() if k != "_id" and (fields is None or k in fields)}
        batch.append(UpdateOne({"_id": d["_id"]}, {"$set": body}, upsert=fields is None))
        if len(batch) >= size:
            flush()
    flush()
    return n


def to_stored_vector(vec: list[float], storage: str = "binary"):
    """Embeddings are stored as BSON float32 vectors (binData subtype 9), which Atlas Vector Search indexes
    directly and which take ~4 KB per 1024-d vector instead of ~13 KB as an array of doubles."""
    if storage == "array":
        return [float(x) for x in vec]
    from bson.binary import Binary, BinaryVectorDtype
    return Binary.from_vector([float(x) for x in vec], BinaryVectorDtype.FLOAT32)


def from_stored_vector(v) -> list[float] | None:
    if v is None:
        return None
    if isinstance(v, list):
        return v
    return list(v.as_vector().data)


def storage_stats(database: Database | None = None) -> dict[str, Any]:
    d = db(database)
    try:
        st = d.command("dbStats")
        return {"data_mb": round(st.get("dataSize", 0) / 2**20, 1), "storage_mb": round(st.get("storageSize", 0) / 2**20, 1),
                "index_mb": round(st.get("indexSize", 0) / 2**20, 1), "objects": st.get("objects")}
    except Exception as exc:
        return {"error": type(exc).__name__}


def ping() -> bool:
    try:
        client().admin.command("ping")
        return True
    except Exception:
        return False
