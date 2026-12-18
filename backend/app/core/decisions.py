"""Saved decisions, so the same question selects the same papers on every run.

Claude's Messages API (version 2026-10-21) no longer accepts temperature/top_p/top_k, so its calls always sample.
Two calls decide WHICH papers a question reaches: the question-entity call (which graph neighbourhood is searched)
and the LLM rerank (which passages, and therefore which papers, come first and are read in full). Their results
are stored in MongoDB (`decision_cache`) the first time and reused afterwards:

- question entities: keyed by model + normalised question;
- rerank scores: keyed by model + normalised question + passage text, one entry per passage, so a passage added
  to the corpus later is scored once and every earlier score stays as it was.

The written answer is NOT cached here (the answer cache in generation/conversation.py handles repeats).
Clearing: `python3 -m app.db.reset` deletes everything, or drop the `decision_cache` collection.
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime
from typing import Any

log = logging.getLogger(__name__)

COLLECTION = "decision_cache"


def norm_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip(" ?.!")[:2000]


def key(kind: str, model: str, *parts: str) -> str:
    return hashlib.sha256("\x1f".join([kind, model, *parts]).encode()).hexdigest()


def get_many(coll, keys: list[str]) -> dict[str, Any]:
    if coll is None or not keys:
        return {}
    try:
        return {d["_id"]: d["v"] for d in coll.find({"_id": {"$in": list(set(keys))}}, {"v": 1})}
    except Exception as exc:  # a cache problem must never break a question
        log.debug("decision cache read failed: %s", exc)
        return {}


def put_many(coll, kind: str, items: dict[str, Any]) -> None:
    if coll is None or not items:
        return
    now = datetime.now(UTC)
    try:
        from pymongo import UpdateOne
        coll.bulk_write([UpdateOne({"_id": k}, {"$set": {"v": v, "kind": kind, "at": now}}, upsert=True)
                         for k, v in items.items()], ordered=False)
    except Exception as exc:
        log.debug("decision cache write failed: %s", exc)
