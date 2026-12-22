"""Conversations: follow-up questions with context, saved history, and instant replay of repeated questions.

- A conversation is a thread of turns stored in Mongo (`conversations`). Each turn points at its stored answer.
- A follow-up ("what about in animal models?") is rewritten by the extraction model into a standalone question
  before retrieval, so search finds the right passages. The last few turns are also given to the answer prompt
  as context; they are never evidence (only the newly retrieved passages can be cited).
- A first question that was already answered with the same settings and the same corpus is served from the
  stored answer (no Claude cost). Any re-ingestion, prompt change or model/setting change invalidates it.
"""
from __future__ import annotations

import hashlib
import re
import secrets
from datetime import UTC, datetime
from typing import Any

from bson import ObjectId

from ..db import mongo

CONVERSATIONS = "conversations"
ANSWER_CACHE = "answer_cache"
HISTORY_TURNS = 3          # turns given to the answer prompt and the rewriter
HISTORY_ANSWER_CHARS = 1500
ID_RE = re.compile(r"^[a-f0-9]{24}$")

REWRITE_SYSTEM = """Rewrite the user's latest question as one standalone question for a literature search, using the
earlier conversation only to resolve references ("it", "these", "that pathway", "in animals?"). Keep the user's
scientific terms. If the latest question is already standalone, return it unchanged. Output only the question."""


def norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip(" ?.!")


def corpus_fingerprint(db) -> str:
    """Changes whenever articles are (re)ingested, so stored answers are never reused across corpus changes."""
    n = db[mongo.ARTICLES].count_documents({"ingest_status": "graphed"})
    last = db[mongo.ARTICLES].find_one({}, {"updated_at": 1}, sort=[("updated_at", -1)])
    return f"{n}:{(last or {}).get('updated_at')}"


def answer_cache_key(svc, question: str, filters: dict, use_graph: bool, rerank: bool,
                     extra_coverage: bool = False) -> str:
    from .prompts import PROMPT_VERSION
    s = svc.settings
    parts = [norm_question(question), repr(sorted((filters or {}).items())), str(use_graph), str(rerank),
             str(extra_coverage),
             str(s.full_article_top_n if extra_coverage else 0),
             str(s.context_token_budget if extra_coverage else 0),
             svc.llm.answer_model, s.embed_model, s.rerank_backend, s.effective_rerank_model, str(s.rerank_top_k),
             str(s.retrieve_candidates), str(s.max_chunks_per_article), PROMPT_VERSION, corpus_fingerprint(svc.db)]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def new_id() -> str:
    return secrets.token_hex(12)


def get(db, conv_id: str) -> dict | None:
    return db[CONVERSATIONS].find_one({"_id": conv_id}) if ID_RE.match(conv_id or "") else None


def history_for_prompt(db, conv: dict | None) -> list[dict]:
    if not conv or not conv.get("turns"):
        return []
    turns = conv["turns"][-HISTORY_TURNS:]
    docs = {d["_id"]: d for d in db[mongo.ANSWERS].find(
        {"_id": {"$in": [ObjectId(t["answer_id"]) for t in turns]}}, {"answer": 1})}
    out = []
    for t in turns:
        a = (docs.get(ObjectId(t["answer_id"])) or {}).get("answer", "")
        out.append({"question": t["question"], "answer": a[:HISTORY_ANSWER_CHARS] + ("…" if len(a) > HISTORY_ANSWER_CHARS else "")})
    return out


def rewrite_followup(llm, history: list[dict], question: str) -> str:
    if not history:
        return question
    convo = "\n\n".join(f"Q{i + 1}: {h['question']}\nA{i + 1} (excerpt): {h['answer'][:600]}" for i, h in enumerate(history))
    try:
        out = llm.complete(REWRITE_SYSTEM, f"Earlier conversation:\n{convo}\n\nLatest question: {question}",
                           max_tokens=200, model=llm.extraction_model, name="rewrite_followup").strip().strip('"')
    except Exception:  # rewriting is an aid; never fail the answer because of it
        return question
    return out if 5 <= len(out) <= 1000 else question


def cached_answer(svc, key: str) -> dict | None:
    hit = svc.db[ANSWER_CACHE].find_one({"_id": key})
    if not hit:
        return None
    doc = svc.db[mongo.ANSWERS].find_one({"_id": hit["answer_id"]})
    if not doc:
        return None
    return answer_doc_to_api(doc)


def remember_answer(svc, key: str, answer_id: str) -> None:
    """Only ever called for a complete answer: a blank or partial one must not be served again from history."""
    svc.db[ANSWER_CACHE].replace_one({"_id": key}, {"_id": key, "answer_id": ObjectId(answer_id),
                                                    "created_at": datetime.now(UTC)}, upsert=True)


def answer_doc_to_api(doc: dict) -> dict:
    out = {k: v for k, v in doc.items() if k not in ("_id", "created_at", "filters", "use_graph", "rerank")}
    out["answer_id"] = str(doc["_id"])
    return out


def add_turn(db, conv_id: str | None, question: str, standalone: str, answer_id: str, cached: bool) -> dict:
    now = datetime.now(UTC)
    turn = {"question": question, "standalone_question": standalone if standalone != question else None,
            "answer_id": answer_id, "cached": cached, "created_at": now}
    if conv_id and get(db, conv_id):
        db[CONVERSATIONS].update_one({"_id": conv_id}, {"$push": {"turns": turn}, "$set": {"updated_at": now}})
    else:
        conv_id = new_id()
        db[CONVERSATIONS].insert_one({"_id": conv_id, "title": question[:120], "created_at": now, "updated_at": now,
                                      "turns": [turn]})
    return {"conversation_id": conv_id, "turn": len(get(db, conv_id)["turns"])}


def list_conversations(db, limit: int = 30) -> list[dict[str, Any]]:
    rows = db[CONVERSATIONS].find({}, {"title": 1, "updated_at": 1}).sort("updated_at", -1).limit(limit)
    out = [{"id": r["_id"], "title": r.get("title"), "updated_at": r.get("updated_at")} for r in rows]
    counts = {d["_id"]: d["n"] for d in db[CONVERSATIONS].aggregate(
        [{"$match": {"_id": {"$in": [o["id"] for o in out]}}}, {"$project": {"n": {"$size": "$turns"}}}])}
    for o in out:
        o["turns"] = counts.get(o["id"], 0)
    return out


def load_conversation(db, conv_id: str) -> dict | None:
    conv = get(db, conv_id)
    if not conv:
        return None
    ids = [ObjectId(t["answer_id"]) for t in conv["turns"]]
    docs = {d["_id"]: d for d in db[mongo.ANSWERS].find({"_id": {"$in": ids}})}
    turns = []
    for t in conv["turns"]:
        d = docs.get(ObjectId(t["answer_id"]))
        if d:
            turns.append({**answer_doc_to_api(d), "question": t["question"], "standalone_question": t.get("standalone_question"),
                          "cached": t.get("cached", False), "asked_at": t.get("created_at")})
    return {"id": conv["_id"], "title": conv.get("title"), "created_at": conv.get("created_at"), "turns": turns}


def delete_conversation(db, conv_id: str) -> bool:
    """Removes the thread from history. Stored answers stay (they back the answer cache and evaluation)."""
    return bool(ID_RE.match(conv_id or "")) and db[CONVERSATIONS].delete_one({"_id": conv_id}).deleted_count == 1
