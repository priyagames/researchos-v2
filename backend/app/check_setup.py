"""Check each external service separately, before bootstrap or running the app.

    cd backend && python -m app.check_setup

Prints OK / FAIL per service with a short reason. Never prints keys, passwords or connection strings.
Costs: one tiny Claude call (~$0.00001) and one tiny Gemini embedding (~$0.000001).
"""
from __future__ import annotations

import re
import sys
import traceback

RESULTS: list[tuple[str, bool, str]] = []


def _clean(msg: str) -> str:
    msg = re.sub(r"mongodb(\+srv)?://[^\s]+", "mongodb://***", msg)
    msg = re.sub(r"(sk-ant-|AIza|lsv2_)[A-Za-z0-9_\-]+", r"\1***", msg)
    return msg.replace("\n", " ")[:300]


def check(name: str):
    def deco(fn):
        try:
            detail = fn() or ""
            RESULTS.append((name, True, detail))
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((name, False, f"{type(exc).__name__}: {_clean(str(exc))}"))
            if "-v" in sys.argv:
                traceback.print_exc()
        return fn
    return deco


def main() -> int:
    print(f"python {sys.version.split()[0]}")
    if sys.version_info < (3, 11):  # noqa: UP036  (the check is for people running an older interpreter)
        print("FAIL  python: researchos-v2 needs Python 3.11 or newer")
        return 1
    from .core.config import get_settings
    s = get_settings()

    @check("settings + guard against old researchoscv instances")
    def _():
        s.assert_new_instances()
        return f"db={s.mongodb_db} neo4j_db={s.neo4j_database} llm={s.llm_provider}:{s.answer_model} embed={s.embed_model}/{s.embed_dim}"

    @check("MongoDB Atlas")
    def _():
        from pymongo import MongoClient
        c = MongoClient(s.mongodb_uri.get_secret_value(), serverSelectionTimeoutMS=15000)
        c.admin.command("ping")
        return f"ping ok, database {s.mongodb_db}: {len(c[s.mongodb_db].list_collection_names())} collections"

    @check("Neo4j")
    def _():
        from neo4j import GraphDatabase

        from .db.neo4j import check_uri
        check_uri(s.neo4j_uri)
        with GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password.get_secret_value())) as d:
            d.verify_connectivity()
            rec = d.execute_query("RETURN 1 AS ok", database_=s.neo4j_database).records
        return f"connected, database {s.neo4j_database}: {rec[0]['ok']}"

    @check(f"LLM ({s.llm_provider}: {s.answer_model})")
    def _():
        from .core.llm import build_llm
        out = build_llm(s).complete("Reply with the single word: ok", "ping", max_tokens=5, name="setup_check")
        return f"model replied: {out[:20]!r}"

    @check(f"Embeddings ({s.embed_model}, {s.embed_dim}-d)")
    def _():
        from .models_ml.embedder import build_embedder
        v = build_embedder(s).embed(["cardiac fibrosis"], kind="query")[0]
        return f"vector of {len(v)} dims"

    @check("LangSmith")
    def _():
        if not s.langsmith_api_key.get_secret_value():
            return "LANGSMITH_API_KEY empty: tracing and LangSmith evals are OFF (app still works)"
        from langsmith import Client
        Client(api_key=s.langsmith_api_key.get_secret_value(), api_url=s.langsmith_endpoint or None).list_datasets(limit=1)
        return f"key works, project {s.langsmith_project}"

    for name, ok, detail in RESULTS:
        print(f"{'OK  ' if ok else 'FAIL'}  {name}: {detail}")
    return 0 if all(ok for _, ok, _ in RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
