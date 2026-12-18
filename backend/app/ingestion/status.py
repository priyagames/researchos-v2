"""Ingestion status: how many workbook articles are loaded, finished, failed or missing.

    python -m app.ingestion.status            # summary
    python -m app.ingestion.status --list     # also list the failed and missing articles
"""
from __future__ import annotations

import argparse
from collections import Counter

from ..db import mongo
from ..services import get_services
from .pipeline import targets_from_excel


def status(svc, excel: str, sheet: str = "") -> dict:
    db = svc.db
    targets = targets_from_excel(excel, sheet, svc)
    want = {(t.pmid or t.pmcid): t for t in targets}
    docs = {d["_id"]: d for d in db[mongo.ARTICLES].find({}, {"ingest_status": 1, "full_text_source": 1, "error": 1,
                                                              "source_row": 1})}
    by_status = Counter(d.get("ingest_status") for d in docs.values())
    missing = [t for k, t in want.items() if k not in docs]
    failed = [(k, d) for k, d in docs.items() if d.get("ingest_status") == "failed"]
    unfinished = [(k, d) for k, d in docs.items() if d.get("ingest_status") in ("parsed", "embedded")]
    return {
        "workbook_unique_articles": len(want),
        "in_database": len(docs),
        "graphed_done": by_status.get("graphed", 0),
        "unfinished_parsed_or_embedded": len(unfinished),
        "failed": len(failed),
        "not_loaded_yet": len(missing),
        "full_text_sources": dict(Counter(d.get("full_text_source") for d in docs.values())),
        "chunks": db[mongo.CHUNKS].count_documents({}),
        "chunks_embedded": db[mongo.CHUNKS].count_documents({"embedding": {"$ne": None}}),
        "storage": mongo.storage_stats(db),
        "_missing": missing, "_failed": failed, "_unfinished": unfinished,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Show ingestion status against the article workbook")
    p.add_argument("--excel", default=None)
    p.add_argument("--list", action="store_true", help="list failed, unfinished and missing articles")
    a = p.parse_args(argv)
    svc = get_services()
    s = status(svc, a.excel or svc.settings.articles_excel, svc.settings.articles_sheet)
    done = s["graphed_done"] == s["workbook_unique_articles"] and not s["failed"] and not s["not_loaded_yet"]
    print(f"Workbook articles (unique) : {s['workbook_unique_articles']}")
    print(f"In database                : {s['in_database']}")
    print(f"  done (graphed)           : {s['graphed_done']}")
    print(f"  unfinished               : {s['unfinished_parsed_or_embedded']}")
    print(f"  failed                   : {s['failed']}")
    print(f"Not loaded yet             : {s['not_loaded_yet']}")
    print(f"Full text sources          : {s['full_text_sources']}")
    print(f"Chunks / embedded          : {s['chunks']} / {s['chunks_embedded']}")
    st = s["storage"]
    if "storage_mb" in st:
        print(f"Atlas storage              : {st['storage_mb']} MB data+{st['index_mb']} MB indexes (M0 limit 512 MB)")
    print("STATUS: COMPLETE" if done else "STATUS: run the pipeline again to load the rest (it resumes)")
    if a.list:
        for k, d in s["_failed"]:
            print(f"FAILED   {k} (row {d.get('source_row')}): {(d.get('error') or '')[:150]}")
        for k, d in s["_unfinished"]:
            print(f"UNFINISHED {k} (row {d.get('source_row')}): {d.get('ingest_status')}")
        for t in s["_missing"]:
            print(f"MISSING  {t.article_id} (row {t.source_row}) PMID {t.pmid or '-'} PMCID {t.pmcid or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
