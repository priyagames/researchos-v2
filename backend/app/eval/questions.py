"""Load the evaluation questions into MongoDB `eval_questions` (Addendum A5).

Ground truth: when the article workbook maps articles to question ids (e.g. a "Question IDs" column),
each question gets `expected_pmids` and each article gets `question_ids`. In the supplied catalogue this
mapping is a PRELIMINARY candidate list (not expert-reviewed), so recall against it measures coverage of
the candidate list, not correctness; the report says so.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from ..db import mongo
from ..ingestion.corpus_check import check_rows
from ..ingestion.excel_loader import load_articles, load_questions
from ..services import Services

TYPE_WORDS = {"human": r"\b(human|patients?|clinical|cohort|GWAS|Mendelian)\b", "animal": r"\b(animal|mouse|mice|rat|murine)\b",
              "ex_vivo": r"\bex vivo\b", "in_vitro": r"\b(in vitro|cell|cultured)\b"}


def expected_types(text: str | None) -> list[str]:
    return [t for t, pat in TYPE_WORDS.items() if text and re.search(pat, text, re.I)]


def question_article_map(articles_excel: str, sheet: str = "") -> dict[str, list[str]]:
    _, rows = load_articles(articles_excel, sheet)
    entries = check_rows(rows, resolver=None, pdf_dir=Path("/nonexistent"))
    out: dict[str, list[str]] = {}
    for e in entries:
        if e.status == "duplicate":
            continue
        key = e.pmid or e.pmcid
        for q in e.question_ids:
            if key and key not in out.setdefault(q, []):
                out[q].append(key)
    return out


def load_questions_into_db(svc: Services, questions_file: str, sheet: str = "", articles_excel: str | None = None,
                           golden_file: str | None = None) -> dict:
    _, qs = load_questions(questions_file, sheet)
    golden = {}
    if golden_file and Path(golden_file).exists():
        from .golden import read_golden
        golden = read_golden(golden_file)
    qmap = question_article_map(articles_excel) if articles_excel and Path(articles_excel).exists() else {}
    db = svc.db
    now = datetime.now(UTC)
    docs = []
    for q in qs:
        docs.append({"_id": q.q_id, "q_id": q.q_id, "question": q.question, "category": q.category,
                     "expected_pmids": qmap.get(q.q_id, []),
                     "expected_study_types": expected_types(q.expected_direct),
                     "expected_direct": q.expected_direct, "expected_indirect": q.expected_indirect,
                     "notes": q.notes, "source_row": q.source_row, "ground_truth": "preliminary_catalogue" if qmap else "none",
                     "updated_at": now, **_golden_fields(golden, q.q_id)})
    mongo.bulk_upsert(db[mongo.EVAL_QUESTIONS], docs)
    for qid, pmids in qmap.items():  # mirror the mapping on the articles
        db[mongo.ARTICLES].update_many({"_id": {"$in": pmids}}, {"$addToSet": {"question_ids": qid}})
    return {"questions": len(docs), "with_expected_pmids": sum(1 for d in docs if d["expected_pmids"]),
            "with_golden_key_points": sum(1 for d in docs if d.get("golden_key_points"))}


def _golden_fields(golden: dict, q_id: str) -> dict:
    from .golden import key_points, library_number
    n = library_number(q_id)
    g = golden.get(n) if n is not None else None
    if not g:
        return {}
    return {"golden_title": g["title"], "golden_expected": g["expected"], "golden_key_points": key_points(g["expected"])}
