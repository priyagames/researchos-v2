"""An answer stored by the previous version must still load and render."""
from datetime import UTC, datetime

from app.db import mongo
from app.generation.answer import clean_evidence_table
from app.generation.conversation import answer_doc_to_api

OLD_DOC = {  # exactly the shape the previous version wrote: no accuracy, no scope fields
    "question": "q", "answer": "A [PMID:1 §Results].", "citations": [], "graph_facts": [],
    "study_type_breakdown": {"human": 1}, "conflicts": [], "gaps": ["potassium channels"],
    "insufficient_evidence": False, "invalid_citations": [], "citation_validity": 1.0,
    "abstract_only_pmids": [], "retrieval_mode": "hybrid", "latency_s": 3.0, "trace_id": None,
    "model": "claude-haiku-5-5", "context": [], "retrieval_debug": {}, "summary": "s",
    "evidence_table": [{"finding": "f", "citation": "[PMID:1 §Results]", "pmid": "1", "section": "Results",
                        "study_type": "human", "evidence": "direct", "basis": "primary study"}],
    "evidence_summary": {"direct": 1}, "summary_coverage": 1.0, "summary_uncovered_rows": [],
    "summary_missing_pmids": [], "created_at": datetime.now(UTC), "filters": {}, "use_graph": True, "rerank": True,
}


def test_old_answer_doc_still_loads(svc):
    ins = svc.db[mongo.ANSWERS].insert_one(dict(OLD_DOC))
    doc = svc.db[mongo.ANSWERS].find_one({"_id": ins.inserted_id})
    api = answer_doc_to_api(doc)
    assert api["answer"] == "A [PMID:1 §Results]."
    # the new fields are simply absent; the UI reads them as `a.accuracy || {}` / `== null`
    assert "accuracy" not in api and "claim_support_rate" not in api
    assert api["evidence_table"][0]["finding"] == "f"
    assert "system" not in api["evidence_table"][0]


def test_rows_without_scope_fields_are_filled_in_not_rejected(svc):
    """A row from an older model output (or a model that omits the fields) keeps its finding."""
    rows = clean_evidence_table([{"finding": "f", "citation": "[PMID:1 §Results]", "evidence": "direct",
                                  "study_type": "human", "basis": "primary study"}], {"1"})
    assert len(rows) == 1
    assert all(rows[0][k] == "unstated" for k in ("system", "population", "n", "magnitude", "certainty"))
    assert rows[0]["direction"] == "unstated"


def test_mixed_old_and_new_answers_coexist(svc):
    svc.db[mongo.ANSWERS].insert_one(dict(OLD_DOC))
    svc.db[mongo.ANSWERS].insert_one({**OLD_DOC, "accuracy": {"defects": {"scope": 0}}, "claim_support_rate": 1.0})
    docs = list(svc.db[mongo.ANSWERS].find({}).sort("created_at", 1))
    assert len(docs) == 2 and [("accuracy" in d) for d in docs] == [False, True]
