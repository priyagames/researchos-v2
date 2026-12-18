"""Answer quality and evaluation: diversity cap, graph-fact citations, golden key points, cheap eval modes."""
from __future__ import annotations

import pytest

from app.db import mongo
from app.eval.golden import coverage, key_points, library_number, parse_golden_text
from app.generation.answer import validate_citations
from app.retrieval.pipeline import diversify

GOLDEN = """ Disease mechanisms and pathophysiology (Questions 1–10)
 2. Signaling pathways in endothelial dysfunction
   Expected answer: Key pathways include eNOS–NO–cGMP, PI3K–AKT, MAPK, NF-κB, TGF-β/SMAD, BMP/BMPR, Notch and
   endothelin signaling. Dysfunction commonly reduces NO and increases ROS, adhesion molecules, permeability and vasoconstriction.

 6. Molecular mechanisms of cardiac fibrosis
   Expected answer: Injury and inflammation activate fibroblasts into matrix-producing myofibroblasts. TGF-β/SMAD, angiotensin II,
   endothelin, PDGF and mechanotransduction promote collagen deposition.
ResearchOS | Expected-answer companion                                     Page 1
 37. SGLT2 inhibitor evidence across HF populations
   Expected answer: Randomized trials support SGLT2 inhibitors across HFrEF, HFmrEF and HFpEF. Summarize trial populations, endpoints and safety.
"""


def test_diversify_caps_per_article_and_fills():
    ranked = [{"pmid": "A", "i": i} for i in range(6)] + [{"pmid": "B", "i": 9}]
    top = diversify(ranked, top_k=5, per_article=2)
    assert [c["pmid"] for c in top].count("A") == 4 and any(c["pmid"] == "B" for c in top)
    assert [c["i"] for c in top] == sorted(c["i"] for c in top)  # rank order kept
    only_a = diversify(ranked[:6], top_k=5, per_article=2)
    assert len(only_a) == 5  # cap relaxed when there is nothing else to show
    assert diversify(ranked, 3, 0) == ranked[:3]


def test_graph_fact_citations_are_valid():
    chunks = [{"pmid": "1", "section": "results", "section_title": "Results", "chunk_id": "1:results:0"}]
    facts = [{"pmid": "2", "chunk_id": "2:abstract:0", "study_type": "in_vitro", "full_text_available": False}]
    text, cites, invalid, total = validate_citations("A [PMID:1 §Results]. B [PMID:2 §abstract]. C [PMID:3 §Results].",
                                                     chunks, facts)
    assert total == 3 and invalid == ["PMID:3 §Results"]
    assert {c.pmid for c in cites} == {"1", "2"}
    two = next(c for c in cites if c.pmid == "2")
    assert two.full_text_available is False and two.study_type == "in_vitro"


def test_golden_parse_and_key_points():
    g = parse_golden_text(GOLDEN)
    assert sorted(g) == [2, 6, 37]
    kp = key_points(g[2]["expected"])
    assert {"MAPK", "BMP/BMPR", "Notch", "permeability", "vasoconstriction"} <= set(kp)
    assert not any(p.lower().startswith("summarize") for p in key_points(g[37]["expected"]))
    assert library_number("Q2") == 2 and library_number("x") is None


def test_golden_coverage_uses_synonyms():
    pts = ["eNOS–NO–cGMP", "MAPK", "endothelin signaling", "permeability", "adhesion molecules", "NF-κB"]
    text = ("Nitric oxide from eNOS signals via soluble guanylate cyclase/cGMP. ET-1 acts via ETA receptors. "
            "VCAM-1 and ICAM-1 rise; NF-kB is activated; barrier disruption increases leak.")
    cov, missing = coverage(pts, text)
    assert missing == ["MAPK"] and cov == round(5 / 6, 3)


@pytest.fixture
def ingested(svc, monkeypatch):
    from test_pipeline import target

    from app.ingestion.pipeline import Ingestor
    from app.retrieval import pipeline as rp

    def hybrid(db, query, qvec, filters=None, limit=60, **kw):
        docs = list(db[mongo.CHUNKS].find(rp._mongo_post_filter(filters or {})))
        for d in docs:
            d.pop("embedding", None)
            d["score"] = 1.0
        return {"chunks": docs[:limit], "mode": "test", "vector": [], "text": []}
    monkeypatch.setattr(rp, "hybrid_search", hybrid)
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    import app.services as services
    monkeypatch.setattr(services, "_default", svc)
    return svc


def test_eval_retrieval_only_and_answer_cache(ingested):
    from app.eval import run_eval as ev
    svc = ingested
    q = {"q_id": "Q6", "question": "Does empagliflozin reduce cardiac fibrosis?", "expected_pmids": ["900002"],
         "golden_key_points": ["cardiac fibrosis", "MAPK"]}
    calls = len(svc.llm.calls)
    rows = ev.evaluate([q], ev.in_process_ask(), variants=False, retrieval_only=True)
    assert rows[0]["mode"] == "retrieval_only" and "answer" not in rows[0]
    assert sorted(svc.llm.calls[calls:]) == ["question_entities", "question_scope"]  # no answer call
    assert rows[0]["golden_coverage_retrieved"] == 0.5 and rows[0]["golden_missing_in_retrieved"] == "MAPK"
    assert rows[0]["recall@5_post_rerank"] == 1.0

    ask = ev.in_process_ask(use_cache=True)
    first = ev.evaluate([q], ask, variants=False)[0]
    n_answers = svc.llm.calls.count("answer")
    second = ev.evaluate([q], ask, variants=False)[0]
    assert not first["cached"] and second["cached"] and svc.llm.calls.count("answer") == n_answers
    assert first["golden_coverage_answer"] == second["golden_coverage_answer"]
    assert "t_rerank_s" in first and "t_generate_s" in first
    # a corpus change invalidates the cache
    svc.db[mongo.ARTICLES].update_one({"_id": "900002"}, {"$set": {"updated_at": __import__("datetime").datetime(2099, 1, 1)}})
    third = ev.evaluate([q], ask, variants=False)[0]
    assert not third["cached"]


def test_not_covered_line_does_not_count_as_coverage():
    from app.eval.golden import answer_body, declared_gaps
    ans = "NF-kB drives VCAM-1 [PMID:1 §Results].\n\nNot covered by the retrieved evidence: BMP/BMPR signalling; MAPK."
    cov, missing = coverage(["NF-κB", "BMP/BMPR", "MAPK"], answer_body(ans))
    assert missing == ["BMP/BMPR", "MAPK"] and cov == round(1 / 3, 3)
    assert declared_gaps(missing, ans) == ["BMP/BMPR", "MAPK"]


def test_load_questions_from_the_pipeline_includes_the_golden_answers(svc, tmp_path, monkeypatch):
    """--load-questions must load GOLDEN_FILE too: without it every golden coverage score is silently blank."""
    import app.eval.questions as q
    calls = {}

    def spy(_svc, questions_file, sheet="", articles_excel=None, golden_file=None):
        calls.update(questions_file=questions_file, golden_file=golden_file)
        return {"questions": 0}

    monkeypatch.setattr(q, "load_questions_into_db", spy)
    svc.settings.golden_file = str(tmp_path / "expected_answers.pdf")
    monkeypatch.setattr("app.ingestion.pipeline.get_services", lambda: svc)
    empty = tmp_path / "none.txt"
    empty.write_text("")
    from app.ingestion.pipeline import main
    main(["--pmids", str(empty), "--load-questions"])
    assert calls["golden_file"] == svc.settings.golden_file
