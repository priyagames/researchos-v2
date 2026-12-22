"""Answer-quality steps (generation/quality.py): plan, gap search, claim-by-claim citation check."""
from __future__ import annotations

from test_pipeline import fake_hybrid, target  # noqa: F401  (fixture)

from app.db import mongo
from app.generation import quality
from app.generation.answer import answer_question
from app.ingestion.pipeline import Ingestor

CHUNKS = [{"pmid": "1", "section": "results", "section_title": "Results", "chunk_id": "1:results:0",
           "text": "Empagliflozin reduced collagen deposition in TAC mice (n=10)."},
          {"pmid": "2", "section": "results", "section_title": "Results", "chunk_id": "2:results:0",
           "text": "Dapagliflozin lowered heart failure hospitalisation in HFrEF patients."}]


class Verifier:
    """Marks a claim unsupported when its text contains UNSUPPORTED; records the batches it saw."""
    extraction_model = "cheap"

    def __init__(self, fail: bool = False):
        self.fail, self.prompts = fail, []

    def structured(self, system, user, *, tool_name, schema, max_tokens=800, model=None):
        import re
        assert tool_name == "verify_claims" and model == "cheap"
        if self.fail:
            raise RuntimeError("judge down")
        self.prompts.append(user)
        ids = re.findall(r"^### (C\d+)\nCLAIM: (.*)$", user, re.M)
        return {"verdicts": [{"id": i, "support": "no" if "UNSUPPORTED" in c else
                              ("partial" if "PARTIAL" in c else "yes"), "reason": "r"} for i, c in ids]}


ANSWER = ("## Animal\n"
          "- Empagliflozin reduced collagen deposition in TAC mice [PMID:1 §Results]. "
          "UNSUPPORTED it also cured arrhythmia [PMID:1 §Results].\n"
          "- UNSUPPORTED claim alone on its bullet [PMID:2 §Results].\n"
          "## Human\n- PARTIAL dapagliflozin halved hospitalisation [PMID:2 §Results].")
SUMMARY = "- Empagliflozin reduced collagen deposition [PMID:1 §Results].\n- UNSUPPORTED summary bullet [PMID:2 §Results]."
ROWS = [{"finding": "Empagliflozin reduced collagen", "citation": "[PMID:1 §Results]", "pmid": "1"},
        {"finding": "UNSUPPORTED row", "citation": "[PMID:2 §Results]", "pmid": "2"}]


def test_verify_removes_unsupported_claims_everywhere_and_keeps_the_rest():
    v = Verifier()
    text, summary, rows, rep = quality.verify_citations(v, ANSWER, SUMMARY, ROWS, CHUNKS, [], batch=3)
    assert "UNSUPPORTED" not in text and "UNSUPPORTED" not in summary
    assert "Empagliflozin reduced collagen deposition in TAC mice [PMID:1 §Results]." in text
    assert "PARTIAL dapagliflozin" in text  # partly supported claims stay
    assert "\n- \n" not in text and "## Human" in text  # the emptied bullet is gone, headings stay
    assert len(rows) == 2  # rows are not checked themselves; PMID:2 §Results is still cited by the partial claim
    assert rep["status"] == "ok" and rep["removed"] == 3 and rep["partial"] == 1 and rep["supported"] == 2
    assert rep["rechecked"] == 3  # every removal had a second look at the whole article first
    assert len(v.prompts) >= 3  # batched, in parallel
    assert "TAC mice (n=10)" in "".join(v.prompts)  # each claim is shown the passage it cites


def test_verify_fails_open():
    text, summary, rows, rep = quality.verify_citations(Verifier(fail=True), ANSWER, SUMMARY, ROWS, CHUNKS, [])
    assert (text, summary, rows) == (ANSWER, SUMMARY, ROWS) and rep["status"] == "failed"


def test_claims_split_by_sentence_and_skip_headings():
    claims = quality.answer_claims("## Human [PMID:1 §Results]\n- A is up [PMID:1 §Results]. B is down. "
                                   "C is flat [PMID:2 §Results].\nNo citation here.")
    assert claims == ["A is up [PMID:1 §Results].", "C is flat [PMID:2 §Results]."]  # uncited sentences skipped


def test_plan_is_cleaned_and_cached(svc):
    class P:
        extraction_model, n = "cheap", 0

        def structured(self, *a, **k):
            P.n += 1
            return {"aspects": [{"aspect": " Monocrotaline ", "keywords": "monocrotaline", "query": "MCT rat PAH"},
                                {"aspect": ""}, {"aspect": "SuHx", "keywords": "", "query": ""}]}
    a1 = quality.plan_aspects(P(), "Compare PAH models?", svc.db)
    a2 = quality.plan_aspects(P(), "compare  PAH models?", svc.db)
    assert a1 == a2 and P.n == 1
    assert a1 == [{"id": "A1", "aspect": "Monocrotaline", "keywords": "monocrotaline", "query": "MCT rat PAH"},
                  {"id": "A2", "aspect": "SuHx", "keywords": "SuHx", "query": "SuHx"}]
    assert "A2: SuHx" in quality.plan_prompt(a1)


def test_uncovered_aspects_uses_keywords():
    aspects = [{"id": "A1", "aspect": "x", "keywords": "collagen", "query": "q"},
               {"id": "A2", "aspect": "y", "keywords": "Sugen hypoxia", "query": "q"}]
    assert [a["id"] for a in quality.uncovered_aspects(aspects, CHUNKS)] == ["A2"]


def test_answer_uses_plan_gap_search_and_check(svc, fake_hybrid, monkeypatch):  # noqa: F811
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])

    def plan(*a, **k):
        return [{"id": "A1", "aspect": "fibrosis", "keywords": "fibrosis", "query": "fibrosis"},
                {"id": "A2", "aspect": "zebrafish regeneration", "keywords": "zebrafish", "query": "zebrafish heart"}]
    monkeypatch.setattr(quality, "plan_aspects", plan)
    searched = []

    def fake_aspect_search(svc_, aspects, filters, have, per_aspect=3, max_total=12):
        searched.extend(a["id"] for a in aspects)
        return []
    monkeypatch.setattr(quality, "aspect_search", fake_aspect_search)
    res = answer_question(svc, "Does empagliflozin reduce cardiac fibrosis?")
    assert searched == ["A2"]  # only the part with no evidence gets a targeted search
    assert "A2: zebrafish regeneration" in svc.llm.prompts["answer"]
    assert [a["id"] for a in res.aspects] == ["A1", "A2"]
    assert res.citation_check["status"] == "ok" and res.citation_check["checked"] >= 1
    assert "verify_claims" in svc.llm.calls and "citation_check" in res.retrieval_debug["timings"]


def test_answer_steps_can_be_switched_off(svc, fake_hybrid):  # noqa: F811
    Ingestor(svc).run([target("900002", "PMC900002")])
    svc.settings.answer_plan = svc.settings.citation_check = False
    n = len(svc.llm.calls)
    res = answer_question(svc, "Does empagliflozin reduce cardiac fibrosis?")
    assert "answer_plan" not in svc.llm.calls[n:] and "verify_claims" not in svc.llm.calls[n:]
    assert "verify_scope_claims" in svc.llm.calls[n:]  # the separate scope verifier remains enabled
    assert res.aspects == [] and res.citation_check == {}
    assert svc.db[mongo.ANSWERS].count_documents({}) == 1


def test_aspect_search_adds_new_ranked_passages_only(svc, fake_hybrid):  # noqa: F811
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    have = {c["_id"] for c in svc.db[mongo.CHUNKS].find({"pmid": "900002"})}
    aspects = [{"id": "A1", "aspect": "a", "keywords": "k", "query": "empagliflozin fibrosis"}]
    added = quality.aspect_search(svc, aspects, None, set(have), per_aspect=2, max_total=5)
    assert added and len(added) <= 2 and all(c["_id"] not in have for c in added)
    assert all(c["aspect_search"] == "A1" and "rerank_score" in c and "article_title" in c for c in added)
    assert quality.aspect_search(svc, [], None, set()) == []


def test_rows_go_with_their_citation_and_best_passage_is_shown():
    chunks = [{"pmid": "7", "section": "introduction", "section_title": "Introduction", "chunk_id": f"7:intro:{i}",
               "text": f"Unrelated background paragraph number {i} about registries."} for i in range(6)]
    chunks.append({"pmid": "7", "section": "introduction", "section_title": "Introduction", "chunk_id": "7:intro:9",
                   "text": "Men with PAH had higher estradiol and lower DHEA-S than matched controls."})
    v = Verifier()
    answer = "- Men with PAH had higher estradiol and lower DHEA-S [PMID:7 §Introduction].\n- UNSUPPORTED x [PMID:8 §Results]."
    rows = [{"finding": "x", "citation": "[PMID:8 §Results]", "pmid": "8"},
            {"finding": "E2", "citation": "[PMID:7 §Introduction]", "pmid": "7"}]
    text, _, rows, rep = quality.verify_citations(v, answer, "", rows, chunks, [])
    assert "DHEA-S than matched controls" in v.prompts[0]  # the matching passage, though it is the 7th of its section
    assert [r["pmid"] for r in rows] == ["7"] and "UNSUPPORTED" not in text


def test_second_look_keeps_a_claim_supported_elsewhere_in_the_article():
    chunks = [{"pmid": "5", "section": "results", "section_title": "Results", "chunk_id": "5:r:0",
               "text": "Body weight did not change."},
              {"pmid": "5", "section": "discussion", "section_title": "Discussion", "chunk_id": "5:d:0",
               "text": "Empagliflozin reduced myocardial fibrosis by 40 percent."}]

    class Strict(Verifier):
        def structured(self, system, user, **k):  # "no" unless the supporting sentence is shown
            import re
            self.prompts.append(user)
            ids = re.findall(r"^### (C\d+)\n", user, re.M)
            ok = "fibrosis by 40 percent" in user
            return {"verdicts": [{"id": i, "support": "yes" if ok else "no"} for i in ids]}
    v = Strict()
    text, _, _, rep = quality.verify_citations(v, "- Empagliflozin reduced fibrosis by 40% [PMID:5 §Results].",
                                               "", [], chunks, [])
    assert "reduced fibrosis" in text and rep["removed"] == 0 and rep["rechecked"] == 1 and len(v.prompts) == 2


def test_check_sends_a_shared_passage_once():
    v = Verifier()
    answer = "\n".join(f"- Empagliflozin finding {i} in TAC mice [PMID:1 §Results]." for i in range(5))
    quality.verify_citations(v, answer, "", [], CHUNKS, [], batch=12)
    assert len(v.prompts) == 1 and v.prompts[0].count("collagen deposition in TAC mice") == 1
    assert v.prompts[0].count("CITED: P1") == 5
