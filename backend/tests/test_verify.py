"""Accuracy checks: scope fidelity, quantity, absence, selection and strength (app/generation/verify.py).

The failure modes here are the ones a grounded answer still gets wrong: the citation is real, the passage exists,
and the sentence still says more than the passage does.
"""
from __future__ import annotations

from app.generation.answer import clean_evidence_table
from app.generation.verify import (
    Claim,
    absence_defects,
    passages_for,
    quantity_defects,
    scope_gaps,
    split_claims,
    strength_defect,
    tier_index,
    verify_answer,
)

CHUNKS = [
    {"pmid": "1", "section": "results", "section_title": "Results", "chunk_id": "1:results:0",
     "text": "TNF-alpha reduced BMPR2 mRNA by more than 50% in pulmonary artery smooth muscle cells."},
    {"pmid": "2", "section": "body", "section_title": "Body", "chunk_id": "2:body:0",
     "text": "Recombinant BMP9 reversed pulmonary hypertension in monocrotaline rats."},
]


def test_split_claims_takes_cited_sentences_only():
    text = ("## Animal\n"
            "- BMP9 reversed disease in rats [PMID:2 §Body]. A second sentence with no citation.\n"
            "Not covered by the retrieved evidence: potassium channels [PMID:1 §Results].\n")
    claims = split_claims(text)
    assert [c.text for c in claims] == ["BMP9 reversed disease in rats [PMID:2 §Body]."]
    assert claims[0].keys == [("2", "Body")] and claims[0].where == "answer"


def test_passages_for_matches_section_or_whole_article():
    assert [p["chunk_id"] for p in passages_for([("1", "Results")], CHUNKS)] == ["1:results:0"]
    assert [p["chunk_id"] for p in passages_for([("1", "")], CHUNKS)] == ["1:results:0"]
    assert passages_for([("9", "Results")], CHUNKS) == []


def test_quantity_defect_flags_a_number_absent_from_the_passage():
    ok = Claim("TNF-alpha cut BMPR2 mRNA by over 50% [PMID:1 §Results].", [("1", "Results")])
    bad = Claim("TNF-alpha cut BMPR2 mRNA by 72% [PMID:1 §Results].", [("1", "Results")])
    assert not quantity_defects(ok, CHUNKS[:1])
    assert quantity_defects(bad, CHUNKS[:1])
    # a citation key's own digits and the article year are not claims about the data
    year = Claim("A 2019 report found the same [PMID:1 §Results].", [("1", "Results")])
    assert not quantity_defects(year, CHUNKS[:1])


def test_strength_defect_needs_human_outcome_evidence():
    rows = [{"pmid": "2", "section": "Body", "certainty": "single_preclinical", "finding": "BMP9 reversed PH"},
            {"pmid": "1", "section": "Results", "certainty": "controlled_trial", "finding": "trial"}]
    tiers = tier_index(rows)
    weak = Claim("BMP9 reverses pulmonary hypertension [PMID:2 §Body].", [("2", "Body")])
    strong = Claim("The drug prevents clinical worsening [PMID:1 §Results].", [("1", "Results")])
    hedged = Claim("BMP9 attenuated disease in this model [PMID:2 §Body].", [("2", "Body")])
    assert strength_defect(weak, tiers)
    assert not strength_defect(strong, tiers)
    assert not strength_defect(hedged, tiers)


def test_absence_claims_are_corpus_scoped():
    body = ("No trial of etanercept exists in PAH [PMID:1 §Results]. "
            "Not covered by the retrieved evidence: ion channels.")
    assert absence_defects(body) == ["No trial of etanercept exists in PAH [PMID:1 §Results]."]
    assert absence_defects("Ion channels are not covered by the retrieved evidence.") == []


def test_gap_contradicted_by_the_answers_own_evidence_is_dropped():
    rows = [{"pmid": "2", "section": "Body", "certainty": "single_preclinical",
             "finding": "Sotatercept traps activin ligands via the ActRIIA domain"}]
    kept, dropped = scope_gaps(["Sotatercept's molecular target and mechanism", "Potassium channel trial status"], rows)
    assert dropped == ["Sotatercept's molecular target and mechanism"]
    assert kept == ["Potassium channel trial status"]


def test_world_scoped_gap_is_rephrased_to_the_corpus():
    kept, dropped = scope_gaps(["There are no trials of this agent"], [])
    assert dropped == [] and kept == ["Not covered by the retrieved evidence: there are no trials of this agent"]


def test_scope_fields_default_to_unstated_and_are_never_guessed():
    rows = clean_evidence_table([{"finding": "BMP9 reversed PH", "citation": "[PMID:2 §Body]", "evidence": "direct",
                                 "study_type": "animal", "basis": "primary study", "system": "rat",
                                 "population": "monocrotaline", "n": "", "direction": "Decrease",
                                 "magnitude": "not reported", "certainty": "made up tier"}], {"2"})
    assert rows[0]["system"] == "rat" and rows[0]["population"] == "monocrotaline"
    assert rows[0]["n"] == "unstated" and rows[0]["magnitude"] == "unstated"
    assert rows[0]["direction"] == "decrease"
    assert rows[0]["certainty"] == "unstated"  # an unknown tier is never kept as a tier


def test_ungrounded_scope_values_are_blanked_not_kept(svc):
    """Requiring the scope fields invites filling them in from expectation. A value the passage cannot support is
    worse than no value, so it is reported and reset to 'unstated'."""
    from app.generation.verify import scope_field_defects
    ps = [{"pmid": "2", "section": "body", "section_title": "Body", "chunk_id": "2:body:0",
           "text": "Recombinant BMP9 reversed pulmonary hypertension in monocrotaline rats."}]
    invented = {"pmid": "2", "section": "Body", "finding": "BMP9 reversed PH", "population": "Sugen-hypoxia mice",
                "n": "12", "magnitude": "40% fall in RVSP", "system": "rat", "certainty": "single_preclinical"}
    assert sorted(scope_field_defects(invented, ps)) == ["magnitude", "n", "population"]
    # a different wording of the same group still passes: one shared word is enough
    ok = {**invented, "population": "MCT rats", "n": "unstated", "magnitude": "unstated"}
    assert scope_field_defects(ok, ps) == []
    # and with no passage to check against, nothing is asserted either way
    assert scope_field_defects(invented, []) == []

    rows = [dict(invented)]
    rep, _ = verify_answer(svc, "BMP9 reversed PH [PMID:2 §Body].", "", ps, rows, [], use_llm=False)
    assert rep.defects["scope_field"] == 3
    assert rows[0]["population"] == "unstated" and rows[0]["n"] == "unstated"
    assert rows[0]["system"] == "rat"  # a classification, not a quotation: left alone
    assert rep.ungrounded_scope[0]["fields"] == sorted(rep.ungrounded_scope[0]["fields"])


def test_verify_answer_reports_each_mode(svc):
    svc.llm.claim_verdict = "over_scoped"
    rows = [{"pmid": "1", "section": "Results", "certainty": "single_preclinical",
             "finding": "TNF-alpha reduced BMPR2 mRNA in PASMCs"}]
    answer = ("TNF-alpha cut BMPR2 mRNA by 72% in PASMCs and endothelial cells [PMID:1 §Results]. "
              "No trial of this exists [PMID:1 §Results].")
    rep, gaps = verify_answer(svc, answer, "", CHUNKS, rows, ["TNF-alpha effect on BMPR2 mRNA"])
    assert rep.defects["quantity"] == 1          # 72% is in no cited passage
    assert rep.defects["scope"] == 2             # both claims came back over_scoped
    assert rep.defects["absence"] == 1           # an absence asserted about the world
    assert rep.defects["selection"] == 1 and gaps == []  # the gap repeats the answer's own finding
    assert rep.claim_support_rate == 0.0 and rep.checked == 2
    assert rep.defects_per_100_claims == 250.0   # 5 defects over 2 claims
    assert svc.llm.calls.count("verify_scope_claims") == 1  # both claims cite the same passage: one call


def test_answer_carries_the_accuracy_checks(ingested):
    """End to end: an answer stores its claim verdicts and defect counts, and the checks never fail the answer."""
    from app.generation.answer import answer_question
    res = answer_question(ingested, "Does empagliflozin reduce cardiac fibrosis?", store=True)
    assert res.accuracy["claims_checked"] >= 1
    assert res.claim_support_rate == 1.0  # FakeLLM reports every claim supported
    from app.generation.verify import DEFECT_MODES
    assert set(res.accuracy["defects"]) == set(DEFECT_MODES)
    assert res.defects_per_100_claims is not None
    assert "verify" in res.retrieval_debug["timings"]
    assert ingested.llm.calls.count("verify_scope_claims") >= 1


def test_claim_verify_off_skips_the_model_call_but_keeps_the_free_checks(ingested):
    ingested.settings.claim_verify = False
    from app.generation.answer import answer_question
    calls = len(ingested.llm.calls)
    res = answer_question(ingested, "Does empagliflozin reduce cardiac fibrosis?", store=False)
    assert "verify_scope_claims" not in ingested.llm.calls[calls:]
    assert res.claim_support_rate is None  # nothing was checked for scope
    assert res.accuracy["defects"]["absence"] == 0  # the free checks still ran


def test_verification_failure_leaves_claims_unchecked_not_wrong(svc, monkeypatch):
    """A failed check must never fail the answer or silently pass a claim as supported."""
    def boom(*a, **kw):
        raise RuntimeError("api down")
    monkeypatch.setattr(svc.llm, "structured", boom)
    rep, _ = verify_answer(svc, "A claim [PMID:1 §Results].", "", CHUNKS, [], [])
    assert rep.checked == 0 and rep.claim_support_rate is None
    assert [c.verdict for c in rep.claims] == ["unchecked"]
