"""Knowledge-pack eval sets: loading into eval_questions, the 0-2 rubric judge, LangSmith wiring (no network)."""
from __future__ import annotations

import json

import pytest

from app.db import mongo
from app.eval import knowledge_pack as kp

PACK = {
    "dataset": {"name": "test-pack", "version": "1.0.0", "description": "synthetic"},
    "rubric": {"scale": {"0": "absent", "1": "partial", "2": "good"},
               "dimensions": {d: "" for d in kp.DEFAULT_DIMENSIONS},
               "hard_fail_rules": ["Any fabricated PMID"],
               "pass_threshold": {"per_dimension_min": 1, "mean_min": 1.5, "hard_fails_allowed": 0}},
    "examples": [{
        "id": "RQ-01", "inputs": {"question": "Does empagliflozin reduce cardiac fibrosis?"},
        "outputs": {"reference_answer": "Empagliflozin reduced fibrosis in animal models.",
                    "expected_pmids": ["900002"],
                    "key_points": [{"id": "RQ-01-K1", "point": "Reduced fibrosis", "match": "fibrosis", "required": True},
                                   {"id": "RQ-01-K2", "point": "Animal evidence", "match": "animal", "required": True},
                                   {"id": "RQ-01-K3", "point": "Limitations", "match": "limitations", "required": False}],
                    "expected_sources": [{"pmid": "900002", "evidence_type": "animal"}]},
        "metadata": {"category": "Fibrosis", "expected_study_types": ["animal"], "tags": ["limited_evidence"],
                     "evaluation_criteria": ["Explain fibrosis"]}}],
}


@pytest.fixture
def pack_file(tmp_path):
    p = tmp_path / "pack.json"
    p.write_text(json.dumps(PACK), encoding="utf-8")
    return p


def test_load_pack_into_eval_questions(svc, pack_file):
    out = kp.load_pack_into_db(svc, pack_file)
    assert out == {"pack": "test-pack", "questions": 1, "with_expected_pmids": 1, "key_points": 3,
                   "tags": ["limited_evidence"]}
    q = svc.db[mongo.EVAL_QUESTIONS].find_one({"_id": "RQ-01"})
    assert q["expected_pmids"] == ["900002"] and q["ground_truth"] == "knowledge_pack"
    assert q["golden_key_points"] == ["fibrosis", "animal", "limitations"]
    assert q["expected_study_types"] == ["animal"] and q["pack"] == "test-pack"
    kp.load_pack_into_db(svc, pack_file)  # idempotent
    assert svc.db[mongo.EVAL_QUESTIONS].count_documents({}) == 1


def test_read_pack_rejects_other_json(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"questions": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a knowledge pack"):
        kp.read_pack(p)


def _q():
    return kp.to_question(PACK, PACK["examples"][0], 1)


def test_score_rubric_pass_fail_and_required_coverage():
    good = {"scores": {d: 2 for d in kp.DEFAULT_DIMENSIONS}, "hard_fail": False,
            "key_points": {"RQ-01-K1": "yes", "RQ-01-K2": "partial"}}
    res = {r["key"]: r["score"] for r in kp.score_rubric(_q(), good)}
    assert res["rubric_mean"] == 2 and res["rubric_pass"] == 1.0 and res["rubric_required_key_points"] == 0.75
    one_zero = {**good, "scores": {**good["scores"], "citation_correctness": 0}}
    assert {r["key"]: r["score"] for r in kp.score_rubric(_q(), one_zero)}["rubric_pass"] == 0.0  # below per-dim min
    hard = {**good, "hard_fail": True, "hard_fail_reason": "PMID 123 does not exist"}
    res = {r["key"]: r["score"] for r in kp.score_rubric(_q(), hard)}
    assert res["rubric_pass"] == 0.0 and res["rubric_hard_fail"] == 1.0
    clamped = {r["key"]: r["score"] for r in kp.score_rubric(_q(), {"scores": {"coverage": 7}})}
    assert clamped["rubric_coverage"] == 2 and clamped["rubric_retrieval_relevance"] == 0


def test_rubric_judge_skips_empty_answers_and_survives_judge_errors():
    class Boom:
        def structured(self, *a, **k):
            raise RuntimeError("judge down")
    assert kp.rubric_judge(Boom(), None, _q(), "", [], "") == []
    assert kp.rubric_judge(Boom(), None, _q(), "An answer.", [], "") == []


def test_langsmith_experiment_adds_rubric_scores_for_pack_questions(monkeypatch, svc, pack_file):
    import langsmith
    from test_v2 import FakeLS, fake_evaluate

    from app.eval import langsmith_eval as le
    fake = FakeLS()
    monkeypatch.setattr(le, "client", lambda: fake)
    monkeypatch.setattr(langsmith, "evaluate", fake_evaluate)
    kp.load_pack_into_db(svc, pack_file)
    qs = list(svc.db[mongo.EVAL_QUESTIONS].find({"pack": "test-pack"}))

    def ask(question, use_graph=True, answer=True):
        dbg = {"pmids_pre_rerank": ["900002"], "pmids_post_rerank": ["900002"], "timings": {}}
        if not answer:
            return {"retrieval_debug": dbg}
        return {"answer": "Empagliflozin reduced fibrosis in mice [PMID:900002 §Results].",
                "citations": [{"pmid": "900002", "section": "results"}], "citation_validity": 1.0,
                "invalid_citations": [], "study_type_breakdown": {"animal": 1}, "abstract_only_pmids": [],
                "retrieval_debug": dbg, "latency_s": 1.0, "_evidence_text": "Empagliflozin reduced fibrosis in mice"}

    seen_prompts = []

    class Judge:
        def structured(self, system, user, *, tool_name, schema, max_tokens=800, model=None):
            if tool_name == "judge_rubric":
                seen_prompts.append(user)
                assert set(schema["properties"]["scores"]["required"]) == set(kp.DEFAULT_DIMENSIONS)
                return {"scores": {d: 2 for d in kp.DEFAULT_DIMENSIONS}, "hard_fail": False,
                        "key_points": {"RQ-01-K1": "yes", "RQ-01-K2": "yes", "RQ-01-K3": "no"},
                        "unsupported_claims": ["a", "b", "c"]}
            return {"score": 0.9}

    rows, _ = le.run_experiment(qs, ask, svc.settings, llm=Judge(), prefix="t", variants=False)
    assert rows[0]["rubric_pass"] == 1.0 and rows[0]["rubric_required_key_points"] == 1.0
    assert rows[0]["recall@5_post_rerank"] == 1.0
    assert rows[0]["rubric_unsupported_claims"] == 2 and rows[0]["rubric_unsupported_claim_count"] == 3.0
    assert "NOT a source" in seen_prompts[0] and "900002" in seen_prompts[0]
    ex = fake.examples[0]
    assert ex.outputs["reference_answer"].startswith("Empagliflozin") and len(ex.outputs["key_points"]) == 3
    assert ex.metadata["pack"] == "test-pack"


def test_report_keeps_columns_missing_from_the_first_row(tmp_path):
    from app.eval import run_eval as ev
    rows = [{"q_id": "RQ-01", "category": "", "question": "q", "answer": "a", "scientist_verdict": "",
             "scientist_comments": "", "latency_s": 1.0},
            {"q_id": "RQ-02", "category": "", "question": "q", "answer": "a", "scientist_verdict": "",
             "scientist_comments": "", "latency_s": 2.0, "groundedness": 0.5, "rubric_hard_fail_reason": "x"}]
    agg = ev.aggregate(rows)
    assert agg["groundedness"] == 0.5 and "rubric_hard_fail_reason" not in agg
    xlsx, _ = ev.write_report(rows, agg, tmp_path, False, {})
    import openpyxl
    header = [c.value for c in openpyxl.load_workbook(xlsx)["Review"][1]]
    assert "groundedness" in header and "rubric_hard_fail_reason" in header
