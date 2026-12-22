"""Knowledge-pack eval sets: expert-curated questions with expected PMIDs, key points and a 0-2 rubric.

A knowledge pack (e.g. "ResearchOS MVP Knowledge Pack - 10 Questions") is a JSON file, kept git-ignored under
data/input/ like the other question files:

    {"dataset": {"name", "version", "description"},
     "rubric": {"scale", "dimensions": {name: description}, "hard_fail_rules": [...], "pass_threshold": {...}},
     "examples": [{"id": "RQ-01", "inputs": {"question"},
                   "outputs": {"reference_answer", "expected_pmids",
                               "key_points": [{"id", "point", "match", "required"}], "expected_sources": [...]},
                   "metadata": {"category", "expected_study_types", "evaluation_criteria", "tags", ...}}]}

`load_pack_into_db` upserts each example into MongoDB `eval_questions` so run_eval, the /eval dashboard and
LangSmith experiments use it like any other question. Unlike the article workbook's preliminary candidate list,
the pack's expected PMIDs are expert-chosen (`ground_truth: "knowledge_pack"`).

Key points are scored two ways:
- `golden_key_points` = each key point's short `match` phrase, scored by the free keyword coverage in golden.py;
- the rubric judge (`rubric_judge`), run in LangSmith experiments: the six pack dimensions scored 0-2, the
  hard-fail rules, required key-point coverage and a pass/fail against the pack's threshold.
Reference answers are grading frameworks, not sources: the judge is told so, and copying one is a hard fail.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..db import mongo
from .run_eval import JUDGE_EVIDENCE_CHARS

log = logging.getLogger(__name__)

DEFAULT_DIMENSIONS = ("retrieval_relevance", "coverage", "citation_correctness", "evidence_type_classification",
                      "contradiction_handling", "unsupported_claims")
DEFAULT_THRESHOLD = {"per_dimension_min": 1, "mean_min": 1.5, "hard_fails_allowed": 0}


def read_pack(path: str | Path) -> dict:
    pack = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(pack, dict) or not pack.get("examples"):
        raise ValueError(f"{path}: not a knowledge pack (no 'examples')")
    for i, ex in enumerate(pack["examples"], 1):
        if not ex.get("id") or not (ex.get("inputs") or {}).get("question"):
            raise ValueError(f"{path}: example {i} needs an 'id' and inputs.question")
    return pack


def pack_name(pack: dict) -> str:
    return (pack.get("dataset") or {}).get("name") or "knowledge-pack"


def to_question(pack: dict, ex: dict, row: int) -> dict:
    out, meta = ex.get("outputs") or {}, ex.get("metadata") or {}
    kps = out.get("key_points") or []
    return {
        "_id": ex["id"], "q_id": ex["id"], "question": ex["inputs"]["question"], "category": meta.get("category"),
        "expected_pmids": [str(p) for p in out.get("expected_pmids") or []],
        "expected_study_types": meta.get("expected_study_types") or [],
        "golden_key_points": [k.get("match") or k["point"] for k in kps],
        "golden_expected": out.get("reference_answer"),
        "reference_answer": out.get("reference_answer"),
        "pack_key_points": kps,
        "expected_sources": out.get("expected_sources") or [],
        "evaluation_criteria": meta.get("evaluation_criteria") or [],
        "tags": meta.get("tags") or [],
        "pack": pack_name(pack), "pack_version": (pack.get("dataset") or {}).get("version"),
        "rubric": pack.get("rubric") or {},
        "ground_truth": "knowledge_pack" if out.get("expected_pmids") else "none",
        "source_row": 10000 + row,  # after workbook questions in run order
    }


def load_pack_into_db(svc, path: str | Path) -> dict:
    pack = read_pack(path)
    now = datetime.now(UTC)
    docs = [{**to_question(pack, ex, i), "updated_at": now} for i, ex in enumerate(pack["examples"], 1)]
    mongo.bulk_upsert(svc.db[mongo.EVAL_QUESTIONS], docs)
    return {"pack": pack_name(pack), "questions": len(docs),
            "with_expected_pmids": sum(1 for d in docs if d["expected_pmids"]),
            "key_points": sum(len(d["pack_key_points"]) for d in docs),
            "tags": sorted({t for d in docs for t in d["tags"]})}


# ---------------------------------------------------------------- rubric judge

def rubric_schema(dimensions: list[str]) -> dict:
    return {"type": "object", "properties": {
        "scores": {"type": "object", "properties": {d: {"type": "integer", "enum": [0, 1, 2]} for d in dimensions},
                   "required": list(dimensions)},
        "key_points": {"type": "object", "description": "key point id -> yes | partial | no",
                       "additionalProperties": {"type": "string", "enum": ["yes", "partial", "no"]}},
        "hard_fail": {"type": "boolean"},
        "hard_fail_reason": {"type": "string"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string", "description": "at most 120 words"}},
        "required": ["scores", "key_points", "hard_fail"]}


def rubric_prompt(q: dict, answer: str, citations: list[dict], evidence: str) -> str:
    rub = q.get("rubric") or {}
    cites = json.dumps([{k: c.get(k) for k in ("pmid", "section", "study_type") if c.get(k)} for c in citations][:80])
    return (
        "Grade this answer from ResearchOS against an expert reference framework. The framework is a grading guide, "
        "NOT a source: the answer must be grounded in the evidence it retrieved, not in the framework.\n\n"
        f"QUESTION:\n{q['question']}\n\nREFERENCE FRAMEWORK:\n{q.get('reference_answer') or ''}\n\n"
        f"KEY POINTS (required ones weigh most):\n{json.dumps(q.get('pack_key_points') or [], indent=1)}\n\n"
        f"EXPECTED SOURCES:\n{json.dumps(q.get('expected_sources') or [], indent=1)}\n\n"
        f"EVALUATION CRITERIA: {q.get('evaluation_criteria')}\nTAGS: {q.get('tags')}\n\n"
        "EVIDENCE THE ASSISTANT WAS GIVEN (labelled like its citations; cited passages first):\n"
        f"{evidence[:JUDGE_EVIDENCE_CHARS]}\n\nANSWER:\n{answer[:20000]}\n\nCITATIONS:\n{cites}\n\n"
        f"Score each dimension 0, 1 or 2 ({json.dumps(rub.get('scale') or {})}):\n"
        f"{json.dumps(rub.get('dimensions') or {d: '' for d in DEFAULT_DIMENSIONS}, indent=1)}\n\n"
        f"Hard-fail rules (hard_fail=true if any is broken): {json.dumps(rub.get('hard_fail_rules') or [])}\n"
        "Mark every key point id yes, partial or no.")


def score_rubric(q: dict, judged: dict) -> list[dict[str, Any]]:
    """Turn the judge's output into LangSmith feedback: rubric_<dim> (0-2), rubric_mean, required key-point
    coverage, hard fail and pass."""
    rub = q.get("rubric") or {}
    dims = list((rub.get("dimensions") or {}) or DEFAULT_DIMENSIONS)
    th = {**DEFAULT_THRESHOLD, **(rub.get("pass_threshold") or {})}
    scores = {d: max(0, min(2, int((judged.get("scores") or {}).get(d, 0)))) for d in dims}
    mean = sum(scores.values()) / len(scores)
    kp = judged.get("key_points") or {}
    req = [k["id"] for k in q.get("pack_key_points") or [] if k.get("required")]
    req_cov = (sum({"yes": 1.0, "partial": 0.5}.get(kp.get(i, "no"), 0.0) for i in req) / len(req)) if req else None
    hard = bool(judged.get("hard_fail"))
    passed = (not hard or th["hard_fails_allowed"] > 0) and mean >= th["mean_min"] \
        and min(scores.values()) >= th["per_dimension_min"]
    res: list[dict[str, Any]] = [{"key": f"rubric_{d}", "score": s} for d, s in scores.items()]
    res += [{"key": "rubric_mean", "score": round(mean, 3)},
            {"key": "rubric_hard_fail", "score": 1.0 if hard else 0.0, "comment": judged.get("hard_fail_reason", "")},
            {"key": "rubric_pass", "score": 1.0 if passed else 0.0,
             "comment": (judged.get("rationale") or "")[:1000]}]
    if req_cov is not None:
        res.append({"key": "rubric_required_key_points", "score": round(req_cov, 3),
                    "comment": ", ".join(f"{i}:{kp.get(i, 'no')}" for i in req)})
    if judged.get("unsupported_claims"):
        res.append({"key": "rubric_unsupported_claim_count", "score": float(len(judged["unsupported_claims"])),
                    "comment": "; ".join(judged["unsupported_claims"])[:1000]})
    return res


def rubric_judge(llm, model: str | None, q: dict, answer: str, citations: list[dict], evidence: str) -> list[dict]:
    if not (q.get("pack_key_points") or q.get("reference_answer")) or not (answer or "").strip():
        return []
    dims = list(((q.get("rubric") or {}).get("dimensions") or {}) or DEFAULT_DIMENSIONS)
    try:
        out = llm.structured("You grade answers from a biomedical research assistant. Be strict and literal; "
                             "use only the material given.", rubric_prompt(q, answer, citations, evidence),
                             tool_name="judge_rubric", schema=rubric_schema(dims), max_tokens=2000, model=model)
    except Exception as exc:
        log.warning("rubric judge failed for %s: %s", q.get("q_id"), exc)
        return []
    return score_rubric(q, out)
