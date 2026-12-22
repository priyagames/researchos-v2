"""LangSmith datasets and experiments for the evaluation question set.

- `push_dataset` mirrors the loaded questions (MongoDB `eval_questions`) into the LangSmith dataset
  `<LANGSMITH_PROJECT>-questions`: inputs {q_id, question}, reference outputs {expected_pmids,
  golden_key_points, expected_study_types}. Examples are matched by q_id, so re-pushing updates them.
- `run_experiment` runs the same per-question logic as run_eval.evaluate() as a LangSmith experiment and
  scores every run with:
    recall@5/10/15 (after rerank) against expected PMIDs / doc ids, citation validity, study-type coverage,
    golden key-point coverage, abstract-only reliance, cost and latency (from the row), and two LLM-judge
    scores: groundedness (is every claim supported by the retrieved evidence) and answer relevance.
    Knowledge-pack questions (eval/knowledge_pack.py) are also scored on the pack's 0-2 rubric (rubric_*).
  It returns the rows (same shape as evaluate(), for the review workbook) and the experiment URL.
The judge uses the cheap extraction model of the active provider unless EVAL_JUDGE_MODEL is set.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from .run_eval import JUDGE_EVIDENCE_CHARS

log = logging.getLogger(__name__)

JUDGE_SYSTEM = (
    "You grade answers from a biomedical research assistant. Be strict and literal; use only the material given.")
GROUNDED_SCHEMA = {"type": "object", "properties": {
    "score": {"type": "number", "description": "0-1: share of the answer's factual claims supported by the evidence"},
    "unsupported": {"type": "array", "items": {"type": "string"}, "description": "claims not supported (short)"}},
    "required": ["score"]}
RELEVANCE_SCHEMA = {"type": "object", "properties": {
    "score": {"type": "number", "description": "0-1: how directly and completely the answer addresses the question"},
    "reason": {"type": "string"}}, "required": ["score"]}

METRICS = ("recall@5_post_rerank", "recall@10_post_rerank", "recall@15_post_rerank", "recall@15_pre_rerank",
           "recall@15_no_graph", "citation_validity", "study_type_coverage", "golden_coverage_answer",
           "golden_coverage_retrieved", "summary_coverage", "evidence_direct", "evidence_indirect", "cost_usd", "latency_s")


def client():
    from ..core.tracing import client as c
    return c()


def dataset_name(settings) -> str:
    return f"{settings.langsmith_project}-questions"


def push_dataset(questions: list[dict], settings, ls=None) -> str:
    ls = ls or client()
    if ls is None:
        raise RuntimeError("LANGSMITH_API_KEY is not set")
    name = dataset_name(settings)
    ds = ls.read_dataset(dataset_name=name) if ls.has_dataset(dataset_name=name) else ls.create_dataset(
        name, description="ResearchOS researchos-v2 evaluation questions (synced from MongoDB eval_questions)")
    existing = {(e.metadata or {}).get("q_id"): e for e in ls.list_examples(dataset_id=ds.id)}
    new = []
    for q in questions:
        inputs = {"q_id": q["q_id"], "question": q["question"]}
        outputs = {"expected_pmids": q.get("expected_pmids") or [], "golden_key_points": q.get("golden_key_points") or [],
                   "expected_study_types": q.get("expected_study_types") or []}
        if q.get("pack"):  # knowledge-pack questions also carry the reference framework and key points
            outputs |= {"reference_answer": q.get("reference_answer") or "", "key_points": q.get("pack_key_points") or []}
        meta = {"q_id": q["q_id"], "category": q.get("category")}
        if q.get("pack"):
            meta |= {"pack": q["pack"], "tags": q.get("tags") or []}
        ex = existing.get(q["q_id"])
        if ex is None:
            new.append({"inputs": inputs, "outputs": outputs, "metadata": meta})
        elif ex.inputs != inputs or (ex.outputs or {}) != outputs:
            ls.update_example(ex.id, inputs=inputs, outputs=outputs, metadata=meta)
    if new:
        ls.create_examples(dataset_id=ds.id, examples=new)
    log.info("LangSmith dataset %s: %d questions (%d new)", name, len(questions), len(new))
    return name


def _judge(llm, model: str | None, kind: str, question: str, answer: str, evidence: str) -> dict | None:
    if not answer.strip():
        return None
    if kind == "groundedness":
        user = (f"Evidence the assistant was given (labelled like its citations; cited passages first):\n"
                f"{evidence[:JUDGE_EVIDENCE_CHARS]}\n\nAnswer:\n{answer[:20000]}\n\n"
                "Score the share of factual claims in the answer that the evidence supports.")
        schema = GROUNDED_SCHEMA
    else:
        user = f"Question:\n{question}\n\nAnswer:\n{answer[:20000]}\n\nScore how directly and completely it answers."
        schema = RELEVANCE_SCHEMA
    try:
        out = llm.structured(JUDGE_SYSTEM, user, tool_name=f"judge_{kind}", schema=schema, max_tokens=2000, model=model)
        score = max(0.0, min(1.0, float(out.get("score", 0))))
        comment = "; ".join(out.get("unsupported") or []) or out.get("reason") or ""
        return {"key": kind, "score": score, "comment": comment[:1000]}
    except Exception as exc:
        log.warning("judge %s failed: %s", kind, exc)
        return None


def run_experiment(questions: list[dict], ask: Callable[..., dict], settings, *, llm, variants: bool = True,
                   retrieval_only: bool = False, prefix: str = "researchos-v2", metadata: dict | None = None,
                   judge: bool = True) -> tuple[list[dict], str | None]:
    from langsmith import evaluate as ls_evaluate

    from .run_eval import evaluate as run_one

    ls = client()
    name = push_dataset(questions, settings, ls)
    by_id = {q["q_id"]: q for q in questions}
    seen: dict[str, dict] = {}  # q_id -> raw ask output, for the judge (evidence text is not part of the row)

    def capturing_ask(question: str, use_graph: bool = True, answer: bool = True) -> dict:
        out = ask(question, use_graph=use_graph, answer=answer)
        if use_graph:
            seen[question] = out
        return out

    def target(inputs: dict) -> dict:
        q = by_id[inputs["q_id"]]
        return run_one([q], capturing_ask, variants=variants, retrieval_only=retrieval_only)[0]

    def metrics(run, example) -> dict:
        out = run.outputs or {}
        res = [{"key": k, "score": float(out[k])} for k in METRICS if isinstance(out.get(k), (int, float))]
        if not retrieval_only and "abstract_only_used" in out:
            res.append({"key": "uses_abstract_only", "score": 1.0 if out.get("abstract_only_used") else 0.0})
        res.append({"key": "error", "score": 1.0 if out.get("error") else 0.0, "comment": out.get("error") or ""})
        return {"results": res}

    judge_model = os.getenv("EVAL_JUDGE_MODEL") or settings.extraction_model

    def judged(run, example) -> dict:
        out = run.outputs or {}
        raw = seen.get(out.get("question", ""), {})
        res = [r for r in (
            _judge(llm, judge_model, "groundedness", out.get("question", ""), out.get("answer", ""),
                   raw.get("_judge_evidence") or raw.get("_evidence_text", "")),
            _judge(llm, judge_model, "answer_relevance", out.get("question", ""), out.get("answer", ""), ""),
        ) if r]
        q = by_id.get(out.get("q_id"), {})
        if q.get("pack"):  # knowledge-pack rubric: six dimensions 0-2, hard fails, required key points, pass
            from .knowledge_pack import rubric_judge
            res += rubric_judge(llm, judge_model, q, out.get("answer", ""), raw.get("citations") or [],
                                raw.get("_judge_evidence") or raw.get("_evidence_text", ""))
        return {"results": res}

    evaluators: list[Any] = [metrics]
    if judge and not retrieval_only:
        evaluators.append(judged)
    wanted = set(by_id)
    data = [e for e in ls.list_examples(dataset_name=name) if (e.metadata or {}).get("q_id") in wanted]
    results = ls_evaluate(target, data=data, evaluators=evaluators, experiment_prefix=prefix,
                          metadata=metadata or {}, client=ls, max_concurrency=1)
    rows, order = [], {q["q_id"]: i for i, q in enumerate(questions)}
    for r in results:
        row = dict(r["run"].outputs or {})
        for er in (r.get("evaluation_results") or {}).get("results", []):
            if (er.key in ("groundedness", "answer_relevance") or er.key.startswith("rubric_")) and er.score is not None:
                row[er.key] = er.score
            if er.key == "rubric_hard_fail" and er.score:  # why it failed, for the review workbook
                row["rubric_hard_fail_reason"] = getattr(er, "comment", "") or ""
            elif er.key == "rubric_pass":
                row["rubric_rationale"] = getattr(er, "comment", "") or ""
        rows.append(row)
    rows.sort(key=lambda x: order.get(x.get("q_id"), 1e9))
    url = None
    try:
        url = ls.read_project(project_name=results.experiment_name).url
    except Exception:
        log.info("experiment %s (URL not available)", getattr(results, "experiment_name", "?"))
    return rows, url
