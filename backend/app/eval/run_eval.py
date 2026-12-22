"""Run the evaluation question set and write a scientist review workbook (Addendum A5, spec §13).

    python -m app.eval.run_eval                       # in-process, against MongoDB/Neo4j from .env
    python -m app.eval.run_eval --api https://<render-app>.onrender.com   # through the deployed POST /api/ask
    options: --questions Q2,Q6  --no-variants  --load (re)load questions from QUESTIONS_FILE first

Per question:
- recall@5/@10/@15 against expected_pmids, before and after rerank, with and without the graph
  (skipped, and noted, when no question->article mapping exists)
- study-type coverage, citation validity rate, answers relying on abstract-only articles
- latency, and cost per question (token usage x core/pricing.py; every call is also traced in LangSmith)
With LANGSMITH_API_KEY set, the run is a LangSmith experiment on the dataset `<LANGSMITH_PROJECT>-questions`
(see eval/langsmith_eval.py), with the metrics above plus LLM-judge groundedness and answer relevance.
    python -m app.eval.run_eval --compare CLAUDE_MODEL=claude-sonnet-5-5   # second experiment, same dataset
    python -m app.eval.run_eval --pack ../data/input/researchos_evals.json  # knowledge pack + 0-2 rubric judge
Outputs data/reports/eval_<date>.md and .xlsx (one row per question, with verdict and comment columns).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..db import mongo
from ..generation.conversation import corpus_fingerprint  # noqa: F401  (re-exported for older imports)

log = logging.getLogger(__name__)
KS = (5, 10, 15)


def recall_at(ranked: list[str], expected: list[str], k: int) -> float | None:
    if not expected:
        return None
    return len(set(ranked[:k]) & set(expected)) / len(set(expected))


def cache_key(question: str, use_graph: bool, svc) -> str:
    import hashlib

    from ..generation.prompts import PROMPT_VERSION
    s = svc.settings
    parts = [question, str(use_graph), svc.llm.answer_model, s.embed_model, s.rerank_backend, s.effective_rerank_model,
             str(s.rerank_top_k), str(s.retrieve_candidates), str(s.max_chunks_per_article),
             str(s.full_article_top_n), str(s.context_token_budget), PROMPT_VERSION,
             f"plan={s.answer_plan},aspects={s.aspect_search},check={s.citation_check}",
             corpus_fingerprint(svc.db)]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def evidence_text(r) -> str:
    """Text Claude saw: passages plus graph facts (for 'retrieved' golden coverage)."""
    facts = " ".join(f"{f.get('source')} {f.get('rel')} {f.get('target')} {f.get('evidence') or ''}"
                     for f in (r.graph.get("facts") or [])[:25])
    return " ".join(c.get("text", "") for c in r.chunks) + " " + facts


JUDGE_EVIDENCE_CHARS = 160_000  # ~40K tokens: the cited passages always fit; ~$0.004 per judge call with Haiku 5.5


def judge_evidence(r, citations: list[dict], limit: int = JUDGE_EVIDENCE_CHARS, db=None) -> str:
    """Evidence for the LLM judges, labelled exactly like the answer's citations ("[PMID:x §Section]"), with the
    passages the answer CITED first, then the rest of what it was given, until `limit`. Without labels a judge
    cannot check citation correctness, and a plain prefix of the evidence hides most of what the answer used."""
    by_id = {c["chunk_id"]: c for c in r.chunks}
    wanted = list(dict.fromkeys(cid for cit in citations or [] for cid in (cit.get("chunk_ids") or [])))
    missing = [cid for cid in wanted if cid not in by_id]
    if missing and db is not None:  # e.g. a cached answer whose retrieval today returns other passages
        from ..db import mongo
        for c in db[mongo.CHUNKS].find({"chunk_id": {"$in": missing}},
                                       {"chunk_id": 1, "pmid": 1, "section": 1, "section_title": 1, "text": 1}):
            by_id[c["chunk_id"]] = c
    cited = [cid for cid in wanted if cid in by_id]
    order = cited + [cid for cid in by_id if cid not in set(cited)]
    parts, used = [], 0
    for cid in order:
        c = by_id[cid]
        block = f"[PMID:{c['pmid']} §{c.get('section_title') or c.get('section') or ''}]" \
                f"{' (cited)' if cid in cited else ''}\n{c.get('text', '')}"
        if used + len(block) > limit:
            if cid in cited:  # never drop a cited passage silently: cut it instead
                parts.append(block[: max(0, limit - used)])
            break
        parts.append(block)
        used += len(block) + 2
    facts = [f"[graph fact PMID:{f.get('pmid')}] {f.get('source')} {f.get('rel')} {f.get('target')}: "
             f"{f.get('evidence') or ''}" for f in (r.graph.get("facts") or [])[:25]]
    return "\n\n".join(parts + facts)


def in_process_ask(use_cache: bool = True, svc=None) -> Callable[..., dict]:
    from dataclasses import asdict

    from ..generation.answer import answer_question
    from ..retrieval.pipeline import retrieve
    from ..services import get_services
    svc = svc or get_services()
    cache = svc.db["eval_cache"]

    def ask(question: str, use_graph: bool = True, answer: bool = True) -> dict:
        from ..core.pricing import track
        with track() as spend:
            out = _ask(question, use_graph, answer)
        if not out.get("_cached"):
            out["_cost_usd"] = round(spend.total, 6)
        return out

    def _ask(question: str, use_graph: bool = True, answer: bool = True) -> dict:
        if not answer:  # retrieval only: no Claude answer (only the small question-entity call when the graph is on)
            r = retrieve(svc, question, use_graph=use_graph)
            return {"retrieval_debug": {"pmids_pre_rerank": r.pmids_pre_rerank, "pmids_post_rerank": r.pmids_post_rerank,
                                        "timings": r.timings}, "_evidence_text": evidence_text(r)}
        key = cache_key(question, use_graph, svc) if use_cache else None
        if key:
            hit = cache.find_one({"_id": key})
            if hit:
                res = {**hit["result"], "_cached": True}
                if not res.get("_judge_evidence"):  # cached before labelled judge evidence existed: rebuild it
                    # (retrieval reuses the saved entity/rerank decisions, so this is nearly free)
                    res["_judge_evidence"] = judge_evidence(retrieve(svc, question, use_graph=use_graph),
                                                            res.get("citations") or [], db=svc.db)
                return res
        r = retrieve(svc, question, use_graph=use_graph)
        out = asdict(answer_question(svc, question, use_graph=use_graph, retrieval=r))
        out["_evidence_text"] = evidence_text(r)
        out["_judge_evidence"] = judge_evidence(r, out.get("citations") or [], db=svc.db)
        if key:
            from datetime import datetime
            cache.replace_one({"_id": key}, {"_id": key, "result": out, "created_at": datetime.now(UTC)}, upsert=True)
        return out
    return ask


def http_ask(base: str) -> Callable[..., dict]:
    import httpx
    pw = os.getenv("DASHBOARD_PASSWORD") or os.getenv("ROS_DASHBOARD_PASSWORD") or ""
    c = httpx.Client(base_url=base.rstrip("/"), timeout=300, auth=("ros", pw) if pw else None,
                     headers={"X-ROS-Request": "1"})

    def ask(question: str, use_graph: bool = True, answer: bool = True) -> dict:
        path = "/api/ask" if answer else "/api/search"
        r = c.post(path, json={"question": question, "query": question, "use_graph": use_graph, "debug": True})
        r.raise_for_status()
        out = r.json()
        if not answer:
            out["_evidence_text"] = " ".join(ch.get("text", "") for ch in out.get("chunks", []))
        return out
    return ask


def evaluate(questions: list[dict], ask: Callable[..., dict], variants: bool = True,
             retrieval_only: bool = False) -> list[dict]:
    from .golden import answer_body, coverage, declared_gaps
    rows = []
    for q in questions:
        exp = q.get("expected_pmids") or []
        points = q.get("golden_key_points") or []
        t0 = time.time()
        try:
            a = ask(q["question"], use_graph=True, answer=not retrieval_only)
            err = None
        except Exception as exc:
            a, err = {}, f"{type(exc).__name__}: {exc}"[:300]
        latency = a.get("latency_s") or round(time.time() - t0, 2)
        dbg = a.get("retrieval_debug") or {}
        row: dict[str, Any] = {"q_id": q["q_id"], "category": q.get("category"), "question": q["question"],
                               "mode": "retrieval_only" if retrieval_only else "answer", "error": err,
                               "cached": bool(a.get("_cached")), "expected_pmids": len(exp)}
        cov_r, miss_r = coverage(points, a.get("_evidence_text", "")) if points and a.get("_evidence_text") else (None, [])
        row["golden_coverage_retrieved"] = cov_r
        if not retrieval_only:
            cov_a, miss_a = coverage(points, answer_body(a.get("answer", ""))) if points else (None, [])
            row.update({
                "golden_coverage_answer": cov_a,
                "golden_missing_in_answer": "; ".join(miss_a),
                "golden_gaps_declared": "; ".join(declared_gaps(miss_a, a.get("answer", ""))),
                "golden_generation_gaps": "; ".join(p for p in miss_a if p not in miss_r) if cov_r is not None else "",
                "answer": a.get("answer", ""),
                "cited_pmids": ", ".join(sorted({c["pmid"] for c in a.get("citations", [])})),
                "citation_validity": a.get("citation_validity"),
                "invalid_citations": len(a.get("invalid_citations", [])),
                "study_types_cited": ", ".join(sorted(a.get("study_type_breakdown", {}))),
                "evidence_direct": (a.get("evidence_summary") or {}).get("direct", 0),
                "evidence_indirect": (a.get("evidence_summary") or {}).get("indirect", 0),
                "summary_coverage": a.get("summary_coverage"),
                "claim_support_rate": a.get("claim_support_rate"),
                "defects_per_100_claims": a.get("defects_per_100_claims"),
                "claims_checked": (a.get("accuracy") or {}).get("claims_checked", 0),
                "citation_claims_checked": (a.get("citation_check") or {}).get("checked"),
                "claims_removed": (a.get("citation_check") or {}).get("removed"),
                "claims_partial": (a.get("citation_check") or {}).get("partial"),
                "removed_claims": "; ".join(c["claim"] for c in (a.get("citation_check") or {}).get("removed_claims", [])),
                "aspects_covered": _aspects_covered(a.get("aspects") or []),
                "aspects_missing": "; ".join(x["aspect"] for x in a.get("aspects") or [] if x.get("covered") == "no"),
                "abstract_only_used": len(a.get("abstract_only_pmids", [])),
                "insufficient_evidence": a.get("insufficient_evidence"),
                "conflicts": len(a.get("conflicts", [])),
                "cost_usd": a.get("_cost_usd"),
                "trace_id": a.get("trace_id"),
            })
            # one column per accuracy defect mode, so a fix is measured across the whole question set rather
            # than on the question it was tuned against
            from ..generation.verify import DEFECT_MODES
            defects = (a.get("accuracy") or {}).get("defects") or {}
            for mode in DEFECT_MODES:
                row[f"defect_{mode}"] = defects.get(mode, 0)
            row["flagged_claims"] = len((a.get("accuracy") or {}).get("flagged_claims") or [])
            et = q.get("expected_study_types") or []
            got = set(a.get("study_type_breakdown", {}))
            row["study_type_coverage"] = (len(set(et) & got) / len(et)) if et else None
        row["golden_missing_in_retrieved"] = "; ".join(miss_r)
        if retrieval_only:
            row["cost_usd"] = a.get("_cost_usd")
        row["latency_s"] = latency
        for name, sec in (dbg.get("timings") or {}).items():
            row[f"t_{name}_s"] = sec
        for k in KS:
            row[f"recall@{k}_pre_rerank"] = recall_at(dbg.get("pmids_pre_rerank", []), exp, k)
            row[f"recall@{k}_post_rerank"] = recall_at(dbg.get("pmids_post_rerank", []), exp, k)
        if variants and exp and not err:
            try:
                ng = ask(q["question"], use_graph=False, answer=False).get("retrieval_debug", {})
                for k in KS:
                    row[f"recall@{k}_no_graph"] = recall_at(ng.get("pmids_post_rerank", []), exp, k)
            except Exception as exc:
                row["error"] = f"no-graph variant: {type(exc).__name__}"
        row.update({"scientist_verdict": "", "scientist_comments": ""})
        log.info("%s done in %ss%s", q["q_id"], latency, " (cached)" if row["cached"] else "")
        rows.append(row)
    return rows


def _aspects_covered(aspects: list[dict]) -> float | None:
    scored = [{"yes": 1.0, "partial": 0.5, "no": 0.0}.get(a.get("covered")) for a in aspects]
    scored = [x for x in scored if x is not None]
    return round(sum(scored) / len(scored), 3) if scored else None


def _all_keys(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(k for r in rows for k in r))


def _mean(vals) -> float | None:
    v = [x for x in vals if isinstance(x, (int, float))]
    return round(statistics.mean(v), 3) if v else None


def aggregate(rows: list[dict]) -> dict:
    keys = [k for k in _all_keys(rows) if (k.startswith(("recall@", "golden_coverage", "t_", "rubric_", "defect_"))
                                           and not k.endswith(("_reason", "_rationale"))) or k in
            ("citation_validity", "study_type_coverage", "latency_s", "cost_usd", "groundedness", "answer_relevance",
             "claims_checked", "citation_claims_checked", "claims_removed", "claims_partial", "aspects_covered",
             "claim_support_rate", "defects_per_100_claims", "summary_coverage")] if rows else []
    agg = {k: _mean(r.get(k) for r in rows) for k in keys}
    agg["questions"] = len(rows)
    # defect totals across the set: what a release is judged on, per mode
    for k in [k for k in (rows[0] if rows else {}) if k.startswith("defect_")]:
        agg[f"{k}_total"] = sum(r.get(k) or 0 for r in rows)
    agg["questions_with_defects"] = sum(
        1 for r in rows if any(r.get(k) for k in r if k.startswith("defect_")))
    agg["errors"] = sum(1 for r in rows if r.get("error"))
    agg["answers_using_abstract_only"] = sum(1 for r in rows if r.get("abstract_only_used"))
    lat = sorted(r["latency_s"] for r in rows if isinstance(r.get("latency_s"), (int, float)))
    agg["latency_p95_s"] = lat[int(0.95 * (len(lat) - 1))] if lat else None
    return agg


def write_report(rows: list[dict], agg: dict, out_dir: Path, has_ground_truth: bool, meta: dict) -> tuple[Path, Path]:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    out_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    xlsx, md = out_dir / f"eval_{date}.xlsx", out_dir / f"eval_{date}.md"
    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    cols = _all_keys(rows)  # every row's keys: a judge that failed on the first question must not hide the column
    front = ["q_id", "category", "question", "scientist_verdict", "scientist_comments", "answer"]
    cols = front + [c for c in cols if c not in front]
    ws.append(cols)
    for c in ws[1]:
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="DDE6F0")
    for c in ("scientist_verdict", "scientist_comments"):
        ws.cell(1, cols.index(c) + 1).fill = PatternFill("solid", fgColor="FFF2CC")
    for r in rows:
        ws.append([r.get(c) for c in cols])
    dv = DataValidation(type="list", formula1='"correct,partially,incorrect"', allow_blank=True)
    ws.add_data_validation(dv)
    vcol = get_column_letter(cols.index("scientist_verdict") + 1)
    dv.add(f"{vcol}2:{vcol}{len(rows) + 1}")
    widths = {"question": 50, "answer": 90, "scientist_comments": 40, "cited_pmids": 30}
    for i, c in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(c, 14)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"
    s = wb.create_sheet("Summary")
    for k, v in {**meta, **agg}.items():
        s.append([k, json.dumps(v) if isinstance(v, (list, dict)) else v])
    wb.save(xlsx)

    lines = [f"# ResearchOS evaluation {date}", ""]
    lines += [f"- {k}: {v}" for k, v in meta.items()]
    if not has_ground_truth:
        lines += ["", "> No question->article mapping was found, so recall metrics are skipped. All questions were still run "
                      "and the review sheet produced."]
    else:
        lines += ["", "> Recall is measured against the article workbook's question->article mapping. In the supplied catalogue "
                      "that mapping is a preliminary candidate list, not an expert-reviewed gold standard."]
    lines += ["", "## Aggregate", "", "| Metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in agg.items()]
    # Accuracy and coverage, side by side. Fewer defects bought by vaguer answers is not an improvement: a drop in
    # golden coverage or in findings reported alongside a drop in defects is the trade-off to catch, so the two are
    # read together rather than from separate tables.
    acc = {k: agg.get(k) for k in ("claim_support_rate", "defects_per_100_claims", "golden_coverage_answer",
                                   "golden_coverage_retrieved", "citation_validity", "summary_coverage")}
    if any(v is not None for v in acc.values()):
        lines += ["", "## Accuracy vs coverage", "",
                  "> Read these together. Fewer defects alongside lower golden coverage means the answers got "
                  "vaguer, not better.", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in acc.items()]
        totals = {k: v for k, v in agg.items() if k.startswith("defect_") and k.endswith("_total")}
        if totals:
            lines += ["", "| Defect mode | Total |", "|---|---|"] + [
                f"| {k[len('defect_'):-len('_total')]} | {v} |" for k, v in sorted(totals.items())]
    rk = [k for k in (rows[0] if rows else {}) if k.startswith("recall@")]
    lines += ["", "## Per question", "",
              "| Q | " + " | ".join(["citation validity", "study types", "abstract-only", "latency s", *rk]) + " |",
              "|---" * (5 + len(rk)) + "|"]
    for r in rows:
        vals = [r.get("citation_validity"), r.get("study_types_cited"), r.get("abstract_only_used"), r.get("latency_s"),
                *[r.get(k) for k in rk]]
        lines.append(f"| {r['q_id']} | " + " | ".join("" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
                                                    for v in vals) + " |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return xlsx, md


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the ResearchOS evaluation question set")
    p.add_argument("--api", help="base URL of a deployed API (uses POST /api/ask); default: in-process")
    p.add_argument("--questions", default="", help="comma-separated q_ids (default: all)")
    p.add_argument("--no-variants", action="store_true", help="skip the without-graph retrieval run")
    p.add_argument("--load", action="store_true", help="load questions from QUESTIONS_FILE (+ GOLDEN_FILE) first")
    p.add_argument("--golden", default=None, help="expected-answers PDF or text (default GOLDEN_FILE)")
    p.add_argument("--pack", default=None, metavar="JSON",
                   help="load a knowledge-pack eval set (e.g. data/input/researchos_evals.json) and run only its "
                        "questions; adds the pack's 0-2 rubric judge in LangSmith experiments")
    p.add_argument("--retrieval-only", action="store_true",
                   help="no Claude answers: recall + golden coverage of the retrieved evidence (cheap tuning runs)")
    p.add_argument("--answer-model", default=None, help="override the answer model for this run")
    p.add_argument("--compare", action="append", default=[], metavar="KEY=VALUE",
                   help="also run a second experiment with these settings, e.g. CLAUDE_MODEL=claude-sonnet-5-5 "
                        "(repeatable; LLM/rerank/retrieval settings only, not EMBED_*)")
    p.add_argument("--no-judge", action="store_true", help="skip the LLM-judge groundedness/relevance scores")
    p.add_argument("--no-langsmith", action="store_true", help="local run only, even when LANGSMITH_API_KEY is set")
    p.add_argument("--no-cache", action="store_true", help="always re-ask (default reuses answers when nothing changed)")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from ..services import get_services
    svc = get_services()
    s = svc.settings
    if a.load:
        from .questions import load_questions_into_db
        print(load_questions_into_db(svc, s.questions_file, s.questions_sheet, s.articles_excel,
                                     golden_file=a.golden or s.golden_file))
    pack = None
    if a.pack:
        from .knowledge_pack import load_pack_into_db
        loaded = load_pack_into_db(svc, a.pack)
        pack = loaded["pack"]
        print(loaded)
    qs = list(svc.db[mongo.EVAL_QUESTIONS].find({"pack": pack} if pack else {}).sort("source_row", 1))
    if a.questions:
        want = {x.strip() for x in a.questions.split(",")}
        qs = [q for q in qs if q["q_id"] in want]
    if not qs:
        raise SystemExit("no eval questions in MongoDB; run with --load")
    if a.answer_model:
        svc.llm.answer_model = a.answer_model
    has_gt = any(q.get("expected_pmids") for q in qs)
    use_ls = not a.api and not a.no_langsmith and svc.settings.langsmith_api_key.get_secret_value() != ""

    def run_once(run_svc, label: str) -> tuple[Path, dict]:
        rs = run_svc.settings
        meta = {"mode": ("api" if a.api else "in_process") + (" retrieval_only" if a.retrieval_only else ""),
                "label": label, "llm_provider": rs.llm_provider,
                "answer_model": run_svc.llm.answer_model if not a.api else rs.answer_model,
                "extraction_model": rs.extraction_model, "embed_model": rs.embed_model,
                "rerank_model": rs.effective_rerank_model if rs.rerank_backend == "llm" else "none",
                "rerank_top_k": rs.rerank_top_k, "retrieve_candidates": rs.retrieve_candidates,
                "max_chunks_per_article": rs.max_chunks_per_article,
                "golden_key_points": any(q.get("golden_key_points") for q in qs), "pack": pack,
                "ground_truth": qs[0].get("ground_truth", "none") if has_gt else "none"}
        ask = http_ask(a.api) if a.api else in_process_ask(use_cache=not a.no_cache, svc=run_svc)
        if use_ls:
            from .langsmith_eval import run_experiment
            rows, url = run_experiment(qs, ask, rs, llm=run_svc.llm, variants=not a.no_variants,
                                       retrieval_only=a.retrieval_only, prefix=f"researchos-v2-{label}",
                                       metadata=meta, judge=not a.no_judge)
            meta["langsmith_experiment"] = url
        else:
            rows = evaluate(qs, ask, variants=not a.no_variants, retrieval_only=a.retrieval_only)
        agg = aggregate(rows)
        out_dir = Path(a.out or rs.reports_dir) / (label if label != "main" else "")
        xlsx, md = write_report(rows, agg, out_dir, has_gt, meta)
        svc.db[mongo.EVAL_RUNS].insert_one({"created_at": datetime.now(UTC), "meta": meta, "aggregate": agg,
                                            "rows": rows, "report": str(md)})
        print(json.dumps({"label": label, **agg, "langsmith_experiment": meta.get("langsmith_experiment")},
                         indent=2, default=str))
        print(f"wrote {xlsx} and {md}")
        return md, agg

    run_once(svc, "main")
    if a.compare:
        run_once(compare_services(svc, a.compare), "compare")
    return 0


COMPARE_ALLOWED = ("llm_provider", "claude_model", "claude_extraction_model", "gemini_model", "gemini_extraction_model",
                   "rerank_model", "rerank_backend", "rerank_top_k", "retrieve_candidates", "max_chunks_per_article",
                   "candidate_chunks_per_article", "full_article_top_n", "context_token_budget", "answer_max_tokens",
                   # --compare CLAIM_VERIFY=0 runs the same questions without the scope check, so its effect on
                   # defects AND on coverage can be read off one run instead of two
                   "claim_verify", "claim_verify_max_calls", "answer_plan", "aspect_search", "citation_check",
                   "graph_fact_passages")


def compare_services(svc, pairs: list[str]):
    """A second Services with some settings changed; shares the database, graph and embedder (the embedding
    model cannot change without re-ingesting)."""
    from ..core.config import Settings
    from ..core.llm import build_llm
    from ..services import Services
    upd: dict[str, Any] = {}
    for pair in pairs:
        k, _, v = pair.partition("=")
        key = k.strip().lower()
        if key not in COMPARE_ALLOWED:
            raise SystemExit(f"--compare {k}: only {', '.join(x.upper() for x in COMPARE_ALLOWED)}")
        upd[key] = v.strip()
    s2 = Settings(**{**svc.settings.model_dump(), **upd})
    return Services(settings=s2, db=svc.db, llm=build_llm(s2), embedder=svc.embedder,
                    graph_write=svc.graph_write, graph_read=svc.graph_read)




if __name__ == "__main__":
    raise SystemExit(main())
