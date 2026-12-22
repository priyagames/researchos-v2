"""question -> entities -> graph -> hybrid -> rerank -> context (spec §9 steps 1-5).

Hybrid search runs twice, WITH the graph's PMID filter and WITHOUT it, and the two lists plus the
graph's own chunk hits are fused with RRF, so the graph can promote papers but never hide relevant
ones it missed. The top RETRIEVE_CANDIDATES are reranked by the cross-encoder; RERANK_TOP_K go to Claude. No article may take
more than CANDIDATE_CHUNKS_PER_ARTICLE of the candidate slots, so article length cannot buy a place.
The pre- and post-rerank PMID orders are returned for evaluation (recall@k before vs after rerank).

Ranking selects the ARTICLES; Claude then reads them WHOLE. The best-ranked FULL_ARTICLE_TOP_N articles are
expanded to all of their chunks in document order (within CONTEXT_TOKEN_BUDGET), so no study in a selected
article is missed because its passage ranked low, and no finding is cut off mid-sentence. Passages from
further articles are kept after them.
"""
from __future__ import annotations

import contextvars
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..core import decisions
from ..core.tracing import span
from ..db import mongo
from ..models_ml.reranker import rerank_status_now
from ..services import Services
from . import scope
from .fusion import rrf
from .graph_retriever import graph_retrieve
from .hybrid_retriever import hybrid_search

log = logging.getLogger(__name__)


@dataclass
class Retrieval:
    question: str
    chunks: list[dict]  # reranked context, top-k
    candidates: list[dict]  # fused, pre-rerank
    graph: dict[str, Any]
    mode: str
    pmids_pre_rerank: list[str] = field(default_factory=list)
    pmids_post_rerank: list[str] = field(default_factory=list)
    pmids_without_graph: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    full_article_pmids: list[str] = field(default_factory=list)  # articles sent to Claude in full
    context_tokens: int = 0
    off_topic: bool = False  # not a biomedical question: no evidence is gathered and no answer is generated
    off_topic_subject: str = ""
    rerank_status: dict[str, Any] = field(default_factory=dict)


def _unique_pmids(chunks: list[dict]) -> list[str]:
    return list(dict.fromkeys(c["pmid"] for c in chunks))


def enrich_graph_facts(svc: Services, facts: list[dict]) -> list[dict]:
    """Attach the full source chunk text to each graph fact for traceable UI display."""
    chunk_ids = list(dict.fromkeys(f.get("chunk_id") for f in facts if f.get("chunk_id")))
    passages = {
        c["chunk_id"]: c.get("text", "")
        for c in svc.db[mongo.CHUNKS].find(
            {"chunk_id": {"$in": chunk_ids}},
            {"chunk_id": 1, "text": 1},
        )
    }
    return [{**f, "passage_text": passages.get(f.get("chunk_id", ""), "")} for f in facts]


def dedupe_chunks(chunks: list[dict]) -> list[dict]:
    """Keep each passage once. Chunk ID is authoritative; text is a fallback for legacy records."""
    out: list[dict] = []
    seen: set[str] = set()
    for c in chunks:
        passage_id = c.get("chunk_id") or c.get("_id")
        if passage_id:
            key = f"id:{passage_id}"
        else:
            key = "text:" + "\n".join((
                str(c.get("pmid") or ""),
                str(c.get("section") or ""),
                str(c.get("section_title") or ""),
                str(c.get("text") or ""),
            ))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def diversify(ranked: list[dict], top_k: int, per_article: int) -> list[dict]:
    """Take the best `top_k` passages with at most `per_article` from any one article, keeping rank order.
    If the cap leaves slots empty (few articles match), fill them with the next best passages."""
    if per_article <= 0:
        return ranked[:top_k]
    picked, counts, overflow = [], {}, []
    for c in ranked:
        if len(picked) >= top_k:
            break
        if counts.get(c["pmid"], 0) < per_article:
            picked.append(c)
            counts[c["pmid"]] = counts.get(c["pmid"], 0) + 1
        else:
            overflow.append(c)
    for c in overflow:
        if len(picked) >= top_k:
            break
        picked.append(c)
    order = {id(c): i for i, c in enumerate(ranked)}
    return sorted(picked, key=lambda c: order[id(c)])


MAX_FACTS_IN_CONTEXT = 25  # matches the number of facts the answer prompt is given


def expand_to_full_articles(svc: Services, top: list[dict], n_articles: int, budget: int) -> tuple[list[dict], list[str], int]:
    """Replace the selected passages of the best-ranked articles with those articles' COMPLETE text.

    Article order follows the ranking; chunks inside an article follow document order, so Claude reads each
    paper the way it was written. Passages from articles beyond the first `n_articles` are appended unchanged.
    The budget gates expansion only: an article that does not fit whole keeps its ranked passages rather than
    being cut off mid-way, so the context is never smaller than it would have been without expansion.
    """
    def toks(c: dict) -> int:
        return c.get("token_count") or max(1, len(c.get("text", "").split()))

    ranked_pmids: list[str] = []
    for c in top:
        if c["pmid"] not in ranked_pmids:
            ranked_pmids.append(c["pmid"])
    lead = ranked_pmids[:n_articles]
    if not lead:
        return top, [], sum(toks(c) for c in top)

    whole: dict[str, list[dict]] = {}
    for c in svc.db[mongo.CHUNKS].find({"pmid": {"$in": lead}}, {"embedding": 0}):
        whole.setdefault(c["pmid"], []).append(c)
    for v in whole.values():
        v.sort(key=lambda c: (c.get("order", 0), c.get("chunk_id", "")))

    scores = {c["chunk_id"]: c.get("rerank_score") for c in top}
    article_scores: dict[str, float] = {}
    for pmid in lead:
        article_scores[pmid] = max(
            (float(c["rerank_score"]) for c in top
             if c["pmid"] == pmid and c.get("rerank_score") is not None),
            default=None,
        )
    out: list[dict] = []
    used = 0
    full: list[str] = []
    for pmid in lead:
        article = whole.get(pmid) or []
        cost = sum(toks(c) for c in article)
        if article and used + cost <= budget:
            for c in article:
                score = scores.get(c["chunk_id"])
                if score is not None:
                    c["rerank_score"] = float(score)
                    c["rerank_score_source"] = "passage"
                elif article_scores[pmid] is not None:
                    c["rerank_score"] = article_scores[pmid]
                    c["rerank_score_source"] = "article"
                c["full_article"] = True
            out.extend(article)
            used += cost
            full.append(pmid)
        else:  # does not fit whole: keep this article's ranked passages
            kept = [c for c in top if c["pmid"] == pmid]
            out.extend(kept)
            used += sum(toks(c) for c in kept)
    rest = [c for c in top if c["pmid"] not in lead]  # further articles stay as ranked passages
    out.extend(rest)
    return out, full, used + sum(toks(c) for c in rest)


def retrieve(svc: Services, question: str, filters: dict | None = None, use_graph: bool = True,
             rerank: bool = True, top_k: int | None = None, candidates: int | None = None,
             full_article_top_n: int | None = None) -> Retrieval:
    s = svc.settings
    top_k, candidates = top_k or s.rerank_top_k, candidates or s.retrieve_candidates
    full_article_top_n = s.full_article_top_n if full_article_top_n is None else max(0, full_article_top_n)
    filters = dict(filters or {})
    timings: dict[str, float] = {}

    def lap(name: str, t0: float) -> None:
        timings[name] = round(time.time() - t0, 2)

    empty_graph: dict[str, Any] = {"pmids": [], "chunk_ids": [], "facts": [], "studies": [], "entities": []}

    with span("retrieve", use_graph=use_graph, rerank=rerank):
        # The scope check, the graph lookup and the query embedding are independent, so they run at the same time
        # (each result is identical to running them one after another). An off-topic question still gets no
        # search and no answer; it only pays for the small graph-entity call that ran alongside the check.
        def timed(name, fn):
            def run():
                t0 = time.time()
                try:
                    return fn()
                finally:
                    lap(name, t0)
            return run

        jobs = {"embed_query": timed("embed_query", lambda: svc.embedder.embed([question], kind="query")[0])}
        if s.scope_check and s.scope_check_first:  # SCOPE_CHECK_FIRST=1: an off-topic question costs one call only
            in_scope, subject = timed("scope", lambda: scope.check(svc.llm, question, svc.db))()
            if not in_scope:
                return Retrieval(question=question, chunks=[], candidates=[], graph=dict(empty_graph),
                                 mode="off_topic", timings=timings, off_topic=True, off_topic_subject=subject)
        elif s.scope_check:
            jobs["scope"] = timed("scope", lambda: scope.check(svc.llm, question, svc.db))
        if use_graph:
            dc = svc.db[decisions.COLLECTION] if s.decision_cache else None
            jobs["graph"] = timed("graph", lambda: graph_retrieve(question, svc.graph_read, svc.llm, cache=dc))
        # each task gets its own copy of the context: LangSmith nesting and the per-question cost tracker follow it
        with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="retrieve") as ex:
            futs = {k: ex.submit(contextvars.copy_context().run, fn) for k, fn in jobs.items()}
            res = {k: f.result() for k, f in futs.items()}
        if "scope" in res:
            in_scope, subject = res["scope"]
            if not in_scope:
                return Retrieval(question=question, chunks=[], candidates=[], graph=dict(empty_graph),
                                 mode="off_topic", timings=timings, off_topic=True, off_topic_subject=subject)
        g = res.get("graph") or dict(empty_graph)
        qvec = res["embed_query"]
        t = time.time()
        open_res = hybrid_search(svc.db, question, qvec, filters, limit=candidates)
        rankings = [[c["_id"] for c in open_res["chunks"]]]
        pool = {c["_id"]: c for c in open_res["chunks"]}
        if use_graph and g["pmids"]:
            gf = {**filters, "pmids": sorted(set(g["pmids"]) & set(filters["pmids"])) if filters.get("pmids") else g["pmids"]}
            if gf["pmids"]:
                g_res = hybrid_search(svc.db, question, qvec, gf, limit=candidates)
                rankings.append([c["_id"] for c in g_res["chunks"]])
                pool.update({c["_id"]: c for c in g_res["chunks"]})
            missing = [cid for cid in g["chunk_ids"] if cid not in pool]
            if missing:
                mf = {"_id": {"$in": missing[:200]}, **_mongo_post_filter(filters)}
                for c in svc.db[mongo.CHUNKS].find(mf, {"embedding": 0}):
                    pool[c["_id"]] = c
            rankings.append([cid for cid in g["chunk_ids"] if cid in pool])
        # Cap each article's share of the candidate pool. Without this a very long document (a guideline with
        # hundreds of chunks) has hundreds of chances to fill the slots while a short review has a handful, and
        # the short one never reaches the reranker at all. Diversity has to start here, not after reranking.
        fused = diversify([pool[i] for i, _ in rrf(rankings, k=60)], candidates, s.candidate_chunks_per_article)
        lap("search", t)
        t = time.time()
        rerank_run_status: dict[str, Any] = {}
        if rerank and fused:
            scores = svc.reranker.score(question, [f"[{c.get('section_title') or c['section']}] {c['text']}" for c in fused])
            for c, sc in zip(fused, scores, strict=True):
                c["rerank_score"] = float(sc)
                c["rerank_score_source"] = "passage"
            ranked = sorted(fused, key=lambda c: (
                -c["rerank_score"],
                str(c.get("pmid") or ""),
                str(c.get("section") or ""),
                str(c.get("chunk_id") or c.get("_id") or ""),
            ))
        else:
            ranked = fused
        rerank_run_status = rerank_status_now() if rerank and fused else {
            "backend": "none" if rerank else "disabled", "model": "none", "api_calls": 0,
            "cache_hits": 0, "cache_only": False,
        }
        lap("rerank", t)
        top = diversify(ranked, max(top_k, s.min_passages), s.max_chunks_per_article)
        resolved_passage_count = len(top)
        if resolved_passage_count < s.min_passages:
            log.warning(
                "retrieval passage floor not met: resolved=%s min=%s rerank=%s top_k=%s candidates=%s",
                resolved_passage_count, s.min_passages, rerank, top_k, candidates,
            )
        # A graph fact is only as good as the passage it came from. The fact goes to Claude either way, so if the
        # reranker drops its chunk the answer cites a finding whose surrounding text was never shown - and the
        # article it belongs to cannot be chosen for a full read. Put those passages back.
        have = {c["_id"] for c in top}
        for cid in [f.get("chunk_id") for f in (g.get("facts") or [])[:MAX_FACTS_IN_CONTEXT] if f.get("chunk_id")]:
            if cid in pool and cid not in have:
                top.append(pool[cid])
                have.add(cid)
        full_pmids: list[str] = []
        context_tokens = sum((c.get("token_count") or len(c.get("text", "").split())) for c in top)
        if full_article_top_n > 0 and top:
            t = time.time()
            top, full_pmids, context_tokens = expand_to_full_articles(svc, top, full_article_top_n,
                                                                      s.context_token_budget)
            lap("full_articles", t)
        top = dedupe_chunks(top)
        _attach_article_meta(svc, top)
        return Retrieval(question=question, chunks=top, candidates=fused, graph=g, mode=open_res["mode"],
                         pmids_pre_rerank=_unique_pmids(fused), pmids_post_rerank=_unique_pmids(ranked),
                         pmids_without_graph=_unique_pmids(open_res["chunks"]), timings=timings,
                         full_article_pmids=full_pmids, context_tokens=context_tokens,
                         rerank_status=rerank_run_status)


def _mongo_post_filter(filters: dict) -> dict:
    from .hybrid_retriever import mql_filter
    return mql_filter(filters)


def _attach_article_meta(svc: Services, chunks: list[dict]) -> None:
    pmids = list({c["pmid"] for c in chunks})
    meta = {a["_id"]: a for a in svc.db[mongo.ARTICLES].find(
        {"_id": {"$in": pmids}}, {"title": 1, "year": 1, "journal": 1, "full_text_available": 1, "study_types": 1})}
    for c in chunks:
        a = meta.get(c["pmid"], {})
        c["article_title"], c["article_year"], c["journal"] = a.get("title"), a.get("year"), a.get("journal")
        c["article_full_text"] = a.get("full_text_available", c.get("full_text_available"))
        c["article_study_types"] = a.get("study_types") or []
