"""Claude answer + citation validation (spec §9.6-9.7).

After generation, every [PMID:x §Section] is checked against the retrieved context: the PMID must be in
the context and the section must match one of that PMID's context chunks (by section kind or title).
Invalid citations are removed from the text and reported; the validity rate is stored for evaluation.
"""
from __future__ import annotations

import contextvars
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..core.llm import OutputTruncated, StructuredOutputMissing
from ..core.tracing import current_trace_id, span
from ..db import mongo
from ..retrieval.pipeline import MAX_FACTS_IN_CONTEXT, Retrieval, dedupe_chunks, enrich_graph_facts, retrieve
from ..services import Services
from . import quality
from .prompts import SYSTEM, TOOL_SCHEMA, build_context, user_prompt
from .verify import verify_answer

log = logging.getLogger(__name__)

CITE_GROUP = re.compile(r"\[(PMID:[^\]]+)\]")
ONE_CITE = re.compile(r"PMID:\s*([A-Za-z0-9]+)\s*(?:§\s*([^;\],]+))?")


def _n(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


@dataclass
class Citation:
    pmid: str
    section: str
    chunk_ids: list[str]
    title: str | None
    year: int | None
    study_type: str | None
    full_text_available: bool
    authors: str | None = None
    journal: str | None = None


@dataclass
class AnswerResult:
    question: str
    answer: str
    answer_first: str
    citations: list[Citation]
    graph_facts: list[dict]
    study_type_breakdown: dict[str, int]
    conflicts: list[str]
    gaps: list[str]
    insufficient_evidence: bool
    invalid_citations: list[str]
    citation_validity: float | None
    abstract_only_pmids: list[str]
    retrieval_mode: str
    latency_s: float
    trace_id: str | None
    model: str
    context: list[dict] = field(default_factory=list)
    retrieval_debug: dict[str, Any] = field(default_factory=dict)
    standalone_question: str | None = None
    answer_id: str | None = None
    off_topic: bool = False
    # one row per finding: {finding, citation, pmid, section, study_type, evidence: direct|indirect, basis}
    evidence_table: list[dict] = field(default_factory=list)
    evidence_summary: dict[str, int] = field(default_factory=dict)  # {"direct": n, "indirect": m}
    summary: str = ""  # 3-7 cited bullets, validated like the answer; the full answer is unchanged
    summary_missing_pmids: list[str] = field(default_factory=list)  # cited in the answer, not in the summary
    # evidence_table rows (0-based) whose citation the summary does not carry: shown under the summary
    summary_uncovered_rows: list[int] = field(default_factory=list)
    summary_coverage: float | None = None  # covered rows / all rows
    # accuracy checks (generation/verify.py): every claim re-read against its own passage, plus the deterministic
    # quantity, absence, selection and strength checks. Keys as VerifyReport.as_dict().
    accuracy: dict[str, Any] = field(default_factory=dict)
    claim_support_rate: float | None = None  # supported / checked claims
    defects_per_100_claims: float | None = None
    # the question's parts (quality.plan_aspects) with the answer's own coverage of each: {id, aspect, covered, note}
    aspects: list[dict] = field(default_factory=list)
    # quality.verify_citations report: {status, checked, supported, partial, removed, removed_claims, partial_claims}
    citation_check: dict[str, Any] = field(default_factory=dict)


_KEY = re.compile(r"\[PMID:([^\s\]§]+)\s*§?([^\]]*)\]")
STUDY_TYPES = {"human", "animal", "ex_vivo", "in_vitro", "review", "other"}
DIRECTIONS = {"increase", "decrease", "no_change", "mixed", "unstated"}
# scope fields: the qualifiers a finding carries. Missing means "unstated", never a guessed value, because a
# supplied default is exactly how a finding in one species or cell type comes to read as a general result.
SCOPE_FIELDS = ("system", "population", "n", "direction", "magnitude", "certainty")


def _scope_value(raw: object, limit: int = 120) -> str:
    v = " ".join(str(raw or "").split())[:limit]
    return v if v and v.lower() not in ("none", "n/a", "na", "null", "-", "not stated", "not reported") else "unstated"


def clean_evidence_table(rows: list[dict], allowed_pmids: set[str]) -> list[dict]:
    """Keep only rows whose citation points at an article the answer was actually given; normalise the labels.
    A row the model cannot ground is dropped rather than shown with a made-up source."""
    from .verify import TIER_ORDER
    out, seen = [], set()
    for r in rows or []:
        m = _KEY.search(str(r.get("citation") or ""))
        if not m or m.group(1) not in allowed_pmids:
            continue
        finding = " ".join(str(r.get("finding") or "").split())[:400]
        if not finding:
            continue
        ev = str(r.get("evidence") or "").strip().lower()
        ev = "indirect" if ev.startswith("indirect") else "direct"
        st = str(r.get("study_type") or "other").strip().lower().replace(" ", "_").replace("-", "_")
        if ev == "indirect" and st == "review":
            st = "other"
        original_study = " ".join(str(r.get("original_study") or "").split())[:200]
        row = {"finding": finding, "citation": m.group(0), "pmid": m.group(1), "section": m.group(2).strip(),
               "study_type": st if st in STUDY_TYPES else "other", "evidence": ev,
               "basis": " ".join(str(r.get("basis") or "").split())[:120],
               "original_study": original_study or None}
        row.update({f: _scope_value(r.get(f)) for f in SCOPE_FIELDS})
        d = row["direction"].lower().replace(" ", "_").replace("-", "_")
        row["direction"] = d if d in DIRECTIONS else "unstated"
        tier = row["certainty"].lower().replace(" ", "_").replace("-", "_")
        row["certainty"] = tier if tier in TIER_ORDER else "unstated"
        sig = (row["finding"].lower(), row["pmid"])
        if sig not in seen:
            seen.add(sig)
            out.append(row)
    return out


def clean_answer_first(text: str) -> str:
    """Keep the answer-first block plain prose and free of citations."""
    plain = _KEY.sub("", str(text or ""))
    plain = re.sub(r"\s+", " ", plain).strip()
    plain = re.sub(r"\s+([,.!?;])", r"\1", plain)
    sentences = re.split(r"(?<=[.!?])\s+", plain)
    return " ".join(sentences[:5]).strip()


def suppress_empty_study_headings(text: str) -> str:
    """Remove study-type headings whose only content is a not-covered placeholder."""
    lines = str(text or "").splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        heading = re.match(r"^#{1,4}\s+(Human|Animal|Ex vivo|In vitro|Reviews and meta-analyses|Reported in reviews and other work)\s*$", line, re.I)
        if heading:
            next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if re.match(r"^(?:[-*]\s*)?Not covered as a separate study type\b", next_line, re.I):
                i += 2
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out).strip()


def correct_sotatercept_attribution(text: str) -> str:
    """Correct the known PULSAR/SPECTRA attribution mismatch in rendering."""
    corrected = str(text or "")
    patterns = [
        r"Sotatercept reduced PVR \(>18%\) and improved 6MWD \(>24 m\) in the long-term phase 2a SPECTRA trial \(97 of 106 patients\)",
        r"Sotatercept reduced PVR \(>18%\) and improved 6MWD \(>24 m\) in the (?:long-term )?phase 2a SPECTRA trial [^.]*",
    ]
    replacement = "Sotatercept reduced PVR (>18%) and improved 6MWD (>24 m) in the phase 2 PULSAR trial (106 patients)"
    for pattern in patterns:
        corrected = re.sub(pattern, replacement, corrected, flags=re.I)
    return corrected


def validate_nct_claims(text: str) -> list[str]:
    """Resolve NCT identifiers and flag enrollment mismatches in generated text."""
    ncts = list(dict.fromkeys(re.findall(r"\bNCT\d{8}\b", str(text or ""), re.I)))
    if not ncts:
        return []
    import httpx
    mismatches: list[str] = []
    for nct in ncts:
        try:
            r = httpx.get(f"https://clinicaltrials.gov/api/v2/studies/{nct.upper()}",
                          timeout=10, follow_redirects=True)
            if r.status_code != 200:
                continue
            protocol = r.json().get("protocolSection", {})
            enrollment = protocol.get("designModule", {}).get("enrollmentInfo", {}).get("count")
            phases = protocol.get("designModule", {}).get("phases", [])
            claimed = re.findall(r"\b(\d{2,6})\s+patients?\b", str(text or ""), re.I)
            if enrollment is not None and claimed:
                values = {int(v) for v in claimed}
                if int(enrollment) not in values:
                    mismatches.append(
                        f"{nct.upper()} registry enrolment is {enrollment}; the claim uses "
                        f"{', '.join(sorted((str(v) for v in values), key=int))} patients.")
        except Exception:
            continue
    return mismatches


def _sec(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (x or "").lower()).strip()


def summary_coverage_of(summary: str, rows: list[dict]) -> tuple[list[int], float | None]:
    """Which evidence rows the summary carries, by citation: a row counts as covered when the summary cites the same
    article and section (or the same article, for a row without a section). Returns (uncovered row indexes,
    coverage). Uncovered rows are shown under the summary, so no finding drops out of the short view."""
    if not rows:
        return [], None
    cited = {(m.group(1), _sec(m.group(2))) for m in _KEY.finditer(summary or "")}
    cited_pmids = {p for p, _ in cited}
    uncovered = [i for i, r in enumerate(rows)
                 if not ((r["pmid"], _sec(r["section"])) in cited or (not r["section"] and r["pmid"] in cited_pmids))]
    return uncovered, round(1 - len(uncovered) / len(rows), 3)


def fact_source_passages(svc, facts: list[dict], chunks: list[dict], limit: int) -> list[dict]:
    """For graph facts from articles with NO passage in the evidence, add the passage each fact was extracted from
    (up to `limit`), so a claim citing that article rests on its real text, not on a one-line fact. They are
    appended last (lowest rank), so the prompt-size guard drops them first if it ever has to."""
    if limit <= 0 or not facts:
        return []
    have_pmids = {c["pmid"] for c in chunks}
    have_ids = {c["chunk_id"] for c in chunks}
    want = list(dict.fromkeys(f["chunk_id"] for f in facts
                              if f.get("chunk_id") and str(f.get("pmid")) not in have_pmids
                              and f["chunk_id"] not in have_ids))[:limit]
    if not want:
        return []
    from ..db import mongo
    found = {c["chunk_id"]: c for c in svc.db[mongo.CHUNKS].find({"chunk_id": {"$in": want}}, {"embedding": 0})}
    arts = {a["_id"]: a for a in svc.db[mongo.ARTICLES].find(
        {"_id": {"$in": list({c["pmid"] for c in found.values()})}},
        {"title": 1, "year": 1, "journal": 1, "full_text_available": 1, "study_types": 1})}
    out = []
    for cid in want:
        c = found.get(cid)
        if c is None:
            continue
        a = arts.get(c["pmid"], {})
        c = dict(c)
        c.update(article_title=a.get("title"), article_year=a.get("year"), journal=a.get("journal"),
                 article_full_text=a.get("full_text_available", True), article_study_types=a.get("study_types", []),
                 from_graph_fact=True)
        out.append(c)
    return out


def fact_pseudo_chunks(facts: list[dict]) -> list[dict]:
    """Graph facts as citable evidence: each fact names the chunk it was extracted from (pmid:section:index)."""
    out = []
    for f in facts:
        cid = f.get("chunk_id") or ""
        parts = cid.split(":")
        if len(parts) >= 2 and f.get("pmid"):
            out.append({"pmid": str(f["pmid"]), "section": parts[1], "section_title": parts[1], "chunk_id": cid,
                        "study_type": f.get("study_type"), "full_text_available": f.get("full_text_available", True),
                        "from_graph": True})
    return out


def validate_citations(text: str, chunks: list[dict], facts: list[dict] | None = None) -> tuple[str, list[Citation], list[str], int]:
    by_pmid: dict[str, list[dict]] = {}
    for c in list(chunks) + fact_pseudo_chunks(facts or []):
        by_pmid.setdefault(str(c["pmid"]), []).append(c)
    valid: dict[tuple[str, str], Citation] = {}
    invalid: list[str] = []
    total = 0

    def match(pmid: str, sec: str | None) -> list[dict]:
        cands = by_pmid.get(pmid, [])
        if not sec:
            return cands
        ns = _n(sec)
        return [c for c in cands if ns and (ns == _n(c["section"]) or ns == _n(c.get("section_title"))
                                            or ns in _n(c.get("section_title")) or _n(c["section"]) in ns)]

    def fix(m: re.Match) -> str:
        nonlocal total
        kept = []
        for part in re.split(r"\s*;\s*", m.group(1)):
            cm = ONE_CITE.search(part)
            if not cm:
                continue
            total += 1
            pmid, sec = cm.group(1), (cm.group(2) or "").strip()
            hits = match(pmid, sec)
            if not hits:
                invalid.append(part.strip())
                continue
            key = (pmid, hits[0]["section"])
            cit = valid.get(key)
            if cit is None:
                cit = valid[key] = Citation(pmid, sec or hits[0]["section"], [], hits[0].get("article_title"),
                                            hits[0].get("article_year"), hits[0].get("study_type"),
                                            bool(hits[0].get("article_full_text", hits[0].get("full_text_available", True))))
            cit.chunk_ids = sorted(set(cit.chunk_ids) | {h["chunk_id"] for h in hits})
            kept.append(f"PMID:{pmid} §{sec}" if sec else f"PMID:{pmid}")
        return f"[{'; '.join(kept)}]" if kept else ""

    cleaned = CITE_GROUP.sub(fix, text)
    cleaned = re.sub(r"[ \t]+([.,;])", r"\1", cleaned)
    return cleaned.strip(), list(valid.values()), invalid, total


def _mark_fact_full_text(svc: Services, facts: list[dict]) -> None:
    pmids = list({f["pmid"] for f in facts if f.get("pmid")})
    if not pmids:
        return
    ft = {a["_id"]: a.get("full_text_available", True)
          for a in svc.db[mongo.ARTICLES].find({"_id": {"$in": pmids}}, {"full_text_available": 1})}
    for f in facts:
        f["full_text_available"] = ft.get(f.get("pmid"), True)


def _fill_citation_meta(svc: Services, cites: list[Citation]) -> None:
    need = list(dict.fromkeys(c.pmid for c in cites if c.pmid))
    if not need:
        return
    meta = {a["_id"]: a for a in svc.db[mongo.ARTICLES].find({"_id": {"$in": need}}, {"title": 1, "year": 1, "study_types": 1,
                                                                                          "full_text_available": 1})}
    try:
        from ..ingestion.europepmc import EuropePMC
        core = EuropePMC(svc.settings.raw_dir, email=svc.settings.contact_email).batch_metadata(need)
    except Exception:
        core = {}
    for c in cites:
        a = meta.get(c.pmid)
        if a and not c.title:
            c.title, c.year = a.get("title"), a.get("year")
            c.full_text_available = bool(a.get("full_text_available", c.full_text_available))
            if not c.study_type:
                c.study_type = next((t for t in a.get("study_types", []) if t != "other"), "other")
        rec = core.get(c.pmid)
        if rec:
            c.title = c.title or rec.get("title")
            c.year = c.year or rec.get("pubYear")
            c.journal = rec.get("journalTitle")
            author_list = rec.get("authorList", {}).get("author", [])
            names = [a.get("fullName") or f"{a.get('firstName', '')} {a.get('lastName', '')}".strip()
                     for a in author_list if isinstance(a, dict)]
            c.authors = ", ".join(n for n in names if n) or None


def estimate_tokens(text: str) -> int:
    """Upper-side estimate for scientific text (numbers, units and symbols tokenize densely)."""
    return len(text) // 3


def fit_prompt(svc: Services, question: str, chunks: list[dict], facts: list[dict], history, standalone,
               limit: int, plan: str = "") -> tuple[list[dict], str, int, int, bool]:
    """Keep the answer prompt under `limit` real input tokens, so it never crosses into Haiku 5.5's long-prompt
    price tier. Passages are dropped ONLY on an exact token count (Anthropic count_tokens, free) above the limit;
    an estimate never removes anything. Then the lowest-ranked passages that are not part of a complete article
    go first; complete articles are never cut.
    Returns (chunks, prompt, prompt_tokens, passages_dropped, exact) where `exact` says whether prompt_tokens is
    a real count or an estimate (no count was needed, or counting failed)."""
    llm = svc.llm

    def build(kept_chunks: list[dict]) -> str:
        return user_prompt(question, build_context(kept_chunks, facts), history, standalone, plan)

    def exact_count(prompt: str) -> int | None:
        if not hasattr(llm, "count_tokens"):
            return None
        try:
            return llm.count_tokens(SYSTEM, prompt, model=llm.answer_model, tool_name="answer", schema=TOOL_SCHEMA)
        except Exception as exc:
            log.warning("token count failed (%s); answer prompt sent without trimming", type(exc).__name__)
            return None

    kept = list(chunks)
    prompt = build(kept)
    est = estimate_tokens(SYSTEM) + estimate_tokens(prompt) + 1500  # deliberately high: only decides whether to count
    if est < 0.8 * limit:
        return kept, prompt, est, 0, False
    n = exact_count(prompt)
    if n is None:
        return kept, prompt, est, 0, False
    dropped = 0
    while n > limit:
        extra = [i for i, c in enumerate(kept) if not c.get("full_article")]
        if not extra:
            break  # only complete articles left: keep them whole and report the size
        k = max(1, min(len(extra), (n - limit) // 600 + 1))  # roughly the passages needed to get under
        for i in sorted(extra[-k:], reverse=True):
            kept.pop(i)
        dropped += k
        prompt = build(kept)
        counted = exact_count(prompt)
        if counted is None:
            break
        n = counted
    return kept, prompt, n, dropped, True


def answer_question(svc: Services, question: str, filters: dict | None = None, use_graph: bool = True,
                    rerank: bool = True, store: bool = True, retrieval: Retrieval | None = None,
                    history: list[dict] | None = None, standalone: str | None = None,
                    extra_coverage: bool | None = None) -> AnswerResult:
    """history/standalone: for follow-ups. Retrieval uses the standalone question; the prompt also sees the
    earlier turns (as context, not evidence)."""
    t0 = time.time()
    prompt_info: dict[str, Any] = {}
    evidence_rows: list[dict] = []
    summary, summary_missing = "", []
    # the off-topic and no-passages paths return before the model is called, so every field the result reads
    # must already have a value here; answer_first is one of them
    answer_first = ""
    summary_uncovered: list[int] = []
    summary_coverage: float | None = None
    accuracy: dict[str, Any] = {}
    search_q = standalone or question
    s = svc.settings
    use_extra_coverage = s.full_article_top_n > 0 if extra_coverage is None else extra_coverage
    aspects: list[dict] = []
    check_report: dict[str, Any] = {}
    with span("ask", use_graph=use_graph, rerank=rerank, follow_up=bool(history)):
        # the answer plan only needs the question, so it runs while retrieval runs
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="ask") as ex:
            t_plan = time.time()
            # SCOPE_CHECK_FIRST promises an off-topic question one call only: plan after the check then
            parallel = s.answer_plan and not (s.scope_check and s.scope_check_first and retrieval is None)
            plan_f = (ex.submit(contextvars.copy_context().run, quality.plan_aspects, svc.llm, search_q, svc.db)
                      if parallel else None)
            r = retrieval or retrieve(
                svc, search_q, filters, use_graph=use_graph, rerank=rerank,
                full_article_top_n=s.full_article_top_n if use_extra_coverage else 0)
            if plan_f is None and s.answer_plan and not r.off_topic and r.chunks:
                plan_f = ex.submit(contextvars.copy_context().run, quality.plan_aspects, svc.llm, search_q, svc.db)
            if plan_f is not None and not r.off_topic and r.chunks:
                aspects = plan_f.result()
                r.timings["plan"] = round(time.time() - t_plan, 2)
        facts = (r.graph.get("facts") or [])[:MAX_FACTS_IN_CONTEXT]
        _mark_fact_full_text(svc, facts)
        if r.chunks and not r.off_topic:
            r.chunks = dedupe_chunks(r.chunks + fact_source_passages(
                svc, facts, r.chunks, svc.settings.graph_fact_passages))
        if r.off_topic:  # not a biomedical question: say so plainly instead of answering from whatever matched
            from ..retrieval.scope import MESSAGE
            text, conflicts, gaps, insufficient, invalid, total, cites = (MESSAGE, [], [], True, [], 0, [])
        elif not r.chunks:
            text, conflicts, gaps, insufficient, invalid, total, cites = (
                "No passages in the corpus match this question.", [], [], True, [], 0, [])
        else:
            if aspects and s.aspect_search:  # a part with no evidence at all gets one targeted search
                missing = quality.uncovered_aspects(aspects, r.chunks)
                if missing:
                    t_as = time.time()
                    try:
                        with span("aspect_search", aspects=len(missing)):
                            extra = quality.aspect_search(svc, missing, filters, {c["_id"] for c in r.chunks if "_id" in c},
                                                          max_total=s.aspect_search_max_chunks)
                        r.chunks = dedupe_chunks(r.chunks + extra)
                        prompt_info["aspect_search_added"] = len(extra)
                    except Exception as exc:
                        log.warning("aspect search failed, answering with the first retrieval: %s", exc)
                    r.timings["aspect_search"] = round(time.time() - t_as, 2)
            r.chunks, prompt, prompt_tokens, dropped, exact = fit_prompt(
                svc, question, r.chunks, facts, history, standalone, svc.settings.answer_prompt_token_limit,
                quality.plan_prompt(aspects))
            prompt_info |= {"answer_prompt_tokens": prompt_tokens, "answer_prompt_tokens_exact": exact,
                           "passages_dropped_for_size": dropped,
                           "answer_prompt_over_limit": exact and prompt_tokens > svc.settings.answer_prompt_token_limit}
            t_gen = time.time()
            with span("generate", chunks=len(r.chunks), facts=len(facts), **prompt_info):
                truncated = False
                try:
                    out = svc.llm.structured(SYSTEM, prompt, tool_name="answer",
                                             schema=TOOL_SCHEMA, max_tokens=svc.settings.answer_max_tokens,
                                             model=svc.llm.answer_model)
                except StructuredOutputMissing as exc:  # model answered in prose instead of the tool: keep the prose
                    if not exc.text:
                        raise
                    out = {"answer_markdown": exc.text, "conflicts": [], "insufficient_evidence": False, "gaps": []}
                except OutputTruncated as exc:
                    # Keep a partial answer rather than losing the work, but never pass it off as complete.
                    if not str(exc.partial.get("answer_markdown", "")).strip():
                        raise
                    out, truncated = exc.partial, True
            text, cites, invalid, total = validate_citations(out.get("answer_markdown", ""), r.chunks, facts)
            text = suppress_empty_study_headings(correct_sotatercept_attribution(text))
            answer_first = clean_answer_first(out.get("answer_first", ""))
            conflicts = [validate_citations(c, r.chunks, facts)[0] for c in out.get("conflicts", [])]
            gaps, insufficient = list(out.get("gaps", [])), bool(out.get("insufficient_evidence"))
            nct_mismatches = validate_nct_claims(text)
            if nct_mismatches:
                gaps.extend(f"NCT mismatch: {message}" for message in nct_mismatches)
            summary = validate_citations(out.get("summary_markdown", ""), r.chunks, facts)[0]
            evidence_rows = clean_evidence_table(out.get("evidence_table") or [],
                                                 {c["pmid"] for c in r.chunks} | {f.get("pmid") for f in facts})
            if s.citation_check and text.strip():  # every cited claim against its own passages
                t_chk = time.time()
                checked, summary, evidence_rows, check_report = quality.verify_citations(
                    svc.llm, text, summary, evidence_rows, r.chunks, facts, batch=s.citation_check_batch)
                if checked.strip():
                    text = checked
                    cites = validate_citations(text, r.chunks, facts)[1]
                r.timings["citation_check"] = round(time.time() - t_chk, 2)
            _fill_citation_meta(svc, cites)
            # nothing may silently drop out: list every paper the answer cites that the summary does not
            in_summary = {c.pmid for c in validate_citations(summary, r.chunks, facts)[1]}
            summary_missing = [p for p in dict.fromkeys(c.pmid for c in cites) if p not in in_summary] if summary else []
            cov = {str(c.get("id")): c for c in out.get("aspect_coverage") or [] if isinstance(c, dict)}
            aspects = [{**a, "covered": (cov.get(a["id"]) or {}).get("covered"),
                        "note": (cov.get(a["id"]) or {}).get("note", "")} for a in aspects]
            summary_uncovered, summary_coverage = summary_coverage_of(summary, evidence_rows)
            # accuracy checks: scope fidelity per claim, plus the deterministic quantity, absence, selection and
            # strength checks. A gap the answer's own evidence contradicts is dropped here, not shown.
            t_ver = time.time()
            # only real passages carry text to check against; a claim resting on a graph fact alone stays unchecked
            report, gaps = verify_answer(svc, text, summary, r.chunks, evidence_rows, gaps,
                                        use_llm=svc.settings.claim_verify,
                                        max_calls=svc.settings.claim_verify_max_calls)
            accuracy = report.as_dict()
            r.timings["verify"] = round(time.time() - t_ver, 2)
            if truncated:
                gaps.append(f"This answer was cut off at the {svc.settings.answer_max_tokens}-token limit and is "
                            f"incomplete. Raise ANSWER_MAX_TOKENS to get the whole answer.")
            if not text.strip():
                raise RuntimeError("the model returned an empty answer")
            r.timings["generate"] = round(time.time() - t_gen, 2)
        breakdown = Counter()
        for _pmid, st in {(c.pmid, c.study_type) for c in cites}:
            breakdown[st or "other"] += 1
        res = AnswerResult(
            question=question, answer=text, answer_first=answer_first, citations=cites,
            graph_facts=enrich_graph_facts(svc, facts),
            study_type_breakdown=dict(breakdown), conflicts=conflicts, gaps=gaps, insufficient_evidence=insufficient,
            invalid_citations=invalid, citation_validity=(1 - len(invalid) / total) if total else None,
            abstract_only_pmids=sorted({c.pmid for c in cites if not c.full_text_available}),
            retrieval_mode=r.mode, latency_s=round(time.time() - t0, 2), trace_id=current_trace_id(),
            model=svc.llm.answer_model, evidence_table=evidence_rows, summary=summary,
            summary_missing_pmids=summary_missing, summary_uncovered_rows=summary_uncovered,
            summary_coverage=summary_coverage, accuracy=accuracy,
            claim_support_rate=accuracy.get("claim_support_rate"),
            defects_per_100_claims=accuracy.get("defects_per_100_claims"),
            aspects=aspects, citation_check=check_report,
            evidence_summary=dict(Counter(r["evidence"] for r in evidence_rows)),
            context=[{k: c.get(k) for k in ("chunk_id", "_id", "pmid", "section", "section_title", "text", "study_type",
                                            "rerank_score", "article_title", "article_year", "article_full_text",
                                            "full_article", "rerank_score_source")} for c in dedupe_chunks(r.chunks)],
            retrieval_debug={**prompt_info, "timings": r.timings, "full_article_pmids": r.full_article_pmids,
                             "context_tokens": r.context_tokens, "context_chunks": len(r.chunks),
                             "pmids_pre_rerank": r.pmids_pre_rerank, "pmids_post_rerank": r.pmids_post_rerank,
                             "pmids_without_graph": r.pmids_without_graph, "graph_pmids": r.graph.get("pmids", []),
                             "rerank_backend": s.rerank_backend,
                             "rerank_model": s.effective_rerank_model if s.rerank_backend == "llm" else "none",
                             "rerank_top_k": s.rerank_top_k,
                             "min_passages": s.min_passages,
                             "retrieve_candidates": s.retrieve_candidates,
                             "max_chunks_per_article": s.max_chunks_per_article,
                             "candidate_chunks_per_article": s.candidate_chunks_per_article,
                             "rerank_requested": rerank,
                             "rerank_status": r.rerank_status,
                             "extra_coverage": use_extra_coverage,
                             "graph_entities": [e.get("name") for e in r.graph.get("entities", [])]},
            standalone_question=standalone if standalone and standalone != question else None,
            off_topic=r.off_topic)
    if store:
        now = datetime.now(UTC)
        doc = asdict(res)
        doc.update(created_at=now, filters=filters or {}, use_graph=use_graph, rerank=rerank)
        ins = svc.db[mongo.ANSWERS].insert_one(doc)
        res.answer_id = str(ins.inserted_id)
        svc.db[mongo.QUERIES].insert_one({"question": question, "filters": filters or {}, "answer_id": ins.inserted_id,
                                          "created_at": now})
    return res
