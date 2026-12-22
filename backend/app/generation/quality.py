"""Answer quality: plan the question's parts, fill evidence gaps, and check every citation against its passage.

Three steps around answer generation, each cheap, each failing open (a broken step never blocks an answer):

1. Plan (ANSWER_PLAN). One small extraction-model call splits the question into the parts a complete answer must
   cover (e.g. "monocrotaline", "Sugen/hypoxia", "compare lesions and RV remodelling"), each with a short keyword
   phrase and a search query. It runs alongside retrieval, so it adds no wait. The answer prompt lists the parts and
   the answer reports each part's coverage.

2. Gap search (ASPECT_SEARCH). A part whose keywords appear nowhere in the retrieved evidence gets one targeted
   search (hybrid search + rerank, no graph, no new LLM call) and its best few passages are added to the evidence.
   Retrieval already finds most of what a question needs, so most questions skip this step entirely.

3. Citation check (CITATION_CHECK). After the answer is written, every cited sentence of the answer and summary is
   checked against the cited section's passages that best match it, in parallel batches on the extraction model.
   A claim judged unsupported gets a second look against the best-matching passages of the whole cited article,
   and is removed only if that also fails; evidence rows whose citation disappears with it go too. Removals are
   reported. "Partly supported" claims stay. If the check itself fails, the answer is kept unchanged.
"""
from __future__ import annotations

import contextvars
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from ..core.tracing import span

log = logging.getLogger(__name__)

PLAN_CACHE = "answer_plan_cache"
PLAN_VERSION = "1"

# ------------------------------------------------------------------------------------------------- 1. plan

PLAN_SYSTEM = """You plan answers for a biomedical research assistant. Split the question into the distinct parts a
complete, expert answer must cover: each named entity, model, mechanism, comparison, population or outcome the
question asks about, plus any comparison or distinction it asks for. 2 to 8 parts; do not invent parts the question
does not ask for. For each part give:
- aspect: what the answer must cover, in a short phrase;
- keywords: 1-4 distinctive words that a passage covering it would contain (no generic words like "role",
  "mechanism", "evidence");
- query: a short literature-search query for that part on its own."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"aspects": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
        "type": "object",
        "properties": {"aspect": {"type": "string"}, "keywords": {"type": "string"}, "query": {"type": "string"}},
        "required": ["aspect", "keywords", "query"]}}},
    "required": ["aspects"],
}


def _clean_plan(raw: Any) -> list[dict]:
    out = []
    for i, a in enumerate((raw or {}).get("aspects") or [] if isinstance(raw, dict) else []):
        if not isinstance(a, dict):
            continue
        aspect = " ".join(str(a.get("aspect") or "").split())[:160]
        if not aspect:
            continue
        out.append({"id": f"A{len(out) + 1}", "aspect": aspect,
                    "keywords": " ".join(str(a.get("keywords") or aspect).split())[:80],
                    "query": " ".join(str(a.get("query") or aspect).split())[:200]})
        if len(out) >= 8 or i > 20:
            break
    return out


def plan_aspects(llm, question: str, db=None) -> list[dict]:
    """The question's parts, cached by question text. [] on any failure (the answer is then written as before)."""
    key = sha256(f"{PLAN_VERSION}\x1f{' '.join(question.lower().split())}".encode()).hexdigest()
    if db is not None:
        try:
            hit = db[PLAN_CACHE].find_one({"_id": key})
            if hit:
                return hit["aspects"]
        except Exception as exc:
            log.debug("plan cache read failed: %s", exc)
    try:
        with span("answer_plan"):
            raw = llm.structured(PLAN_SYSTEM, f"Question: {question}", tool_name="answer_plan", schema=PLAN_SCHEMA,
                                 max_tokens=800, model=getattr(llm, "extraction_model", None))
    except Exception as exc:
        log.warning("answer plan failed, answering without one: %s", exc)
        return []
    aspects = _clean_plan(raw)
    if aspects and db is not None:
        try:
            db[PLAN_CACHE].replace_one({"_id": key}, {"_id": key, "question": question, "aspects": aspects,
                                                      "created_at": datetime.now(UTC)}, upsert=True)
        except Exception as exc:
            log.debug("plan cache write failed: %s", exc)
    return aspects


def plan_prompt(aspects: list[dict]) -> str:
    if not aspects:
        return ""
    lines = "\n".join(f"- {a['id']}: {a['aspect']}" for a in aspects)
    return ("\n\nParts of the question a complete answer must cover (cover every one that the evidence supports, "
            "give each a clear place in the answer, and list any part the evidence does not support in gaps; "
            "these ids are for aspect_coverage only - never write them in the answer or summary):\n"
            + lines)


# ------------------------------------------------------------------------------------------- 2. gap search

def uncovered_aspects(aspects: list[dict], chunks: list[dict]) -> list[dict]:
    """Parts whose keywords appear nowhere in the evidence (same keyword matcher as the eval's key points)."""
    from ..eval.golden import covered, norm
    text = norm(" ".join(c.get("text", "") for c in chunks))
    return [a for a in aspects if not covered(a["keywords"], text)]


def aspect_search(svc, aspects: list[dict], filters: dict | None, have: set[str], per_aspect: int = 3,
                  max_total: int = 12) -> list[dict]:
    """Best few new passages for each uncovered part: hybrid search + rerank on the part's own query."""
    from ..retrieval import pipeline as rp  # the same search the pipeline runs (and the one tests replace)
    if not aspects:
        return []
    added: list[dict] = []
    queries = [a["query"] for a in aspects]
    vecs = svc.embedder.embed(queries, kind="query")
    for a, q, qvec in zip(aspects, queries, vecs, strict=True):
        if len(added) >= max_total:
            break
        res = rp.hybrid_search(svc.db, q, qvec, dict(filters or {}), limit=30)
        pool = [c for c in res["chunks"] if c["_id"] not in have]
        if not pool:
            continue
        try:
            scores = svc.reranker.score(q, [f"[{c.get('section_title') or c.get('section')}] {c['text']}" for c in pool])
            for c, sc in zip(pool, scores, strict=True):
                c["rerank_score"] = float(sc)
                c["rerank_score_source"] = "passage"
            pool.sort(key=lambda c: -c["rerank_score"])
        except Exception as exc:
            log.warning("aspect rerank failed, using search order: %s", exc)
        for c in pool[:per_aspect]:
            if len(added) >= max_total:
                break
            c["aspect_search"] = a["id"]
            have.add(c["_id"])
            added.append(c)
    rp._attach_article_meta(svc, added)
    return added


# ------------------------------------------------------------------------------------------ 3. citation check

_CITE_GROUP = re.compile(r"\[(PMID:[^\]]+)\]")
_ONE = re.compile(r"PMID:\s*([A-Za-z0-9]+)\s*(?:§\s*([^;\],]+))?")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(*])")  # a citation after the full stop stays with its sentence
_N = re.compile(r"[^a-z0-9]+")

VERIFY_SYSTEM = """You check citations in a biomedical answer. You get a numbered list of PASSAGES, then the claims;
under each claim, CITED gives the ids of the passages that claim cites. Judge each claim ONLY against the passages
its CITED line names (other passages in the list belong to other claims), and only whether they support the claim
as written:
- yes: the passages state it (paraphrase, rounding and summarising are fine);
- partial: the passages support the gist but the claim adds a detail, number, species, direction or strength that
  they do not state;
- no: the passages do not support it, contradict it, or are about something else.
Do not use outside knowledge. A claim marked "(reported in review)" or "(cited from other work)" is supported when
the passage reports that finding, even second-hand."""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "support": {"type": "string", "enum": ["yes", "partial", "no"]},
                       "reason": {"type": "string", "description": "a few words, for 'partial' and 'no'"}},
        "required": ["id", "support"]}}},
    "required": ["verdicts"],
}


def _n(s: str | None) -> str:
    return _N.sub(" ", (s or "").lower()).strip()


_STOP = set("""the and for with from that this were was are have has had been into than then also which their there
these those over under between after before during within without among about such more less most both each other
its not but can may our was in on of to by as at or an a is be it""".split())


def _terms(text: str) -> set[str]:
    return {w for w in _n(text).split() if (len(w) > 2 or w.isdigit()) and w not in _STOP}


def _best(claim_terms: set[str], cands: list[dict], k: int) -> list[dict]:
    """The candidate passages sharing the most words with the claim (a long section is split into many passages;
    the one stating the claim is rarely the first)."""
    scored = sorted(cands, key=lambda c: -len(claim_terms & _terms(c.get("text", ""))))
    return scored[:k]


def _passages_for(claim: str, cites: list[tuple[str, str]], by_pmid: dict[str, list[dict]], whole_article: bool = False,
                  k: int = 2, limit_chars: int = 1800) -> list[tuple[str, str]]:
    """For each citation: the passages of the cited section that best match the claim, as (key, text). The key
    lets a batch show a passage once however many claims cite it. whole_article=True searches every passage of the
    cited article instead (the second look before a claim is removed)."""
    ct = _terms(claim)
    out = []
    for pmid, sec in cites:
        cands = by_pmid.get(pmid, [])
        ns = _n(sec)
        if not whole_article and ns:
            in_sec = [c for c in cands if ns == _n(c.get("section")) or ns == _n(c.get("section_title"))
                      or ns in _n(c.get("section_title")) or (_n(c.get("section")) and _n(c.get("section")) in ns)]
            cands = in_sec or cands
        for c in _best(ct, cands, k if not whole_article else k + 1):
            text = f"[PMID:{pmid} §{c.get('section_title') or c.get('section') or sec}] {c.get('text', '')[:limit_chars]}"
            out.append((str(c.get("chunk_id") or c.get("_id") or text), text))
    return out


def verify_prompt(b: list[dict], by_pmid: dict[str, list[dict]], whole: bool) -> str:
    """One check call: every passage the batch cites, once, then the claims naming their passages by id."""
    pid: dict[str, str] = {}
    passages: list[str] = []
    claims: list[str] = []
    for it in b:
        claim = _CITE_GROUP.sub("", it["claim"]).strip()
        ids = []
        for key, text in _passages_for(claim, it["cites"], by_pmid, whole_article=whole):
            if key not in pid:
                pid[key] = f"P{len(pid) + 1}"
                passages.append(f"[{pid[key]}] {text}")
            if pid[key] not in ids:
                ids.append(pid[key])
        claims.append(f"### {it['id']}\nCLAIM: {claim}\nCITED: {', '.join(ids) or 'none'}")
    return "PASSAGES:\n" + "\n".join(passages) + "\n\nCLAIMS:\n\n" + "\n\n".join(claims)


def _cites_in(s: str) -> list[tuple[str, str]]:
    out = []
    for g in _CITE_GROUP.findall(s):
        for part in re.split(r"\s*;\s*", g):
            m = _ONE.search(part)
            if m:
                out.append((m.group(1), (m.group(2) or "").strip()))
    return list(dict.fromkeys(out))


def answer_claims(text: str) -> list[str]:
    """Cited sentences of the answer, as they appear in the text (so they can be removed exactly)."""
    claims = []
    for line in text.splitlines():
        body = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line.strip())  # list markers stay when a claim is removed
        if not body or body.startswith("#") or "PMID:" not in body:
            continue
        for s in _SENT_SPLIT.split(body):
            if "PMID:" in s and len(s.strip()) > 15:
                claims.append(s.strip())
    return claims


def _remove_claims(text: str, bad: list[str]) -> str:
    for s in bad:
        text = text.replace(s, "", 1)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped in ("-", "*", "•") or re.fullmatch(r"[-*•]\s*[.;,]?", stripped or "x"):
            continue  # a bullet whose only sentence was removed
        lines.append(re.sub(r"[ \t]{2,}", " ", line).rstrip())
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def verify_citations(llm, answer: str, summary: str, rows: list[dict], chunks: list[dict], facts: list[dict],
                     batch: int = 12, workers: int = 4) -> tuple[str, str, list[dict], dict]:
    """Check every cited claim against the passages it cites; remove the unsupported ones.
    Returns (answer, summary, rows, report). report = {status, checked, supported, partial, removed,
    removed_claims: [{claim, reason}], partial_claims: [...]}."""
    from .answer import fact_pseudo_chunks
    by_pmid: dict[str, list[dict]] = {}
    for c in list(chunks):
        by_pmid.setdefault(str(c["pmid"]), []).append(c)
    for f in facts or []:  # a graph fact's own sentence is part of what it cites
        for pc in fact_pseudo_chunks([f]):
            pc["text"] = f"{f.get('source')} {f.get('rel')} {f.get('target')}. {f.get('evidence') or ''}"
            by_pmid.setdefault(pc["pmid"], []).append(pc)

    items: list[dict] = []  # {id, kind, claim, cites}
    seen: dict[str, str] = {}
    for kind, claims in (("answer", answer_claims(answer)), ("summary", answer_claims(summary))):
        for cl in claims:
            cites = _cites_in(cl)
            if not cites:
                continue
            sig = _n(_CITE_GROUP.sub("", cl)) + "|" + ";".join(f"{p}:{_n(s)}" for p, s in cites)
            if sig in seen:
                items.append({"id": seen[sig], "kind": kind, "claim": cl, "dup": True})
                continue
            iid = f"C{len(seen) + 1}"
            seen[sig] = iid
            items.append({"id": iid, "kind": kind, "claim": cl, "cites": cites})
    report: dict[str, Any] = {"status": "ok", "checked": len(seen), "supported": 0, "partial": 0, "removed": 0,
                              "rechecked": 0, "removed_claims": [], "partial_claims": []}
    if not seen:
        return answer, summary, rows, report

    unique = [it for it in items if not it.get("dup")]

    def run(b: list[dict], whole: bool) -> list[dict]:
        out = llm.structured(VERIFY_SYSTEM, verify_prompt(b, by_pmid, whole), tool_name="verify_claims", schema=VERIFY_SCHEMA,
                             max_tokens=150 + 80 * len(b), model=getattr(llm, "extraction_model", None))
        return (out or {}).get("verdicts") or []

    def check(todo: list[dict], whole: bool) -> dict[str, dict]:
        got: dict[str, dict] = {}
        # claims citing the same articles go in the same batch, so their shared passages are sent once
        todo = sorted(todo, key=lambda it: [f"{p}:{_n(sec)}" for p, sec in it["cites"]])
        batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(batches))), thread_name_prefix="verify") as ex:
            futs = [ex.submit(contextvars.copy_context().run, run, b, whole) for b in batches]
            for f in futs:
                for v in f.result():
                    if isinstance(v, dict) and v.get("id"):
                        got[str(v["id"])] = v
        return got

    try:
        with span("citation_check", claims=len(unique)):
            verdicts = check(unique, False)
            # second look before anything is removed: the whole cited article, best-matching passages first
            doubtful = [it for it in unique if (verdicts.get(it["id"]) or {}).get("support") == "no"]
            if doubtful:
                report["rechecked"] = len(doubtful)
                for i, v in check(doubtful, True).items():
                    if v.get("support") in ("yes", "partial"):
                        verdicts[i] = v
    except Exception as exc:
        log.warning("citation check failed, answer kept unchecked: %s", exc)
        report["status"] = "failed"
        return answer, summary, rows, report

    bad_ids = {i for i, v in verdicts.items() if v.get("support") == "no"}
    for it in unique:
        v = verdicts.get(it["id"])
        if not v:
            continue  # no verdict: keep the claim (fail open)
        if v.get("support") == "yes":
            report["supported"] += 1
        elif v.get("support") == "partial":
            report["partial"] += 1
            report["partial_claims"].append({"claim": _CITE_GROUP.sub("", it["claim"]).strip()[:300],
                                             "reason": str(v.get("reason") or "")[:200]})
        else:
            report["removed_claims"].append({"claim": _CITE_GROUP.sub("", it["claim"]).strip()[:300],
                                             "reason": str(v.get("reason") or "")[:200]})
    report["removed"] = len(report["removed_claims"])
    if not bad_ids:
        return answer, summary, rows, report
    bad: dict[str, list[str]] = {"answer": [], "summary": []}
    for it in items:
        if it["id"] in bad_ids:
            bad[it["kind"]].append(it["claim"])
    new_answer, new_summary = _remove_claims(answer, bad["answer"]), _remove_claims(summary, bad["summary"])
    # evidence rows follow the answer: a row goes when its citation was in the answer and no longer is
    before = {(p, _n(s)) for p, s in _cites_in(answer + "\n" + summary)}
    after = {(p, _n(s)) for p, s in _cites_in(new_answer + "\n" + new_summary)}
    rows = [r for r in rows if not ((cs := _cites_in(r.get("citation", ""))) and
                                    all((p, _n(sec)) in before and (p, _n(sec)) not in after for p, sec in cs))]
    return new_answer, new_summary, rows, report
