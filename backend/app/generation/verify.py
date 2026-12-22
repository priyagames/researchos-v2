"""Claim-level accuracy checks, applied to every answer regardless of question.

The citation validator already proves a claim points at a real passage; it does not prove the claim says what
that passage says. These checks close that gap, in the five ways an otherwise well-grounded answer goes wrong:

- scope        a qualifier the source attached (species, cell type, population, dose, subgroup) is dropped or
               widened, e.g. a result measured in smooth muscle cells written as if it covered endothelial cells too
- quantity     a number appears in the claim that is in none of the passages it cites (checked arithmetically, no LLM)
- absence      an absence stated about the world ("no trial exists") rather than about the corpus, which the
               silence of a review cannot support
- selection    a gap or "not covered" entry contradicted by the answer's own evidence rows
- strength     a verb stronger than the design tier of the evidence behind it

Scope is the only one needing a model: each claim is re-read against ITS OWN cited passage, with no other passage
in view, because the neighbouring passage in the answer prompt is exactly what makes an overreach feel reasonable.
Claims that cite the same passages are batched into one call.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from ..core.tracing import span

log = logging.getLogger(__name__)

CITE = re.compile(r"\[PMID:([^\s\]§]+)\s*§?([^\]]*)\]")
NUM = re.compile(r"\d+(?:[.,]\d+)?")
# an absence asserted about the world, which no silence in the corpus can support
WORLD_ABSENCE = re.compile(
    r"\b(?:no|not any|never|none)\b[^.;]{0,60}\b(?:trial|study|studies|data|evidence|report|research)\b"
    r"|\b(?:has|have|had)\s+(?:never|not)\s+been\b"
    r"|\bdoes not (?:exist|currently exist)\b|\bthere (?:is|are) no\b|\bno such\b", re.I)
CORPUS_SCOPED = re.compile(r"retrieved evidence|supplied (?:evidence|passages)|these articles|this corpus"
                           r"|the evidence (?:here|given|provided)|not covered by", re.I)
# verbs that assert a settled causal or clinical effect
STRONG_VERB = re.compile(r"\b(?:causes?|prevents?|cures?|eliminates?|reverses?|abolishes?|demonstrates? that"
                         r"|establishes?|proves?|confirms? that|is effective|are effective|improves? survival)\b", re.I)
# design tiers, weakest first; an answer may use a strong verb only from `observational` upwards
TIER_ORDER = ("unstated", "single_preclinical", "replicated_preclinical", "case_report", "observational",
              "single_arm", "controlled_trial", "meta_analysis")
STRONG_VERB_MIN_TIER = TIER_ORDER.index("observational")

DEFECT_MODES = ("scope", "quantity", "absence", "selection", "strength", "scope_field")
# vocabulary shared by every research question, in any field: it never identifies WHICH subject a phrase is about,
# so a gap and a finding overlapping only here are not about the same thing
GENERIC_TERMS = {
    "about", "additional", "analysis", "assay", "assessment", "associated", "association", "available", "based",
    "beyond", "both", "cases", "cell", "cells", "class", "classes", "clinical", "cohort", "comparison", "control",
    "data", "design", "detail", "details", "direct", "disease", "dose", "dosing", "effect", "effects", "efficacy",
    "endpoint", "endpoints", "evidence", "exact", "experimental", "findings", "function", "further", "human",
    "humans", "impact", "included", "including", "indirect", "level", "levels", "link", "links", "long", "term",
    "margin", "measure", "measured", "mechanism", "mechanisms", "mediated", "model", "models", "molecular",
    "outcome", "outcomes", "overall", "pathway", "pathways", "patient", "patients", "phase", "population",
    "populations", "potential", "preclinical", "primary", "profile", "progression", "quantitative", "randomised",
    "randomized", "related", "relationship", "relative", "report", "reported", "response", "results", "risk",
    "role", "safety", "secondary", "series", "severity", "signalling", "signaling", "significance", "significant",
    "specific", "status", "studied", "studies", "study", "subgroup", "subjects", "target", "targets", "test",
    "testing", "tests", "therapeutic", "therapy", "time", "trial", "trials", "value", "values", "versus", "whether",
    "work", "years",
}


@dataclass
class Claim:
    text: str
    keys: list[tuple[str, str]]  # (pmid, section) pairs cited by this sentence
    where: str = "answer"  # answer | summary
    verdict: str = "unchecked"  # supported | over_scoped | unsupported | unchecked
    missing_qualifier: str = ""
    defects: list[str] = field(default_factory=list)


@dataclass
class VerifyReport:
    claims: list[Claim] = field(default_factory=list)
    defects: dict[str, int] = field(default_factory=dict)  # mode -> count
    defects_per_100_claims: float | None = None
    claim_support_rate: float | None = None  # supported / checked
    unsupported: list[str] = field(default_factory=list)  # claim text, worst first
    rewritten_gaps: list[str] = field(default_factory=list)
    dropped_gaps: list[str] = field(default_factory=list)  # contradicted by the answer's own evidence
    # evidence rows carrying a scope value its own passage does not support: {row, fields, finding}
    ungrounded_scope: list[dict] = field(default_factory=list)
    checked: int = 0
    calls: int = 0

    def as_dict(self) -> dict:
        return {"defects": self.defects, "defects_per_100_claims": self.defects_per_100_claims,
                "claim_support_rate": self.claim_support_rate, "claims_checked": self.checked,
                "verify_calls": self.calls, "unsupported_claims": self.unsupported,
                "dropped_gaps": self.dropped_gaps, "ungrounded_scope": self.ungrounded_scope,
                "flagged_claims": [{"where": c.where, "text": c.text, "verdict": c.verdict,
                                    "missing_qualifier": c.missing_qualifier, "defects": c.defects}
                                   for c in self.claims if c.defects]}


def _sec(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (x or "").lower()).strip()


def _words(x: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", (x or "").lower()) if len(w) > 3}


def split_claims(text: str, where: str = "answer") -> list[Claim]:
    """Cited sentences, one Claim each. Headings, bullets markers and the gaps line carry no claim of their own."""
    out: list[Claim] = []
    for line in (text or "").splitlines():
        line = line.strip().lstrip("-*0123456789. \t")
        if not line or line.startswith("#") or CORPUS_SCOPED.match(line):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", line):
            keys = [(m.group(1), m.group(2).strip()) for m in CITE.finditer(sent)]
            if keys and _words(CITE.sub("", sent)):
                out.append(Claim(text=" ".join(sent.split()), keys=keys, where=where))
    return out


def passages_for(keys: list[tuple[str, str]], chunks: list[dict]) -> list[dict]:
    """The passages a claim cites. Section match mirrors the citation validator; a key without a section takes
    every passage of that article."""
    hits, seen = [], set()
    for pmid, sec in keys:
        ns = _sec(sec)
        for c in chunks:
            if str(c.get("pmid")) != pmid or c.get("chunk_id") in seen:
                continue
            cs, ct = _sec(c.get("section")), _sec(c.get("section_title"))
            if not ns or ns in (cs, ct) or (ct and ns in ct) or (cs and cs in ns):
                seen.add(c.get("chunk_id"))
                hits.append(c)
    return hits


def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".").rstrip("0").rstrip(".") or "0" for n in NUM.findall(text or "")}


def quantity_defects(claim: Claim, passages: list[dict]) -> bool:
    """True when the claim states a number that appears in none of the passages it cites. Deterministic, so it
    catches an invented or mis-transferred figure without spending a model call. Citation keys (PMIDs, section
    numbers) are stripped first, and article years are allowed."""
    body = CITE.sub(" ", claim.text)
    body = re.sub(r"\b(?:19|20)\d{2}\b", " ", body)  # years come from reference metadata, not the passage
    want = _numbers(body)
    if not want:
        return False
    have: set[str] = set()
    for p in passages:
        have |= _numbers(p.get("text", ""))
    return bool(want - have)


def scope_field_defects(row: dict, passages: list[dict]) -> list[str]:
    """Scope fields whose value is in none of the row's own passages.

    Requiring these fields is what stops a finding in one species reading as a general result - and it is also an
    invitation to fill them in from expectation rather than from the article, which would trade one accuracy
    problem for a worse one. So a stated value must be traceable to the passage.

    Only values that CAN be checked without guesswork are checked: `n` and `magnitude` must have their numbers in
    the passage, and `population` must share at least one word with it. `system` and `certainty` are
    classifications rather than quotations (an article says "patients", not "human"; it describes a design without
    naming its tier), so they are left to the scope check. "unstated" is never a defect - it is the honest value.
    """
    if not passages:
        return []
    text = " ".join(p.get("text", "") for p in passages)
    nums, low = _numbers(text), re.sub(r"[^a-z0-9]+", " ", text.lower())
    bad = []
    for f in ("n", "magnitude"):
        v = str(row.get(f) or "unstated")
        if v != "unstated" and (_numbers(v) - nums):
            bad.append(f)
    pop = str(row.get("population") or "unstated")
    if pop != "unstated":
        terms = subject_terms(pop)
        # lenient on purpose: one shared word is enough, so a different wording of the same group ("MCT rats" for
        # "monocrotaline rats") passes and only a value with no footing in the passage is flagged
        if terms and not any(t[:5] in low for t in terms):
            bad.append("population")
    return sorted(bad)


def strength_defect(claim: Claim, tier_by_key: dict[tuple[str, str], str]) -> bool:
    """True when a settled-effect verb rests only on evidence below the observational tier."""
    if not STRONG_VERB.search(CITE.sub("", claim.text)):
        return False
    tiers = [tier_by_key.get((p, _sec(s)), tier_by_key.get((p, ""), "unstated")) for p, s in claim.keys]
    ranks = [TIER_ORDER.index(t) if t in TIER_ORDER else 0 for t in tiers]
    return bool(ranks) and max(ranks) < STRONG_VERB_MIN_TIER


def tier_index(rows: list[dict]) -> dict[tuple[str, str], str]:
    """Highest design tier claimed for each (pmid, section), from the answer's own evidence rows."""
    out: dict[tuple[str, str], str] = {}
    for r in rows or []:
        tier = str(r.get("certainty") or "unstated").strip().lower()
        if tier not in TIER_ORDER:
            tier = "unstated"
        for key in {(str(r.get("pmid")), _sec(r.get("section"))), (str(r.get("pmid")), "")}:
            if TIER_ORDER.index(tier) > TIER_ORDER.index(out.get(key, "unstated")):
                out[key] = tier
    return out


def subject_terms(text: str) -> set[str]:
    """The words of a phrase that name its subject, with the vocabulary every research question shares removed.
    "Sotatercept's molecular target and mechanism" is about sotatercept; "target" and "mechanism" say nothing
    about which subject, so matching on them would drop unrelated gaps."""
    return _words(text) - GENERIC_TERMS


def scope_gaps(gaps: list[str], rows: list[dict]) -> tuple[list[str], list[str]]:
    """Gap entries, split into (kept, dropped). A gap is dropped when the answer's own evidence rows already
    cover its subject: an answer may not list as uncovered something it just reported. Kept gaps are rephrased to
    corpus scope when they are worded as claims about the world."""
    kept, dropped = [], []
    row_words = [_words(r.get("finding", "")) for r in rows or []]
    for g in gaps or []:
        subj = subject_terms(g)
        # dropped only when a single finding covers EVERY subject term of the gap, so a gap that names something
        # broader than the finding ("BMP9 and BMP10 signalling" vs a BMP9 result) survives
        if subj and any(subj <= rw for rw in row_words):
            dropped.append(g)
            continue
        if WORLD_ABSENCE.search(g) and not CORPUS_SCOPED.search(g):
            g = f"Not covered by the retrieved evidence: {g[0].lower() + g[1:] if g else g}"
        kept.append(g)
    return kept, dropped


def absence_defects(text: str) -> list[str]:
    """Sentences in the answer body asserting an absence about the world rather than about the corpus."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            if WORLD_ABSENCE.search(sent) and not CORPUS_SCOPED.search(sent):
                out.append(" ".join(sent.split()))
    return out


VERIFY_SYSTEM = """You check whether a sentence from a scientific answer is supported by the ONE passage it cites.

You see only that passage. Judge the sentence against it alone; do not use outside knowledge, and do not assume
anything the passage does not state.

For each sentence return:
- "supported": everything the sentence asserts is in the passage, with the same scope. Every qualifier the passage
  attaches is either carried over or left out without widening the claim.
- "over_scoped": the substance is in the passage but a qualifier has been dropped or widened - a different or
  broader species, cell type, tissue, patient population, dose, timepoint or subgroup than the passage states; a
  result from one cell type written as if it covered another; a subgroup finding written as an overall finding;
  a direction or magnitude stated more strongly than the passage does.
- "unsupported": the passage does not state this at all.

missing_qualifier: for over_scoped, name the qualifier in a few words (e.g. "passage reports this in PASMCs only").
Empty string otherwise. Be strict about scope and literal about wording: a sentence is over_scoped even when its
claim is plausible, widely known, or true of the field."""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "description": "The sentence number given in the prompt."},
                    "verdict": {"type": "string", "enum": ["supported", "over_scoped", "unsupported"]},
                    "missing_qualifier": {"type": "string"},
                },
                "required": ["id", "verdict", "missing_qualifier"],
            },
        }
    },
    "required": ["checks"],
}


def _verify_prompt(claims: list[tuple[int, Claim]], passages: list[dict]) -> str:
    ev = "\n\n".join(f"[passage {i + 1}] {p.get('section_title') or p.get('section') or ''}\n{p.get('text', '')}"
                     for i, p in enumerate(passages))
    qs = "\n".join(f"{i}. {CITE.sub('', c.text).strip()}" for i, c in claims)
    return f"Passage(s) cited by these sentences:\n\n{ev}\n\nSentences:\n\n{qs}\n\nCheck each sentence now."


def verify_claims(svc, claims: list[Claim], chunks: list[dict], max_calls: int = 12) -> int:
    """Fill in each claim's verdict by re-reading it against its own passages. Claims citing the same passages
    share a call; claims whose passages cannot be found are left unchecked rather than guessed at. Returns the
    number of model calls spent. Work is capped at `max_calls`: the largest groups are checked first, so a long
    answer spends its budget where the most claims ride on it."""
    groups: dict[tuple, list[tuple[int, Claim]]] = {}
    for i, c in enumerate(claims):
        ps = passages_for(c.keys, chunks)
        if not ps:
            continue
        groups.setdefault(tuple(sorted(p["chunk_id"] for p in ps)), []).append((i, c))
    by_size = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:max_calls]
    by_chunk = {c["chunk_id"]: c for c in chunks}
    calls = 0
    for chunk_ids, group in by_size:
        passages = [by_chunk[cid] for cid in chunk_ids if cid in by_chunk]
        try:
            out = svc.llm.structured(VERIFY_SYSTEM, _verify_prompt(group, passages), tool_name="verify_scope_claims",
                                     schema=VERIFY_SCHEMA, max_tokens=1500, model=svc.llm.extraction_model)
            calls += 1
        except Exception as exc:  # a failed check must never fail the answer: leave the claims unchecked
            log.warning("claim verification call failed (%s); those claims stay unchecked", type(exc).__name__)
            continue
        verdicts = {int(c["id"]): c for c in (out.get("checks") or []) if str(c.get("id", "")).lstrip("-").isdigit()}
        for i, claim in group:
            v = verdicts.get(i)
            if not v:
                continue
            claim.verdict = str(v.get("verdict") or "unchecked")
            claim.missing_qualifier = " ".join(str(v.get("missing_qualifier") or "").split())[:200]
            if claim.verdict in ("over_scoped", "unsupported"):
                claim.defects.append("scope")
    return calls


def verify_answer(svc, answer: str, summary: str, chunks: list[dict], rows: list[dict], gaps: list[str],
                  *, use_llm: bool = True, max_calls: int = 12) -> tuple[VerifyReport, list[str]]:
    """Run every check over one answer. Returns (report, gaps to keep). Deterministic checks always run; the
    scope check runs only when `use_llm`."""
    rep = VerifyReport()
    with span("verify", claims=0):
        rep.claims = split_claims(answer, "answer") + split_claims(summary, "summary")
        tiers = tier_index(rows)
        for c in rep.claims:
            ps = passages_for(c.keys, chunks)
            if ps and quantity_defects(c, ps):
                c.defects.append("quantity")
            if strength_defect(c, tiers):
                c.defects.append("strength")
        if use_llm and rep.claims:
            rep.calls = verify_claims(svc, rep.claims, chunks, max_calls=max_calls)
        # a scope value the article does not support is worse than no value: blank it rather than keep it, and
        # report it, so a required field cannot quietly become a fabricated one
        for i, row in enumerate(rows or []):
            bad = scope_field_defects(row, passages_for([(str(row.get("pmid")), row.get("section", ""))], chunks))
            if bad:
                rep.ungrounded_scope.append({"row": i, "fields": bad, "finding": row.get("finding", "")})
                for f in bad:
                    row[f] = "unstated"
        kept, dropped = scope_gaps(gaps, rows)
        rep.rewritten_gaps, rep.dropped_gaps = kept, dropped
        counts = dict.fromkeys(DEFECT_MODES, 0)
        for c in rep.claims:
            for d in c.defects:
                counts[d] = counts.get(d, 0) + 1
        counts["absence"] = len(absence_defects(answer))
        counts["selection"] = len(dropped)
        counts["scope_field"] = sum(len(u["fields"]) for u in rep.ungrounded_scope)
        rep.defects = counts
        rep.checked = sum(1 for c in rep.claims if c.verdict != "unchecked")
        if rep.checked:
            rep.claim_support_rate = round(sum(1 for c in rep.claims if c.verdict == "supported") / rep.checked, 3)
        if rep.claims:
            rep.defects_per_100_claims = round(100 * sum(counts.values()) / len(rep.claims), 1)
        rep.unsupported = [c.text for c in rep.claims if c.verdict == "unsupported"][:10]
    return rep, kept
