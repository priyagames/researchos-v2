"""Entity, study and relation extraction with Claude (strict JSON schema via tool use).

Ported from researchos_graphrag/extraction.py (itself a port of the upstream CAMEL
KnowledgeGraphAgent + summerize.py), re-targeted at the spec §7 graph model:
- labels Drug, Gene, Condition, Outcome, Biomarker, Population (+ Pathway, see PR notes);
- one Study per experiment the paper reports as its OWN finding, typed human/animal/ex_vivo/in_vitro/
  review/other, with design, species and n;
- every study and relation names the chunk_id it came from and carries an exact quote. Quotes not
  found in that chunk, and relations without a valid chunk_id, are dropped before the graph write.

Chunks are sent in windows (several chunks per call, each tagged with its chunk_id) to keep the
number of Claude calls near 3-6 per article instead of one per chunk.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..core.llm import LLM
from ..core.tracing import span

log = logging.getLogger(__name__)

ENTITY_LABELS = ("Drug", "Gene", "Condition", "Outcome", "Biomarker", "Population", "Pathway", "Procedure")
STUDY_TYPES = ("human", "animal", "ex_vivo", "in_vitro", "review", "other")
# relation type -> allowed (source labels, target labels); "Study" means a study ref
REL_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "TESTS": (("Study",), ("Drug", "Procedure")),
    "STUDIES": (("Study",), ("Condition",)),
    "IN": (("Study",), ("Population",)),
    "MEASURES": (("Study",), ("Outcome", "Biomarker")),
    "AFFECTS": (("Drug", "Procedure", "Gene", "Pathway"), ("Outcome", "Biomarker", "Condition")),
    "ASSOCIATED_WITH": (("Gene", "Biomarker"), ("Condition", "Outcome")),
    "REGULATES": (("Drug", "Gene", "Pathway"), ("Gene", "Pathway", "Biomarker")),
    "PARTICIPATES_IN": (("Gene",), ("Pathway",)),
}
EXTRACT_SECTIONS = {"abstract", "methods", "results", "table", "figure", "discussion", "conclusion"}

SYSTEM = """You build a cardiovascular research knowledge graph from one scientific article.
The passages are tagged with chunk ids like <chunk id="12345:results:0">. Extract only what the passages state.

studies: each distinct study or experiment that THIS article reports as its own work (not work it cites).
  ref: "S1", "S2", ... ; type: human | animal | ex_vivo | in_vitro | review | other.
  Assign type from the experiment itself, never from the citing publication type. A review relaying mouse work
  has no mouse study as a study it performed, and must not label the relayed result review; it is not a study
  performed by this article. Study type review is only for this review/meta-analysis's own synthesis or analysis.
  Animal, ex vivo and in vitro experiments are direct evidence: always record them. A review or meta-analysis
  is one study of type review. design: e.g. "randomised controlled trial", "cohort", "GWAS",
  "knockout mouse, TAC model", "iPSC-derived cardiomyocytes". species, n (integer sample size if stated),
  population (short description).
entities: specific concepts with label Drug | Gene | Condition | Outcome | Biomarker | Population | Pathway |
  Procedure. Drug = a drug, compound, hormone or biologic given or studied as an agent. Procedure = an
  intervention or test that is not a substance: surgery, device or catheter procedure, denervation, exercise
  training, imaging or a diagnostic/functional test (e.g. "pulmonary artery denervation", "right heart
  catheterisation", "cardiopulmonary exercise testing"). Biomarker = a measured molecule or physiological value.
  Use the full canonical name in `name` (genes/proteins: official gene symbol, e.g. "BMPR2", "TGFB1") and put
  abbreviations and other names in `synonyms`. No generic words ("patients", "treatment", "levels").
relations (source -> target), allowed types:
  TESTS (study ref -> Drug|Procedure), STUDIES (study ref -> Condition), IN (study ref -> Population),
  MEASURES (study ref -> Outcome|Biomarker), AFFECTS (Drug|Procedure|Gene|Pathway -> Outcome|Biomarker|Condition),
  ASSOCIATED_WITH (Gene|Biomarker -> Condition|Outcome), REGULATES (Drug|Gene|Pathway -> Gene|Pathway|Biomarker),
  PARTICIPATES_IN (Gene -> Pathway).
  For entity relations give the study ref that produced the finding, direction (increase/decrease/no_change/
  mixed/not_stated), effect_size and p_value as written, and confidence 0-1.
Every study and relation must give chunk_id (the passage it came from) and evidence: an exact quote of at
most 30 words copied from that passage. If nothing qualifies, return empty lists."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "studies": {"type": "array", "items": {"type": "object", "properties": {
            "ref": {"type": "string"}, "type": {"type": "string", "enum": list(STUDY_TYPES)},
            "design": {"type": "string"}, "species": {"type": "string"}, "n": {"type": "integer"},
            "population": {"type": "string"}, "chunk_id": {"type": "string"}, "evidence": {"type": "string"}},
            "required": ["ref", "type", "chunk_id", "evidence"]}},
        "entities": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "label": {"type": "string", "enum": list(ENTITY_LABELS)},
            "synonyms": {"type": "array", "items": {"type": "string"}}},
            "required": ["name", "label"]}},
        "relations": {"type": "array", "items": {"type": "object", "properties": {
            "type": {"type": "string", "enum": list(REL_RULES)},
            "source": {"type": "string"}, "target": {"type": "string"}, "study_ref": {"type": "string"},
            "direction": {"type": "string", "enum": ["increase", "decrease", "no_change", "mixed", "not_stated"]},
            "effect_size": {"type": "string"}, "p_value": {"type": "string"},
            "confidence": {"type": "number"}, "chunk_id": {"type": "string"}, "evidence": {"type": "string"}},
            "required": ["type", "source", "target", "chunk_id", "evidence"]}},
    },
    "required": ["studies", "entities", "relations"],
}


# Greek letters carry the meaning in names like TGF-beta vs TGF-alpha and IL-1beta vs IL-1alpha. Stripping them
# as punctuation would merge those into one entity, so they are spelled out before the rest is normalised.
GREEK = str.maketrans({
    "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta", "\u03b5": "epsilon",
    "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta", "\u03b9": "iota", "\u03ba": "kappa",
    "\u03bb": "lambda", "\u03bc": "mu", "\u00b5": "mu", "\u03bd": "nu", "\u03be": "xi", "\u03bf": "omicron",
    "\u03c0": "pi", "\u03c1": "rho", "\u03c3": "sigma", "\u03c2": "sigma", "\u03c4": "tau",
    "\u03c5": "upsilon", "\u03c6": "phi", "\u03c7": "chi", "\u03c8": "psi", "\u03c9": "omega",
})


def norm(s: str | None) -> str:
    """Lower-case, spell out Greek letters, reduce everything else to single spaces.

    An empty result means the name carries no identity of its own: callers must not build a shared id from it,
    or every such entity would merge into one node.
    """
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower().translate(GREEK)).strip()


def quote_ok(quote: str | None, text: str) -> bool:
    q, t = norm(quote), norm(text)
    if not q:
        return False
    if q in t:
        return True
    qt, tset = q.split(), set(t.split())
    return len(qt) >= 4 and sum(w in tset for w in qt) / len(qt) >= 0.85


@dataclass
class EntityX:
    name: str
    label: str
    synonyms: list[str] = field(default_factory=list)
    id: str | None = None
    xrefs: dict[str, str] = field(default_factory=dict)
    merged: list[str] = field(default_factory=list)  # audit: names folded into this entity and why


@dataclass
class StudyX:
    study_id: str
    type: str
    design: str | None
    species: str | None
    n: int | None
    population: str | None
    chunk_ids: list[str]
    evidence: str


@dataclass
class RelationX:
    type: str
    source: str  # entity name or study_id
    target: str
    source_label: str
    target_label: str
    chunk_id: str
    evidence: str
    study_id: str | None = None
    direction: str | None = None
    effect_size: str | None = None
    p_value: str | None = None
    confidence: float = 0.7


@dataclass
class ArticleGraph:
    pmid: str
    studies: list[StudyX] = field(default_factory=list)
    entities: list[EntityX] = field(default_factory=list)
    relations: list[RelationX] = field(default_factory=list)
    dropped: int = 0


# Order in which sections are sent to Claude. When a long article hits the window cap, the end of this list is
# what gets left out, so results and tables (effect sizes, n) come first and discussion last.
SECTION_PRIORITY = ["abstract", "results", "table", "figure", "conclusion", "methods", "discussion", "body", "introduction"]


def windows(chunks: list[dict], max_tokens: int = 3500, article_types: list[str] | None = None) -> list[list[dict]]:
    # "body" = headings that fit no canonical section (book chapters, some journals): always sent, at low priority.
    # Introductions mostly restate other work, so they are sent only for reviews.
    sections = EXTRACT_SECTIONS | {"body"} | ({"introduction"} if "review" in (article_types or []) else set())
    rank = {s: i for i, s in enumerate(SECTION_PRIORITY)}
    eligible = [c for c in chunks if c["section"] in sections]
    eligible.sort(key=lambda c: (rank.get(c["section"], len(rank)), c.get("order", 0)))  # stable within a section
    out, cur, tok = [], [], 0
    for c in eligible:
        t = c.get("token_count") or len(c["text"].split())
        if cur and tok + t > max_tokens:
            out.append(cur)
            cur, tok = [], 0
        cur.append(c)
        tok += t
    if cur:
        out.append(cur)
    return out


def extract_article(llm: LLM, pmid: str, title: str, chunks: list[dict], article_types: list[str],
                    max_windows: int = 8, parallel: int = 4) -> ArticleGraph:
    """The model calls for the windows run `parallel` at a time; their results are merged strictly in window
    order, so the graph (entity merging, study numbering, dropped items) is the same as calling them one by one."""
    g = ArticleGraph(pmid=pmid)
    entities: dict[str, EntityX] = {}  # norm name/synonym -> entity
    wins = windows(chunks, article_types=article_types)
    if len(wins) > max_windows:  # windows are in SECTION_PRIORITY order, so the least useful sections are dropped
        log.info("%s: %d extraction windows, capped at %d (dropped: lowest-priority sections)", pmid, len(wins), max_windows)
        wins = wins[:max_windows]
    def call(wi: int, win: list[dict]) -> dict:
        body = "\n\n".join(f'<chunk id="{c["chunk_id"]}" section="{c["section_title"]}">\n{c["text"]}\n</chunk>' for c in win)
        with span("extract", pmid=pmid, window=wi, chunks=len(win)):
            return llm.structured(SYSTEM, f"Article PMID {pmid}: {title}\n\n{body}", tool_name="record_graph",
                                  schema=SCHEMA, max_tokens=6000)

    if parallel > 1 and len(wins) > 1:
        import contextvars
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(parallel, len(wins)), thread_name_prefix="extract") as ex:
            futs = [ex.submit(contextvars.copy_context().run, call, wi, win) for wi, win in enumerate(wins)]
            raws = [f.result() for f in futs]  # in window order; the first failure is raised, as before
    else:
        raws = [call(wi, win) for wi, win in enumerate(wins)]
    study_n = 0
    for win, raw in zip(wins, raws, strict=True):
        by_id = {c["chunk_id"]: c for c in win}
        local_entities: dict[str, EntityX] = {}
        for e in raw.get("entities", []):
            name = (e.get("name") or "").strip()
            if len(name) < 2 or e.get("label") not in ENTITY_LABELS or not norm(name):
                continue  # a name that normalises to nothing (a bare symbol) cannot identify an entity
            keys = [norm(name)] + [norm(x) for x in e.get("synonyms") or [] if x]
            hit = next((entities[k] for k in keys if k in entities and entities[k].label == e["label"]), None)
            if hit is None:
                hit = EntityX(name=name, label=e["label"])
                g.entities.append(hit)
            for syn in [name, *(e.get("synonyms") or [])]:
                if syn and norm(syn) != norm(hit.name) and syn not in hit.synonyms:
                    hit.synonyms.append(syn)
            for k in keys:
                entities.setdefault(k, hit)
                local_entities[k] = hit
        refs: dict[str, StudyX] = {}
        for s in raw.get("studies", []):
            cid = s.get("chunk_id")
            if cid not in by_id or not quote_ok(s.get("evidence"), by_id[cid]["text"]):
                g.dropped += 1
                continue
            study_n += 1
            st = StudyX(study_id=f"{pmid}:S{study_n}", type=s.get("type", "other"), design=s.get("design"),
                        species=s.get("species"), n=s.get("n"), population=s.get("population"),
                        chunk_ids=[cid], evidence=s["evidence"])
            refs[s["ref"]] = st
            g.studies.append(st)
        for r in raw.get("relations", []):
            rtype, cid = r.get("type"), r.get("chunk_id")
            if rtype not in REL_RULES or cid not in by_id or not quote_ok(r.get("evidence"), by_id[cid]["text"]):
                g.dropped += 1
                continue
            allowed_src, allowed_tgt = REL_RULES[rtype]
            if allowed_src == ("Study",):
                st = refs.get(r.get("source"))
                tgt = local_entities.get(norm(r.get("target")))
                if st is None or tgt is None or tgt.label not in allowed_tgt:
                    g.dropped += 1
                    continue
                if cid not in st.chunk_ids:
                    st.chunk_ids.append(cid)
                g.relations.append(RelationX(rtype, st.study_id, tgt.name, "Study", tgt.label, cid, r["evidence"],
                                             study_id=st.study_id, confidence=float(r.get("confidence") or 0.8)))
                continue
            src, tgt = local_entities.get(norm(r.get("source"))), local_entities.get(norm(r.get("target")))
            if src is None or tgt is None or src is tgt or src.label not in allowed_src or tgt.label not in allowed_tgt:
                g.dropped += 1
                continue
            st = refs.get(r.get("study_ref") or "")
            g.relations.append(RelationX(rtype, src.name, tgt.name, src.label, tgt.label, cid, r["evidence"],
                                         study_id=st.study_id if st else None, direction=r.get("direction"),
                                         effect_size=r.get("effect_size"), p_value=r.get("p_value"),
                                         confidence=float(r.get("confidence") or 0.7)))
    if g.dropped:
        log.info("%s: dropped %d items without a verifiable chunk quote", pmid, g.dropped)
    return g
