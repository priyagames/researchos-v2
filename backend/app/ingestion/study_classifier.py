"""Study-type labels: human / animal / ex_vivo / in_vitro / review / other.

Every study type is DIRECT evidence and is kept; the label only groups evidence in answers.
This is a transparent keyword classifier over methods, abstract, publication types and MeSH, used
for chunk filters and the article-level `study_types` list. The graph extractor (Claude) records
per-study design, species and n, which is the authoritative study record in Neo4j.
"""
from __future__ import annotations

import re

from .parser import ParsedArticle

STUDY_TYPES = ("human", "animal", "ex_vivo", "in_vitro", "review", "other")

PATTERNS: dict[str, re.Pattern] = {
    "ex_vivo": re.compile(r"\bex[- ]vivo\b|langendorff|isolated (perfused )?(rat |mouse |human )?hearts?|"
                          r"explant(ed|s)?\b|organ bath|wire myograph|tissue slices?|(myocardial|cardiac) slices?|"
                          r"isolated (aortic|arterial|vessel) rings?|primary (human |animal |mouse |rat )?(cells?|tissue|fibroblasts|cardiomyocytes|smooth muscle cells)|"
                          r"PASMCs? (from|isolated)|tissue explant", re.I),
    "in_vitro": re.compile(r"\bin[- ]vitro\b|cell cultures?|cultured (cells|cardiomyocytes|fibroblasts|endothelial)|"
                           r"\bcell lines?\b|\bhuvecs?\b|\bipsc|induced pluripotent|h9c2|hl-1 cells|transfect(ed|ion)|"
                           r"sirna[- ]?(mediated)?|knockdown|overexpress(?:ion|ed)?|primary (cardiac )?(fibroblasts|cardiomyocytes|endothelial cells)", re.I),
    "animal": re.compile(r"\b(mice|mouse|murine|rats?|rodents?|rabbits?|pigs?|porcine|swine|sheep|ovine|canine|dogs?|"
                         r"zebrafish|primates?|macaques?|knockout|transgenic|c57bl|sprague[- ]dawley|wistar|apoe-/-|"
                         r"ldlr-/-|transverse aortic constriction|\btac\b|coronary (artery )?ligation|in vivo)\b", re.I),
    "human": re.compile(r"\b(patients?|participants?|subjects|volunteers|cohort|randomi[sz]ed|clinical trial|"
                        r"case[- ]control|cross-sectional|registry|enrolled|men and women|individuals|biobank|"
                        r"genome-wide association|mendelian randomi[sz]ation|autopsy|biopsies|mutation frequenc(?:y|ies)|"
                        r"penetrance|meta[- ]analysis of \d+ (?:patient|participant)|1550[- ]patient)\b", re.I),
    "review": re.compile(r"\b(systematic review|meta-analys[ie]s|narrative review|this review|we review|"
                         r"in this review|scoping review|state[- ]of[- ]the[- ]art review)\b", re.I),
}

REVIEW_PUBTYPES = re.compile(r"review|meta-analysis", re.I)
PRIORITY = ("ex_vivo", "in_vitro", "animal", "human")  # most specific first for a single chunk label


def detect(text: str, min_hits: int = 1) -> list[str]:
    found = []
    for t in ("human", "animal", "ex_vivo", "in_vitro"):
        if len(PATTERNS[t].findall(text or "")) >= min_hits:
            found.append(t)
    return found


def classify_article(art: ParsedArticle, pub_types: list[str] | None = None, mesh: list[str] | None = None) -> list[str]:
    pub_types, mesh = pub_types or [], mesh or []
    methods = " ".join(b.text for b in art.blocks if b.kind == "methods")
    focus = " ".join([art.abstract, methods])
    types: list[str] = []
    is_review = (any(REVIEW_PUBTYPES.search(p) for p in pub_types) or (art.article_type or "").startswith("review")
                 or bool(PATTERNS["review"].search(art.abstract or "")))
    if is_review:
        types.append("review")
    # in primary research, require 2+ hits in abstract+methods to avoid labelling from a passing mention
    for t in detect(focus, min_hits=1 if methods else 2):
        if t not in types:
            types.append(t)
    mesh_l = " ".join(mesh).lower()
    if "humans" in mesh_l and "human" not in types and not is_review:
        types.append("human")
    if "animals" in mesh_l and "animal" not in types and not is_review:
        types.append("animal")
    return types or ["other"]


def classify_chunk(text: str, section: str, article_types: list[str]) -> str:
    hits = detect(text)
    candidates = [t for t in PRIORITY if t in hits]
    if candidates:
        return candidates[0]
    primary = [t for t in article_types if t != "other"]
    if len(primary) == 1:
        return primary[0]
    if "review" in primary:
        return "review"
    return "other"
