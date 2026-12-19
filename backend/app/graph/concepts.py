"""Deciding when two entity names are the same concept, without guessing.

Two exact, free rules (no LLM, no embeddings):

1. Same ontology id. Only ids that identify the name precisely count ("merge ids"):
   - RxNorm (drug name lookup) and HGNC (gene symbol lookup) ids;
   - a MeSH id only when the MeSH heading IS the name, ignoring case and plurals ("Estrogen" -> "Estrogens").
     MeSH lookups also accept broader headings ("Heart failure with reduced ejection fraction" -> "Heart Failure"),
     and merging on those would join HFrEF with HFpEF, so they are kept as a reference but never merge.
2. Abbreviations the paper itself defines: "pulmonary arterial hypertension (PAH)" makes PAH in THAT paper the
   long form. The definition never applies to other papers, and gene symbols are never expanded (BMP10 is the
   gene's own name, and PAH is also a gene).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .extractor import norm

_PAREN = re.compile(r"\(([^()]{2,12})\)")


def singular(s: str | None) -> str:
    words = norm(s).split()
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w
                    for w in words)


def merge_ids(name: str | None, xrefs: dict) -> list[str]:
    """The ontology ids that may merge this entity with another one."""
    out = []
    if xrefs.get("rxnorm"):
        out.append(f"RXNORM:{xrefs['rxnorm']}")
    if xrefs.get("hgnc"):
        h = str(xrefs["hgnc"])
        out.append(h if h.startswith("HGNC:") else f"HGNC:{h}")
    mid, label = xrefs.get("mesh_id"), xrefs.get("mesh_label")
    if mid and label and singular(label) and singular(label) == singular(name):
        out.append(f"MESH:{mid}")
    return out


def _long_form(sf: str, before: str) -> str | None:
    """Schwartz & Hearst (2003): match the short form's characters right to left in the preceding text; the first
    character must start a word. Returns the long form or None."""
    s, i = len(sf) - 1, len(before) - 1
    while s >= 0:
        c = sf[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while i >= 0 and (before[i].lower() != c or (s == 0 and i > 0 and before[i - 1].isalnum())):
            i -= 1
        if i < 0:
            return None
        i -= 1
        s -= 1
    start = before.rfind(" ", 0, i + 1) + 1
    lf = before[start:].strip(" ,;:-")
    return lf or None


def find_abbreviations(text: str) -> list[tuple[str, str]]:
    """(short form, long form) pairs defined as "long form (SF)" in a text."""
    out = []
    for m in _PAREN.finditer(text or ""):
        sf = m.group(1).strip()
        if (len(sf.split()) > 2 or not sf[:1].isalnum() or not any(ch.isupper() for ch in sf)
                or not any(ch.isalpha() for ch in sf)):
            continue
        words = text[:m.start()].rstrip().split()
        max_words = min(len(sf) + 5, 2 * len(sf))
        lf = _long_form(sf, " ".join(words[-max_words:]))
        if lf and len(lf) > len(sf) and len(lf.split()) >= 2 and norm(lf) != norm(sf) and "(" not in lf:
            out.append((sf, lf))
    return out


def paper_abbreviations(chunks: list[dict]) -> dict[str, str]:
    """{short form: long form} for one paper; a short form defined two ways keeps its most frequent long form."""
    seen: dict[str, Counter] = defaultdict(Counter)
    first: dict[tuple[str, str], str] = {}
    for c in chunks:
        for sf, lf in find_abbreviations(c.get("text") or ""):
            seen[sf][norm(lf)] += 1
            first.setdefault((sf, norm(lf)), lf)
    return {sf: first[(sf, cnt.most_common(1)[0][0])] for sf, cnt in seen.items()}


def expand_abbreviations(g, defs: dict[str, str], pmid: str) -> int:
    """Rename entities that are an abbreviation the paper defines to the long form (keeping the abbreviation as a
    synonym), and update the relations that name them. Returns how many entities were renamed."""
    by_norm = {norm(sf): lf for sf, lf in defs.items() if norm(sf)}
    renamed: dict[tuple[str, str], str] = {}
    for e in g.entities:
        if e.label == "Gene":
            continue
        lf = by_norm.get(norm(e.name))
        if not lf or norm(lf) == norm(e.name):
            continue
        renamed[(e.label, e.name)] = lf
        e.synonyms = [e.name, *[x for x in e.synonyms if x != e.name]]
        e.merged = [*getattr(e, "merged", []), f"{e.name} | abbreviation defined in PMID {pmid}"]
        e.name = lf
    for r in g.relations:
        if (r.source_label, r.source) in renamed:
            r.source = renamed[(r.source_label, r.source)]
        if (r.target_label, r.target) in renamed:
            r.target = renamed[(r.target_label, r.target)]
    return len(renamed)


class UnionFind:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)
