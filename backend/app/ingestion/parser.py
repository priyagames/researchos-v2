"""JATS XML -> sections, paragraphs, tables and figure captions.

Extends the Medical-Graph-RAG port's `parse_jats` (researchos_graphrag/sources/europepmc.py):
- top-level <sec> titles are mapped to canonical kinds (introduction, methods, results, discussion,
  conclusion; `body` when a heading fits none of them, e.g. the topical headings of a review);
- subsection headings are kept inline so chunks still say which subsection they came from;
- tables become one block each (caption + linearised rows) and figures a caption block;
- table and figure text is not duplicated into the surrounding paragraphs;
- front matter supplies title, abstract, journal, year, authors and identifiers.
XML is parsed with defusedxml (no external entities).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from defusedxml import ElementTree as ET

SECTION_KINDS = ("abstract", "introduction", "methods", "results", "discussion", "conclusion", "table", "figure", "body")

SKIP_TITLES = re.compile(r"^(references?|acknowledg|funding|author.?s?.? contributions?|conflicts? of interest|"
                         r"competing interests?|data availability|supplementary|declaration|ethics (approval|statement)|"
                         r"abbreviations|consent for publication|availability of data)", re.I)

KIND_PATTERNS = [
    ("introduction", re.compile(r"^(introduction|background|rationale|overview)", re.I)),
    ("methods", re.compile(r"(method|materials|experimental (design|procedures?|section)|study design|patients and|"
                           r"participants|statistical analysis|animals?\b|protocol)", re.I)),
    ("results", re.compile(r"^(results?|findings)", re.I)),
    ("discussion", re.compile(r"^(discussion|limitations?|comment)", re.I)),
    ("conclusion", re.compile(r"^(conclusions?|summary|concluding|perspectives?|future directions?)", re.I)),
]


def section_kind(title: str) -> str:
    t = (title or "").strip().strip(".:").lower()
    t = re.sub(r"^\d+(\.\d+)*\.?\s*", "", t)
    if t.startswith("results and discussion"):
        return "results"
    for kind, pat in KIND_PATTERNS:
        if pat.search(t):
            return kind
    return "body"


@dataclass
class Block:
    kind: str  # one of SECTION_KINDS
    title: str
    paragraphs: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


@dataclass
class ParsedArticle:
    title: str = ""
    abstract: str = ""
    journal: str | None = None
    year: int | None = None
    authors: list[str] = field(default_factory=list)
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    keywords: list[str] = field(default_factory=list)
    article_type: str | None = None
    blocks: list[Block] = field(default_factory=list)

    @property
    def has_body(self) -> bool:
        return any(b.kind not in ("abstract",) for b in self.blocks)


def _text(el) -> str:
    return " ".join(" ".join(el.itertext()).split()) if el is not None else ""


def _local(tag) -> str:
    return tag.split("}", 1)[-1] if isinstance(tag, str) else ""


def _paragraphs(sec, prefix: str = "") -> list[str]:
    """Paragraph text in document order, with subsection headings, skipping tables/figures/formulas."""
    out: list[str] = []
    for child in sec:
        tag = _local(child.tag)
        if tag == "p":
            # drop nested table/figure wrappers that some publishers put inside <p>
            parts = [child.text or ""]
            for sub in child:
                if _local(sub.tag) not in ("table-wrap", "fig", "disp-formula", "table-wrap-group"):
                    parts.append(" ".join(sub.itertext()))
                parts.append(sub.tail or "")
            txt = " ".join("".join(parts).split())
            if txt:
                out.append(txt)
        elif tag == "sec":
            title = _text(child.find("title"))
            if title and SKIP_TITLES.match(title):
                continue
            if title:
                out.append(f"{title}.")
            out.extend(_paragraphs(child))
        elif tag in ("list",):
            items = [_text(li) for li in child if _local(li.tag) == "list-item"]
            if items:
                out.append("; ".join(items))
    return out


def _linearise_table(tw) -> str:
    label = _text(tw.find("label"))
    caption = _text(tw.find("caption"))
    rows = []
    table = tw.find(".//table")
    headers: list[str] = []
    if table is not None:
        thead = table.find(".//thead")
        head_rows = thead.findall(".//tr") if thead is not None else []
        if head_rows:
            headers = [_text(c) for c in head_rows[-1] if _local(c.tag) in ("th", "td")]
        body_rows = [r for r in table.findall(".//tr") if not any(r is h for h in head_rows)]
        for tr in body_rows:
            cells = [_text(c) for c in tr if _local(c.tag) in ("th", "td")]
            if not any(cells):
                continue
            if headers and len(headers) == len(cells):
                rows.append("; ".join(f"{h}: {v}" for h, v in zip(headers, cells, strict=True) if v))
            else:
                rows.append(" | ".join(c for c in cells if c))
    foot = _text(tw.find("table-wrap-foot"))
    head = " ".join(x for x in (label, caption) if x)
    return "\n".join(x for x in [head, *rows, foot] if x)


def parse_jats(xml: str | bytes) -> ParsedArticle:
    root = ET.fromstring(xml)
    art = ParsedArticle(article_type=root.get("article-type"))
    meta = root.find(".//front/article-meta")
    if meta is not None:
        art.title = _text(meta.find(".//title-group/article-title"))
        for aid in meta.findall("article-id"):
            kind = aid.get("pub-id-type")
            val = (aid.text or "").strip()
            if kind == "pmid":
                art.pmid = val
            elif kind in ("pmc", "pmcid"):
                art.pmcid = val if val.upper().startswith("PMC") else f"PMC{val}"
            elif kind == "doi":
                art.doi = val.lower()
        for c in meta.findall(".//contrib-group/contrib[@contrib-type='author']"):
            sn, gn = _text(c.find(".//surname")), _text(c.find(".//given-names"))
            if sn:
                art.authors.append(f"{sn} {gn}".strip())
        for pd in meta.findall("pub-date"):
            y = (pd.findtext("year") or "").strip()
            if y.isdigit():
                art.year = int(y) if art.year is None else min(art.year, int(y))
        art.keywords = [_text(k) for k in meta.findall(".//kwd")]
        abstracts = [a for a in meta.findall("abstract") if a.get("abstract-type") not in ("graphical", "teaser", "toc")]
        if abstracts:
            paras = _paragraphs(abstracts[0]) or [_text(abstracts[0])]
            art.abstract = " ".join(paras)
            art.blocks.append(Block("abstract", "Abstract", paras))
    jm = root.find(".//front/journal-meta")
    if jm is not None:
        art.journal = _text(jm.find(".//journal-title")) or None

    body = root.find(".//body")
    if body is not None:
        loose: list[str] = []
        for child in body:
            tag = _local(child.tag)
            if tag == "sec":
                title = _text(child.find("title")) or "Body"
                if SKIP_TITLES.match(title):
                    continue
                paras = _paragraphs(child)
                if paras:
                    art.blocks.append(Block(section_kind(title), title, paras))
            elif tag == "p":
                t = _text(child)
                if t:
                    loose.append(t)
        if loose:
            art.blocks.insert(1 if art.abstract else 0, Block("body", "Body", loose))
    # tables and figures anywhere in the article (body or floats-group)
    for tw in root.iter():
        tag = _local(tw.tag)
        if tag == "table-wrap":
            t = _linearise_table(tw)
            if t:
                art.blocks.append(Block("table", _text(tw.find("label")) or "Table", [t]))
        elif tag == "fig":
            cap = " ".join(x for x in (_text(tw.find("label")), _text(tw.find("caption"))) if x)
            if cap:
                art.blocks.append(Block("figure", _text(tw.find("label")) or "Figure", [cap]))
    return art


def abstract_only_article(title: str, abstract: str, **meta) -> ParsedArticle:
    art = ParsedArticle(title=title, abstract=abstract, **meta)
    if abstract:
        art.blocks.append(Block("abstract", "Abstract", [abstract]))
    return art
