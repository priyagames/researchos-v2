"""User-supplied PDFs (data/input/pdfs/<PMID>.pdf) for articles without open-access XML (Addendum A3).

Uses PyMuPDF (optional dependency: pip install ".[pdf]"). Headings are detected by line text
(Introduction, Methods, Results ...), giving the same Block structure as the JATS parser so the
same section-aware chunker applies. Only PDFs the user supplies are read; nothing is downloaded.
"""
from __future__ import annotations

import re
from pathlib import Path

from .parser import SKIP_TITLES, Block, ParsedArticle, section_kind

HEADING = re.compile(r"^\s*(\d+(\.\d+)*\.?\s*)?(abstract|introduction|background|materials and methods|methods|"
                     r"experimental procedures|results|results and discussion|discussion|conclusions?|limitations|"
                     r"references|acknowledg(e)?ments?|funding)\s*$", re.I)


def parse_pdf(path: str | Path, title: str = "") -> ParsedArticle:
    try:
        import pymupdf as fitz  # PyMuPDF (pip install ".[pdf]")
    except ImportError:  # older PyMuPDF
        import fitz

    lines: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            lines.extend(page.get_text("text").splitlines())
    art = ParsedArticle(title=title)
    current = Block("body", "Body")
    para: list[str] = []

    def end_para():
        if para:
            current.paragraphs.append(" ".join(para))
            para.clear()

    skipping = False
    for raw in lines:
        line = raw.strip()
        if HEADING.match(line):
            end_para()
            if current.paragraphs and not skipping:
                art.blocks.append(current)
            name = HEADING.match(line).group(3)
            skipping = bool(SKIP_TITLES.match(name))
            kind = "abstract" if name.lower() == "abstract" else section_kind(name)
            current = Block(kind, name.title())
            continue
        if skipping:
            continue
        if not line:
            end_para()
        else:
            para.append(line[:-1] if line.endswith("-") else line)
    end_para()
    if current.paragraphs and not skipping:
        art.blocks.append(current)
    ab = next((b for b in art.blocks if b.kind == "abstract"), None)
    art.abstract = ab.text if ab else ""
    return art
