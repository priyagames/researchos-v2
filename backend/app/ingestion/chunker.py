"""Section-aware chunking (spec §6). Replaces the port's word-count `chunk_sections`.

- Never crosses a block (section) boundary.
- Targets CHUNK_MIN_TOKENS..CHUNK_MAX_TOKENS (default 300-500) with ~12% sentence overlap,
  splitting on sentence boundaries; a single over-long sentence is split on words.
- Tables: one chunk per table (caption + linearised rows); very long tables are split by rows,
  repeating the caption. Figures: one caption chunk.
- `chunk_id = {pmid}:{section}:{index}` with index counted per section kind, so re-ingesting the same
  article produces the same ids and upserts replace rather than duplicate.
- `embed_text` = "[Title] [Section]" header + text; only the embedding sees the header.

Token counts are estimated (about 1.3 tokens per word for biomedical English with a WordPiece/
SentencePiece tokenizer) so chunking needs no model download; the estimate errs slightly high.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .parser import Block, ParsedArticle

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
_ABBREV_END = re.compile(r"\b(e\.g|i\.e|et al|Fig|Figs|vs|approx|ca|no|Ref|Eq)\.$", re.I)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.split()) * 1.3)


def split_sentences(text: str) -> list[str]:
    parts = _SENT.split(text.strip())
    out: list[str] = []
    for p in parts:  # re-join splits after common abbreviations
        if out and _ABBREV_END.search(out[-1]):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return [s for s in out if s.strip()]


@dataclass
class ChunkDraft:
    chunk_id: str
    section: str
    section_title: str
    index: int
    order: int
    text: str
    token_count: int
    embed_text: str


def _pack(sentences: list[str], min_tok: int, max_tok: int, overlap: float) -> list[str]:
    # break over-long sentences into word windows first
    units: list[str] = []
    for s in sentences:
        if estimate_tokens(s) > max_tok:
            words = s.split()
            step = max(1, int(max_tok / 1.3))
            units.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
        else:
            units.append(s)
    chunks: list[list[str]] = []
    buf: list[str] = []
    tok = 0
    for u in units:
        t = estimate_tokens(u)
        if buf and tok + t > max_tok:
            chunks.append(buf)
            keep: list[str] = []
            kt = 0
            for prev in reversed(buf):  # carry ~overlap of the previous chunk, whole sentences
                pt = estimate_tokens(prev)
                if kt + pt > max(1, int(overlap * max_tok)):
                    break
                keep.insert(0, prev)
                kt += pt
            buf, tok = keep, kt
        buf.append(u)
        tok += t
    if buf:
        # fold a too-small tail into the previous chunk when that stays under ~1.2x max
        if chunks and tok < min_tok // 2 and estimate_tokens(" ".join(chunks[-1] + buf)) <= int(max_tok * 1.2):
            chunks[-1] = chunks[-1] + [b for b in buf if b not in chunks[-1]]
        else:
            chunks.append(buf)
    return [" ".join(c) for c in chunks]


def chunk_article(pmid: str, art: ParsedArticle, min_tokens: int = 300, max_tokens: int = 500,
                  overlap: float = 0.12) -> list[ChunkDraft]:
    out: list[ChunkDraft] = []
    per_kind: dict[str, int] = {}
    title = art.title or pmid

    def add(block: Block, text: str):
        idx = per_kind.get(block.kind, 0)
        per_kind[block.kind] = idx + 1
        header = f"[{title}] [{block.title if block.title.lower() != block.kind else block.kind.title()}]"
        out.append(ChunkDraft(chunk_id=f"{pmid}:{block.kind}:{idx}", section=block.kind, section_title=block.title,
                              index=idx, order=len(out), text=text, token_count=estimate_tokens(text),
                              embed_text=f"{header} {text}"))

    for block in art.blocks:
        if block.kind in ("table", "figure"):
            text = block.text.strip()
            if not text:
                continue
            if block.kind == "table" and estimate_tokens(text) > max_tokens * 2:
                lines = text.split("\n")
                caption, rows = lines[0], lines[1:]
                part: list[str] = []
                for r in rows:
                    if part and estimate_tokens(" ".join([caption, *part, r])) > max_tokens:
                        add(block, "\n".join([caption, *part]))
                        part = []
                    part.append(r)
                if part:
                    add(block, "\n".join([caption, *part]))
            else:
                add(block, text)
            continue
        sentences = [s for p in block.paragraphs for s in split_sentences(p)]
        for piece in _pack(sentences, min_tokens, max_tokens, overlap):
            add(block, piece)
    return out
