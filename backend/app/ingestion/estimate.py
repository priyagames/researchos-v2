"""Rough cost of ingesting one PDF, shown next to each upload.

tokens ~ characters / 4. Embedding: every chunk once (+ ~12% overlap + a short header). Graph extraction: windows
of ~3,500 tokens (capped at EXTRACT_MAX_WINDOWS), each sent with a ~1,500-token system prompt (cached after the
first call) and returning ~1,200 output tokens. Real numbers are recorded per call in LangSmith and in the job's
`estimated_cost_usd`; this is only for a heads-up before the job runs.
"""
from __future__ import annotations

import math

from ..core import pricing

SYSTEM_PROMPT_TOKENS = 1500
WINDOW_TOKENS = 3500
OUTPUT_PER_WINDOW = 1200


def pdf_text_chars(data: bytes) -> int:
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        try:
            import fitz
        except ImportError:
            return len(data) // 10  # crude fallback without PyMuPDF
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            return sum(len(p.get_text()) for p in doc)
    except Exception:
        return 0


def estimate_tokens(tokens: int, settings) -> float | None:
    if tokens <= 0:
        return 0.0
    emb = pricing.cost(settings.embed_model, int(tokens * 1.12) + 30 * math.ceil(tokens / 400))
    windows = min(math.ceil(tokens / WINDOW_TOKENS), settings.extract_max_windows)
    ext = pricing.cost(settings.extraction_model, windows * (WINDOW_TOKENS + SYSTEM_PROMPT_TOKENS),
                       windows * OUTPUT_PER_WINDOW)
    if emb is None or ext is None:
        return None
    return round(emb + ext, 4)


def estimate_pdf(data: bytes, settings) -> float | None:
    return estimate_tokens(pdf_text_chars(data) // 4, settings)
