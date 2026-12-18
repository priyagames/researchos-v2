"""Load the article list and the evaluation questions from Excel (Addendum A1/A2).

Column names are NOT assumed. Each sheet's header row is detected (the first row in the top 15
that has several text cells), then columns are mapped by matching header text against the
candidate names below. `python -m app.ingestion.excel_loader <file>` prints sheet names,
headers, 5 sample rows and the mapping it would use, so the mapping can be checked first.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

# logical field -> header patterns (lower-case, matched as whole header or prefix)
ARTICLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "article_id": ("article id", "id", "ref", "#"),
    "question_ids": ("question ids", "question id", "questions", "q ids"),
    "title": ("article title", "title", "publication title"),
    "pmid": ("pmid",),
    "pmcid": ("pmcid", "pmc id"),
    "doi": ("doi",),
    "license": ("license", "licence"),
    "xml_validation": ("xml validation",),  # optional: pre-computed full-text check in the catalogue
    "links": ("link", "url", "pubmed url", "pmc full text url", "source result url", "article link"),
}

QUESTION_COLUMNS: dict[str, tuple[str, ...]] = {
    "q_id": ("library q", "question id", "q id", "qid"),
    "number": ("#", "no", "number"),
    "question": ("question", "research question"),
    "category": ("category",),
    "expected_direct": ("expected direct evidence",),
    "expected_indirect": ("expected indirect or contradictory evidence", "expected indirect evidence"),
    "notes": ("notes",),
}

URL_RE = re.compile(r"https?://\S+|doi\.org/\S+|\b10\.\d{4,9}/\S+", re.I)


@dataclass
class SheetTable:
    sheet: str
    header_row: int  # 1-based row number in the workbook
    headers: list[str]
    rows: list[tuple[int, list[Any]]]  # (1-based row number, values)
    mapping: dict[str, list[int]] = field(default_factory=dict)

    def get(self, values: list[Any], key: str) -> Any:
        idx = self.mapping.get(key) or []
        return values[idx[0]] if idx and idx[0] < len(values) else None

    def get_all(self, values: list[Any], key: str) -> list[Any]:
        return [values[i] for i in self.mapping.get(key, []) if i < len(values)]


def _norm(h: Any) -> str:
    return re.sub(r"\s+", " ", str(h or "")).strip().lower()


def read_sheet(path: str | Path, sheet: str) -> SheetTable:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    raw = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    header_idx = 0
    for i, r in enumerate(raw[:15]):
        texts = [c for c in r if isinstance(c, str) and c.strip()]
        if len(texts) >= 3:
            header_idx = i
            break
    headers = [str(c).strip() if c is not None else "" for c in raw[header_idx]] if raw else []
    rows = [(header_idx + 2 + j, r) for j, r in enumerate(raw[header_idx + 1:]) if any(c not in (None, "") for c in r)]
    return SheetTable(sheet=sheet, header_row=header_idx + 1, headers=headers, rows=rows)


def map_columns(table: SheetTable, spec: dict[str, tuple[str, ...]]) -> dict[str, list[int]]:
    used: set[int] = set()
    mapping: dict[str, list[int]] = {}
    normed = [_norm(h) for h in table.headers]
    for key, patterns in spec.items():
        hits: list[int] = []
        for pat in patterns:  # exact matches first, in pattern priority order
            hits += [i for i, h in enumerate(normed) if h == pat and i not in used and i not in hits]
        if key == "links":  # every column whose header mentions a URL/link
            hits += [i for i, h in enumerate(normed) if i not in hits and i not in used
                     and re.search(r"\b(url|link)\b", h) and not re.search(r"pdf|xml|metadata|validation|status", h)]
        elif not hits:
            for pat in patterns:
                hits += [i for i, h in enumerate(normed) if h.startswith(pat) and i not in used and i not in hits]
        if hits:
            mapping[key] = hits if key == "links" else hits[:1]
            used.update(mapping[key] if key != "links" else [])
    table.mapping = mapping
    return mapping


def _score_sheet(table: SheetTable, spec: dict[str, tuple[str, ...]], required: tuple[str, ...]) -> int:
    m = map_columns(table, spec)
    if not all(k in m for k in required):
        return -1
    return len(m) * 1000 + len(table.rows)


def pick_sheet(path: str | Path, spec: dict[str, tuple[str, ...]], required: tuple[str, ...],
               preferred: str = "") -> SheetTable:
    wb = load_workbook(path, read_only=True)
    names = wb.sheetnames
    wb.close()
    if preferred:
        t = read_sheet(path, preferred)
        map_columns(t, spec)
        return t
    best, best_score = None, -1
    for name in names:
        t = read_sheet(path, name)
        s = _score_sheet(t, spec, required)
        if s > best_score:
            best, best_score = t, s
    if best is None or best_score < 0:
        raise ValueError(f"{path}: no sheet has columns for {required}; sheets: {names}")
    map_columns(best, spec)
    return best


@dataclass
class ArticleRow:
    source_row: int
    sheet: str
    article_id: str | None
    title: str | None
    pmid: str | None
    pmcid: str | None
    doi: str | None
    license: str | None
    question_ids: list[str]
    links: list[str]
    xml_validation: str | None = None

    @property
    def source_link(self) -> str | None:
        return self.links[0] if self.links else None


def _s(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    return s or None


def split_ids(v: Any) -> list[str]:
    return [x for x in re.split(r"[,;\s]+", _s(v) or "") if x]


def load_articles(path: str | Path, sheet: str = "") -> tuple[SheetTable, list[ArticleRow]]:
    table = pick_sheet(path, ARTICLE_COLUMNS, required=("links",), preferred=sheet)
    out = []
    for rownum, vals in table.rows:
        links: list[str] = []
        for v in table.get_all(vals, "links"):
            for m in URL_RE.findall(_s(v) or ""):
                if m not in links:
                    links.append(m.rstrip(").,;"))
        out.append(ArticleRow(
            source_row=rownum, sheet=table.sheet, article_id=_s(table.get(vals, "article_id")),
            title=_s(table.get(vals, "title")), pmid=_s(table.get(vals, "pmid")), pmcid=_s(table.get(vals, "pmcid")),
            doi=_s(table.get(vals, "doi")), license=_s(table.get(vals, "license")),
            question_ids=split_ids(table.get(vals, "question_ids")), links=links,
            xml_validation=_s(table.get(vals, "xml_validation"))))
    return table, out


@dataclass
class QuestionRow:
    q_id: str
    question: str
    category: str | None
    expected_direct: str | None
    expected_indirect: str | None
    notes: str | None
    source_row: int


def load_questions(path: str | Path, sheet: str = "") -> tuple[SheetTable, list[QuestionRow]]:
    table = pick_sheet(path, QUESTION_COLUMNS, required=("question",), preferred=sheet)
    out = []
    for rownum, vals in table.rows:
        q = _s(table.get(vals, "question"))
        if not q or len(q) < 10:
            continue
        qid = _s(table.get(vals, "q_id")) or (f"Q{_s(table.get(vals, 'number'))}" if table.get(vals, "number") else f"row{rownum}")
        out.append(QuestionRow(q_id=qid, question=q, category=_s(table.get(vals, "category")),
                               expected_direct=_s(table.get(vals, "expected_direct")),
                               expected_indirect=_s(table.get(vals, "expected_indirect")),
                               notes=_s(table.get(vals, "notes")), source_row=rownum))
    return table, out


def describe_workbook(path: str | Path, samples: int = 5) -> str:
    """Sheet names, headers and sample rows (A1: inspect before mapping)."""
    wb = load_workbook(path, read_only=True)
    names = wb.sheetnames
    wb.close()
    lines = [f"# {Path(path).name}", f"sheets: {names}"]
    for name in names:
        t = read_sheet(path, name)
        lines.append(f"\n## {name} (header row {t.header_row}, {len(t.rows)} data rows)")
        lines.append("headers: " + " | ".join(h for h in t.headers if h))
        for rownum, vals in t.rows[:samples]:
            lines.append(f"  r{rownum}: " + " | ".join(str(v)[:40] for v in vals if v not in (None, "")))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Inspect an Excel workbook and show the column mapping")
    p.add_argument("path")
    p.add_argument("--kind", choices=["articles", "questions"], default="articles")
    a = p.parse_args(argv)
    print(describe_workbook(a.path))
    if a.kind == "articles":
        t, rows = load_articles(a.path)
    else:
        t, rows = load_questions(a.path)
    print(f"\nselected sheet: {t.sheet}; mapping: { {k: [t.headers[i] for i in v] for k, v in t.mapping.items()} }")
    print(f"rows: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
