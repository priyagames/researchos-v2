"""Full-text availability check, run BEFORE ingestion (Addendum A3).

    python -m app.ingestion.corpus_check --excel data/input/articles.xlsx            # live (Europe PMC + NCBI)
    python -m app.ingestion.corpus_check --excel data/input/articles.xlsx --offline  # no network

Per article: pmid, pmcid, doi, title, is_open_access, full_text_source, status, where
status is full_text_ok | abstract_only | unresolved | duplicate. Full text means Europe PMC
`fullTextXML` (or a user-supplied PDF at data/input/pdfs/<PMID>.pdf).

--offline makes no network calls. It resolves identifiers from the links and identifier columns
and, where the catalogue carries its own XML check, predicts full-text status from it. Offline
results are labelled `check_mode=offline` and must be confirmed with a live run.
Writes data/reports/corpus_check.xlsx and corpus_check.md.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .excel_loader import ArticleRow, load_articles
from .id_resolver import IdResolver, ServiceUnavailable, ids_from_row

log = logging.getLogger(__name__)

STATUSES = ("full_text_ok", "abstract_only", "unresolved", "duplicate", "check_failed")


@dataclass
class CorpusEntry:
    source_row: int
    article_id: str | None
    title: str | None
    pmid: str | None
    pmcid: str | None
    doi: str | None
    is_open_access: bool | None
    full_text_source: str  # europepmc | user_pdf | none
    status: str
    license: str | None
    question_ids: list[str]
    source_link: str | None
    check_mode: str
    duplicate_of_row: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def key(self) -> str | None:
        return self.pmid or self.pmcid or (f"doi:{self.doi}" if self.doi else None)


def _norm_title(t: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def _epmc_has_fulltext(rec: dict | None) -> bool:
    """Europe PMC's search record says whether open-access full text is held (no XML download needed)."""
    if not rec:
        return False
    ft_ids = (rec.get("fullTextIdList") or {}).get("fullTextId") or []
    return rec.get("isOpenAccess") == "Y" and (rec.get("inEPMC") == "Y" or any(str(x).startswith("PMC") for x in ft_ids))


def check_rows(rows: list[ArticleRow], resolver: IdResolver | None, pdf_dir: Path,
               license_allowlist: list[str] | None = None, verify_xml: bool = False) -> list[CorpusEntry]:
    mode = "live" if resolver else "offline"
    out: list[CorpusEntry] = []
    seen: dict[str, CorpusEntry] = {}
    consecutive_outages, breaker_open = 0, False
    for i, row in enumerate(rows, 1):
        if resolver and (i == 1 or i % 25 == 0 or i == len(rows)):
            log.info("corpus check %d/%d (outages in a row: %d)", i, len(rows), consecutive_outages)
        ids = ids_from_row(row.pmid, row.pmcid, row.doi, row.links)
        notes: list[str] = []
        rec = None
        failed = False
        if resolver and breaker_open:
            failed = True
            notes.append("skipped: Europe PMC was down for 10 rows in a row; rerun the check later")
        elif resolver:
            try:
                ids, rec = resolver.fill(ids)
            except ServiceUnavailable as exc:
                failed = True
                notes.append(f"Europe PMC unavailable, rerun the check: {exc}")
            except Exception as exc:  # a network error on one row must not stop the report
                failed = True
                notes.append(f"lookup error, rerun the check: {type(exc).__name__}")
            consecutive_outages = consecutive_outages + 1 if failed else 0
            if consecutive_outages >= 10 and not breaker_open:
                breaker_open = True
                log.warning("Europe PMC failed for 10 rows in a row: marking the remaining rows check_failed")
        if ids.via:
            notes.append("filled " + ", ".join(ids.via))
        title = row.title or (rec or {}).get("title")
        e = CorpusEntry(source_row=row.source_row, article_id=row.article_id, title=title, pmid=ids.pmid,
                        pmcid=ids.pmcid, doi=ids.doi, is_open_access=None, full_text_source="none",
                        status="unresolved", license=row.license or (rec or {}).get("license"),
                        question_ids=row.question_ids, source_link=row.source_link, check_mode=mode, notes=notes)

        dup_keys = [k for k in (ids.pmid, ids.pmcid, f"doi:{ids.doi}" if ids.doi else None,
                                f"title:{_norm_title(title)}" if _norm_title(title) else None) if k]
        first = next((seen[k] for k in dup_keys if k in seen), None)
        if first is not None:
            e.status, e.duplicate_of_row = "duplicate", first.source_row
            first.question_ids = sorted(set(first.question_ids) | set(e.question_ids))
            out.append(e)
            continue
        for k in dup_keys:
            seen.setdefault(k, e)

        if not (ids.pmid or ids.pmcid or ids.doi):
            e.notes.append("no PMID/PMCID/DOI in row or links")
        elif failed:
            e.status = "check_failed"
        elif resolver:
            e.is_open_access = bool(rec and rec.get("isOpenAccess") == "Y")
            if not ids.pmid and not rec:
                e.notes.append("not found in Europe PMC")
            elif ids.pmcid and e.is_open_access and (_xml_ok(resolver, ids.pmcid, e) if verify_xml
                                                      else _epmc_has_fulltext(rec)):
                e.status, e.full_text_source = "full_text_ok", "europepmc"
            elif e.status == "check_failed":
                pass
            else:
                e.status = "abstract_only"
                e.notes.append("no Europe PMC open-access full text" if ids.pmcid else "no PMCID")
        else:  # offline prediction from the catalogue's own validation column
            xml_ok = bool(row.xml_validation and "confirmed" in row.xml_validation.lower())
            e.is_open_access = True if xml_ok else None
            if ids.pmcid and xml_ok:
                e.status, e.full_text_source = "full_text_ok", "europepmc"
                e.notes.append("predicted: catalogue XML check passed; confirm live")
            else:
                e.status = "abstract_only" if (ids.pmid or ids.doi or ids.pmcid) else "unresolved"
                e.notes.append("predicted: " + ("no PMCID" if not ids.pmcid else "catalogue found no XML"))

        if e.status == "abstract_only" and ids.pmid and (pdf_dir / f"{ids.pmid}.pdf").exists():
            e.status, e.full_text_source = "full_text_ok", "user_pdf"
            e.notes.append("user-supplied PDF")
        if license_allowlist and e.status != "duplicate":
            if not any((e.license or "").upper().startswith(p.upper()) for p in license_allowlist):
                e.notes.append("licence not in ALLOWED_LICENSES: will be skipped at ingestion")
        out.append(e)
    return out


def _xml_ok(resolver: IdResolver, pmcid: str, e: CorpusEntry) -> bool:
    try:
        return resolver.has_fulltext_xml(pmcid)
    except ServiceUnavailable as exc:
        e.status = "check_failed"
        e.notes.append(f"Europe PMC unavailable, rerun the check: {exc}")
        return False


def license_bucket(lic: str | None) -> str:
    return (lic or "Unknown").split(";")[0].strip() or "Unknown"


def summarise(entries: list[CorpusEntry], max_articles: int) -> dict:
    by_status = Counter(e.status for e in entries)
    ingestible = [e for e in entries if e.status in ("full_text_ok", "abstract_only", "check_failed")]
    return {
        "rows": len(entries),
        "by_status": {s: by_status.get(s, 0) for s in STATUSES},
        "by_full_text_source": dict(Counter(e.full_text_source for e in entries if e.status != "duplicate")),
        "by_licence": dict(Counter(license_bucket(e.license) for e in entries if e.status != "duplicate").most_common()),
        "ingestible_unique": len(ingestible),
        "max_articles": max_articles,
        "over_cap": max(0, len(ingestible) - max_articles),
        "questions_covered": len({q for e in entries for q in e.question_ids}),
        "check_mode": entries[0].check_mode if entries else "n/a",
    }


def write_reports(entries: list[CorpusEntry], summary: dict, out_dir: Path, source_name: str) -> tuple[Path, Path]:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    cols = ["source_row", "article_id", "pmid", "pmcid", "doi", "title", "is_open_access", "full_text_source",
            "status", "license", "question_ids", "duplicate_of_row", "source_link", "check_mode", "notes"]

    def rowvals(e: CorpusEntry):
        d = asdict(e)
        d["question_ids"] = ", ".join(e.question_ids)
        d["notes"] = "; ".join(e.notes)
        return [d[c] for c in cols]

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["ResearchOS corpus check", stamp])
    ws.append(["Source workbook", source_name])
    ws.append(["Check mode", summary["check_mode"]])
    ws.append([])
    for k in ("rows", "ingestible_unique", "max_articles", "over_cap", "questions_covered"):
        ws.append([k, summary[k]])
    ws.append([])
    ws.append(["Status", "Count"])
    for k, v in summary["by_status"].items():
        ws.append([k, v])
    ws.append([])
    ws.append(["Licence (unique articles)", "Count"])
    for k, v in summary["by_licence"].items():
        ws.append([k, v])
    ws["A1"].font = Font(bold=True, size=14)
    head = PatternFill("solid", fgColor="DDE6F0")
    for title, subset in (("All articles", entries),
                          ("Not full text", [e for e in entries if e.status != "full_text_ok"])):
        s = wb.create_sheet(title)
        s.append(cols)
        for c in s[1]:
            c.font, c.fill = Font(bold=True), head
        for e in subset:
            s.append(rowvals(e))
        s.freeze_panes = "A2"
        s.auto_filter.ref = s.dimensions
        for i, c in enumerate(cols, 1):
            s.column_dimensions[get_column_letter(i)].width = {"title": 60, "notes": 50, "source_link": 45,
                                                                "license": 30, "doi": 28}.get(c, 14)
    xlsx = out_dir / "corpus_check.xlsx"
    wb.save(xlsx)

    md = [f"# Corpus check: {source_name}", "", f"Generated {stamp}. Check mode: **{summary['check_mode']}**."]
    if summary["check_mode"] == "offline":
        md += ["", "> Offline mode: identifiers come from the workbook's links and ID columns; full-text status is "
                   "**predicted** from the catalogue's own XML check. Run without `--offline` (needs Europe PMC and NCBI "
                   "access) to confirm before ingestion."]
    md += ["", "| Measure | Count |", "|---|---|", f"| Rows in workbook | {summary['rows']} |"]
    md += [f"| {k} | {v} |" for k, v in summary["by_status"].items()]
    md += [f"| Unique articles to ingest (full text + abstract only) | {summary['ingestible_unique']} |",
           f"| MAX_ARTICLES cap | {summary['max_articles']} |",
           f"| Over the cap | {summary['over_cap']} |",
           f"| Questions with at least one article | {summary['questions_covered']} |", ""]
    if summary["over_cap"]:
        md += [f"**The workbook has {summary['ingestible_unique']} unique articles, more than MAX_ARTICLES="
               f"{summary['max_articles']}.** Ingestion refuses to run until MAX_ARTICLES is raised or the list is "
               "trimmed, rather than silently dropping articles.", ""]
    md += ["## Licences (unique articles)", "", "| Licence | Count |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in summary["by_licence"].items()]
    md += ["", "## Rows that are not `full_text_ok`", "",
           "| Row | Article | PMID | PMCID | Status | Questions | Notes |", "|---|---|---|---|---|---|---|"]
    for e in entries:
        if e.status != "full_text_ok":
            md.append(f"| {e.source_row} | {e.article_id or ''} | {e.pmid or ''} | {e.pmcid or ''} | {e.status}"
                      f"{' (of row ' + str(e.duplicate_of_row) + ')' if e.duplicate_of_row else ''} | "
                      f"{', '.join(e.question_ids)} | {'; '.join(e.notes).replace('|', '/')} |")
    mdp = out_dir / "corpus_check.md"
    mdp.write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "corpus_check.json").write_text(json.dumps({"summary": summary, "entries": [asdict(e) for e in entries]},
                                                          indent=1), encoding="utf-8")
    return xlsx, mdp


def run(excel: str, sheet: str = "", offline: bool = False, out_dir: str | None = None, settings=None,
        verify_xml: bool = False) -> dict:
    from ..core.config import get_settings
    s = settings or get_settings()
    _, rows = load_articles(excel, sheet or s.articles_sheet)
    resolver = None if offline else IdResolver(s.contact_email, s.ncbi_api_key.get_secret_value())
    try:
        entries = check_rows(rows, resolver, Path(s.pdf_dir), s.license_allowlist, verify_xml=verify_xml)
    finally:
        if resolver:
            resolver.close()
    summary = summarise(entries, s.max_articles)
    xlsx, md = write_reports(entries, summary, Path(out_dir or s.reports_dir), Path(excel).name)
    log.info("corpus check written to %s and %s", xlsx, md)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check full-text availability for the article workbook")
    p.add_argument("--excel", default=None)
    p.add_argument("--sheet", default="")
    p.add_argument("--offline", action="store_true", help="no network calls; predicted status only")
    p.add_argument("--out", default=None)
    p.add_argument("--verify-xml", action="store_true",
                   help="also download each full-text XML to confirm it (slower; default trusts Europe PMC's record)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from ..core.config import get_settings
    print(json.dumps(run(a.excel or get_settings().articles_excel, a.sheet, a.offline, a.out, verify_xml=a.verify_xml),
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
