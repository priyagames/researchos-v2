"""Article PDFs supplied by the user, from the pdfs folder or uploaded through the dashboard.

A PDF is the fallback body for an article Europe PMC has no open-access full text for, so every PDF has to be
tied to one article. Two places hold them and both are checked, disk first:

- `PDF_DIR/<PMID>.pdf` - what the CLI has always used, and still the simplest way to add many at once.
- the `uploads` collection in Mongo, one document per article - what the dashboard writes, so an upload
  survives a restart and works on a host whose disk is ephemeral.

Identifying the article: the file name is used when it is already a PMID or PMCID, because that is unambiguous.
Otherwise the first page is searched for a PMID, then a DOI, and the DOI is resolved through the same NCBI
service the ingestion uses. A file that yields nothing is reported back rather than guessed at - attaching a
paper to the wrong article would put its findings under another paper's citation.
"""
from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

from .id_resolver import IdResolver, clean_doi, clean_pmcid, clean_pmid

log = logging.getLogger(__name__)

UPLOADS = "uploads"
PDF_BUCKET = "pdf_files"  # GridFS bucket: the PDF bytes (a MongoDB document cannot exceed 16 MB; GridFS can)
KIND = "article_pdf"          # a PDF attached to a PubMed article (PMID / PMCID)
DOC_KIND = "document_pdf"     # your own PDF ("Your own PDFs"): keyed by its PMID when one is found, else doc_<sha256[:12]>
DOC_PREFIX = "doc_"
DOC_ID = re.compile(r"^doc_[0-9a-f]{12}$")
PMID_IN_TEXT = re.compile(r"\bPMID:?\s*(\d{7,8})\b", re.I)
DOI_IN_TEXT = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", re.I)
FIRST_PAGES = 2
HEAD_CHARS = 4000


def _pdf_text(data: bytes, pages: int = FIRST_PAGES) -> str:
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover - optional extra
        try:
            import fitz
        except ImportError:
            log.warning("pymupdf is not installed: cannot read identifiers out of a PDF")
            return ""
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            return "\n".join(doc[i].get_text() for i in range(min(pages, doc.page_count)))[:HEAD_CHARS]
    except Exception as exc:
        log.warning("could not read PDF text: %s", exc)
        return ""


def identify(filename: str, data: bytes, resolver: IdResolver | None = None) -> tuple[str | None, str]:
    """Returns (article id, how it was found). The id is a PMID, or a PMCID when no PMID exists."""
    stem = Path(filename or "").stem.strip()
    if clean_pmid(stem):
        return clean_pmid(stem), "file name"
    if clean_pmcid(stem):
        return clean_pmcid(stem), "file name"

    text = _pdf_text(data)
    if m := PMID_IN_TEXT.search(text):
        return clean_pmid(m.group(1)), "PMID printed in the PDF"
    if (m := DOI_IN_TEXT.search(text)) and resolver is not None:
        doi = clean_doi(m.group(1).rstrip(".,;)"))
        if doi:
            try:
                ids = resolver.idconv(doi)
            except Exception as exc:
                log.warning("DOI lookup failed for %s: %s", doi, exc)
                return None, f"found DOI {doi} but the lookup failed"
            if ids.pmid or ids.pmcid:
                return ids.pmid or ids.pmcid, f"DOI {doi}"
            return None, f"found DOI {doi} but it is not in PubMed"
    return None, "no PMID or DOI found: rename the file to <PMID>.pdf"


def _fs(db):
    import gridfs
    return gridfs.GridFS(db, collection=PDF_BUCKET)


def _put(db, data: bytes, filename: str):
    return _fs(db).put(data, filename=Path(filename).name[:120], content_type="application/pdf")


def _drop_file(db, doc: dict | None) -> None:
    if doc and doc.get("file_id") is not None:
        try:
            _fs(db).delete(doc["file_id"])
        except Exception as exc:
            log.warning("could not delete stored PDF %s: %s", doc.get("file_id"), exc)


def read_bytes(db, doc: dict) -> bytes:
    """PDF bytes of an upload record: from GridFS, or inline for records written before GridFS was used."""
    if doc.get("data") is not None:
        return doc["data"]
    return _fs(db).get(doc["file_id"]).read()


def save(db, pmid: str, filename: str, data: bytes) -> None:
    """One PDF per article: uploading again replaces it rather than leaving two bodies for one paper."""
    from datetime import UTC, datetime
    _drop_file(db, db[UPLOADS].find_one({"kind": KIND, "pmid": pmid}, {"file_id": 1}))
    db[UPLOADS].replace_one({"kind": KIND, "pmid": pmid},
                            {"kind": KIND, "pmid": pmid, "name": Path(filename).name[:120],
                             "bytes": len(data), "file_id": _put(db, data, filename), "created_at": datetime.now(UTC)},
                            upsert=True)


def is_doc_id(value: str | None) -> bool:
    return bool(value and DOC_ID.match(value))


def doc_id_for(data: bytes) -> str:
    """Same file -> same id, so uploading a PDF twice updates one document instead of creating two."""
    import hashlib
    return DOC_PREFIX + hashlib.sha256(data).hexdigest()[:12]


def document_title(data: bytes, filename: str) -> str:
    """PDF metadata title, else the first substantial line of page one, else the file name."""
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        try:
            import fitz
        except ImportError:
            fitz = None
    if fitz is not None:
        try:
            with fitz.open(stream=data, filetype="pdf") as doc:
                meta = (doc.metadata or {}).get("title") or ""
                if 8 <= len(meta.strip()) <= 300 and not meta.lower().endswith((".doc", ".docx", ".pdf")):
                    return meta.strip()
                for line in (doc[0].get_text() if doc.page_count else "").splitlines():
                    line = line.strip()
                    if 15 <= len(line) <= 250 and not DOI_IN_TEXT.search(line) and "http" not in line.lower():
                        return line
        except Exception as exc:
            log.warning("could not read a title from the PDF: %s", exc)
    return Path(filename or "document.pdf").stem.replace("_", " ")[:200]


def save_document(db, data: bytes, filename: str, doc_id: str | None = None, identified_by: str = "") -> tuple[str, str]:
    """Store one of your own PDFs under `doc_id` (its PMID/PMCID when known, else doc_<sha>); returns (id, title)."""
    import hashlib
    from datetime import UTC, datetime
    doc_id, title = doc_id or doc_id_for(data), document_title(data, filename)
    _drop_file(db, db[UPLOADS].find_one({"kind": DOC_KIND, "pmid": doc_id}, {"file_id": 1}))
    db[UPLOADS].replace_one({"kind": DOC_KIND, "pmid": doc_id},
                            {"kind": DOC_KIND, "pmid": doc_id, "name": Path(filename).name[:120], "title": title,
                             "sha256": hashlib.sha256(data).hexdigest(), "identified_by": identified_by,
                             "bytes": len(data), "file_id": _put(db, data, filename), "created_at": datetime.now(UTC)},
                            upsert=True)
    return doc_id, title


def is_own_upload(db, article_id: str | None) -> bool:
    return bool(article_id) and db is not None and db[UPLOADS].count_documents(
        {"kind": DOC_KIND, "pmid": article_id}, limit=1) > 0


def rekey_document(db, old_id: str, new_id: str) -> None:
    """An upload found by PMCID whose article turns out to have a PMID is filed under the PMID."""
    if old_id != new_id and not is_own_upload(db, new_id):
        db[UPLOADS].update_one({"kind": DOC_KIND, "pmid": old_id}, {"$set": {"pmid": new_id}})


def stored_documents(db) -> list[dict]:
    rows = db[UPLOADS].find({"kind": DOC_KIND}, {"data": 0}).sort("created_at", -1)
    return [{"doc_id": r["pmid"], "name": r.get("name"), "title": r.get("title"), "bytes": r.get("bytes"),
             "identified_by": r.get("identified_by") or ("" if is_doc_id(r["pmid"]) else "PMID"),
             "created_at": r.get("created_at")} for r in rows]


def document_meta(db, doc_id: str) -> dict | None:
    return db[UPLOADS].find_one({"kind": DOC_KIND, "pmid": doc_id}, {"data": 0})


def remove_document(db, doc_id: str) -> bool:
    _drop_file(db, db[UPLOADS].find_one({"kind": DOC_KIND, "pmid": doc_id}, {"file_id": 1}))
    return db[UPLOADS].delete_one({"kind": DOC_KIND, "pmid": doc_id}).deleted_count == 1


def stored(db) -> list[dict]:
    rows = db[UPLOADS].find({"kind": KIND}, {"data": 0}).sort("created_at", -1)
    return [{"pmid": r["pmid"], "name": r.get("name"), "bytes": r.get("bytes"), "created_at": r.get("created_at")}
            for r in rows]


def remove(db, pmid: str) -> bool:
    _drop_file(db, db[UPLOADS].find_one({"kind": KIND, "pmid": pmid}, {"file_id": 1}))
    return db[UPLOADS].delete_one({"kind": KIND, "pmid": pmid}).deleted_count == 1


def path_for(db, pdf_dir: str | Path, pmid: str) -> Path | None:
    """The PDF to parse for this article, or None. Disk wins: it is what the CLI writes and is cheapest to read."""
    on_disk = Path(pdf_dir) / f"{pmid}.pdf"
    if on_disk.exists():
        return on_disk
    if db is None:
        return None
    # your own upload of this article wins over a PDF attached to a workbook row
    doc = db[UPLOADS].find_one({"kind": DOC_KIND, "pmid": pmid}) or (
        None if is_doc_id(pmid) else db[UPLOADS].find_one({"kind": KIND, "pmid": pmid}))
    if not doc:
        return None
    tmp = Path(tempfile.gettempdir()) / f"researchos_v2_pdf_{pmid}.pdf"
    tmp.write_bytes(read_bytes(db, doc))
    return tmp


def pmids_with_pdfs(db, pdf_dir: str | Path) -> list[str]:
    """Every article that has a PDF, from either place, for a targeted re-ingestion."""
    out = {p.stem for p in Path(pdf_dir).glob("*.pdf")} if Path(pdf_dir).is_dir() else set()
    if db is not None:
        out |= {r["pmid"] for r in db[UPLOADS].find({"kind": KIND}, {"pmid": 1})}
    return sorted(out)
