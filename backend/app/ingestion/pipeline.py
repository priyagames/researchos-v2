"""Ingestion pipeline, idempotent per PMID or uploaded document id (spec §8, Addendum A4).

Two kinds of input:
- PubMed articles (from an uploaded workbook or a PMID list), as below.
- standalone PDFs uploaded on /ingest, with ids `doc_<sha256[:12]>`: no Europe PMC lookup; the PDF is parsed
  into the same sections and chunks, then embedded and graphed exactly like an article.
Every job stops starting new articles once its estimated spend passes MAX_JOB_COST_USD.

    python -m app.ingestion.pipeline --excel data/input/articles.xlsx
    python -m app.ingestion.pipeline --pmids data/pmids.txt
    options: --stages parse,embed,graph   --force   --allow-over-cap   --limit N

Per article:
 1. resolve ids (from the workbook links/columns) and fetch Europe PMC metadata -> data/raw/<PMID>.json
 2. full text: Europe PMC fullTextXML (open access) -> data/raw/<PMID>.xml, else a user PDF
    (data/input/pdfs/<PMID>.pdf), else the abstract only (full_text_available=false)
 3. parse -> classify study types -> section-aware chunks -> bulk upsert `articles` + `chunks`
 4. batch-embed chunks ("title: {Title} | text: [Section] " + text)          -> ingest_status=embedded
 5. Claude extraction -> normalise ids -> MERGE into Neo4j             -> ingest_status=graphed
Failures set ingest_status=failed with the error; rerunning resumes, because every write is an upsert
or MERGE keyed by PMID / chunk_id. An article is only re-processed when --force is given or it has not
reached the requested stage (or its embeddings came from a different EMBED_MODEL).
The cap MAX_ARTICLES is enforced up front: the run stops instead of silently dropping articles.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ..core import pricing
from ..core.tracing import flush, span
from ..db import mongo
from ..services import Services, get_services
from . import pdf_store
from .chunker import chunk_article
from .corpus_check import CorpusEntry, check_rows
from .europepmc import record_fields
from .excel_loader import load_articles
from .parser import ParsedArticle, abstract_only_article, parse_jats
from .study_classifier import classify_article, classify_chunk

log = logging.getLogger(__name__)
INGEST_VERSION = 2
STATUS_ORDER = ["pending", "parsed", "embedded", "graphed"]
ALL_STAGES = ("parse", "embed", "graph")


def embed_header(title: str, chunk: dict) -> str:
    """Context header prepended before embedding (spec §6). Written in gemini-embedding-2's document format,
    "title: {title} | text: {content}", with the section kept at the start of the text."""
    sec = chunk.get("section_title") or chunk.get("section", "")
    title = " ".join((title or "none").split()).replace("|", "/")
    return f"title: {title} | text: [{sec}] "


class OverCapError(RuntimeError):
    pass


def now():
    return datetime.now(UTC)


def targets_from_excel(path: str, sheet: str, svc: Services) -> list[CorpusEntry]:
    _, rows = load_articles(path, sheet)
    entries = check_rows(rows, resolver=None, pdf_dir=Path(svc.settings.pdf_dir))  # ids + de-duplication only
    return [e for e in entries if e.status != "duplicate" and (e.pmid or e.pmcid or e.doi)]


def targets_from_pmids(path: str) -> list[CorpusEntry]:
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        v = line.strip()
        if v and not v.startswith("#"):
            pmid = v if v.isdigit() else None
            pmcid = v.upper() if v.upper().startswith("PMC") else None
            out.append(CorpusEntry(i, None, None, pmid, pmcid, None, None, "none", "pending", None, [], None, "pmids"))
    return out


def find_existing(db, t: CorpusEntry) -> dict | None:
    """The stored article for a workbook row, by PMID, else PMCID, else DOI (rows from PMC or DOI links)."""
    coll = db[mongo.ARTICLES]
    if t.pmid:
        doc = coll.find_one({"_id": t.pmid})
        if doc:
            return doc
    if t.pmcid:
        doc = coll.find_one({"pmcid": t.pmcid.upper()})
        if doc:
            return doc
    if t.doi:
        return coll.find_one({"doi": t.doi.lower()})
    return None


def _licence_allowed(lic: str | None, allow: list[str]) -> bool:
    return not allow or any((lic or "").upper().startswith(a.upper()) for a in allow)


class Ingestor:
    def __init__(self, svc: Services | None = None, log_fn: Callable[[str], None] | None = None):
        self.svc = svc or get_services()
        self.s = self.svc.settings
        self.log = log_fn or (lambda m: log.info(m))

    # ---------- stage 1-3 ----------
    def parse(self, t: CorpusEntry) -> tuple[dict, list[dict]]:
        if pdf_store.is_doc_id(t.pmid):
            return self.parse_document(t.pmid)
        epmc = self.svc.epmc
        rec = epmc.metadata(pmid=t.pmid, pmcid=t.pmcid, doi=t.doi)
        if rec is None and not t.pmid:
            raise LookupError("not found in Europe PMC")
        f = record_fields(rec) if rec else {"pmid": t.pmid, "pmcid": t.pmcid, "doi": t.doi, "title": t.title or "",
                                            "abstract": "", "journal": None, "year": None, "authors": [],
                                            "mesh_terms": [], "pub_types": [], "license": None, "is_open_access": False}
        pmid = f["pmid"] or t.pmid or f["pmcid"] or t.pmcid
        pmcid = f["pmcid"] or t.pmcid
        art: ParsedArticle | None = None
        source = "none"
        own_id = next((i for i in (pmid, t.pmid, t.pmcid) if pdf_store.is_own_upload(self.svc.db, i)), None)
        if own_id:  # you uploaded this paper yourself: PubMed gives the metadata, YOUR PDF gives the text
            pdf_store.rekey_document(self.svc.db, own_id, pmid)
            from .pdf_parser import parse_pdf
            title = f["title"] or (pdf_store.document_meta(self.svc.db, pmid) or {}).get("title") or ""
            art, source = parse_pdf(pdf_store.path_for(self.svc.db, self.s.pdf_dir, pmid), title), "user_pdf"
            if not art.blocks:
                raise ValueError("no text found in the PDF (scanned images are not OCR'd)")
        if art is None and pmcid and f["is_open_access"]:
            xml = epmc.fulltext_xml(pmcid, pmid)
            if xml:
                art, source = parse_jats(xml), "europepmc"
                if not art.has_body:
                    art, source = None, "none"
        pdf = pdf_store.path_for(self.svc.db, self.s.pdf_dir, pmid)
        if art is None and pdf is not None:
            from .pdf_parser import parse_pdf
            art, source = parse_pdf(pdf, f["title"]), "user_pdf"
        if art is None:
            art = abstract_only_article(f["title"] or t.title or "", f["abstract"])
        art.title = art.title or f["title"] or t.title or ""
        if not art.abstract and f["abstract"]:
            art.abstract = f["abstract"]
            if not any(b.kind == "abstract" for b in art.blocks):
                from .parser import Block
                art.blocks.insert(0, Block("abstract", "Abstract", [f["abstract"]]))
        if not art.blocks:
            raise ValueError("no abstract or full text available")
        study_types = classify_article(art, f["pub_types"], f["mesh_terms"])
        full = source != "none"
        lic = t.license or f.get("license")
        article = {
            "_id": pmid, "pmid": pmid, "pmcid": pmcid, "doi": f["doi"] or t.doi, "title": art.title,
            "abstract": art.abstract, "journal": f["journal"] or art.journal, "year": f["year"] or art.year,
            "authors": f["authors"] or art.authors, "mesh_terms": f["mesh_terms"], "pub_types": f["pub_types"],
            "study_types": study_types, "full_text_available": full, "full_text_source": source,
            "source": "upload" if own_id else "europepmc",
            "license": lic, "source_row": t.source_row, "source_link": t.source_link, "question_ids": t.question_ids,
            "ingest_status": "parsed", "ingest_version": INGEST_VERSION, "error": None, "updated_at": now(),
        }
        if t.check_mode in ("api", "pmids"):  # not from the workbook: keep the row/link/question mapping already stored
            for k in ("source_row", "source_link", "question_ids"):
                article.pop(k)
            if not lic:
                article.pop("license")
        return article, self._chunks(pmid, art, article, full, study_types)

    def parse_document(self, doc_id: str) -> tuple[dict, list[dict]]:
        """A standalone uploaded PDF: no PubMed record, so title/year come from the PDF itself."""
        from .pdf_parser import parse_pdf
        meta = pdf_store.document_meta(self.svc.db, doc_id)
        pdf = pdf_store.path_for(self.svc.db, self.s.pdf_dir, doc_id)
        if meta is None or pdf is None:
            raise LookupError(f"no uploaded PDF for {doc_id}")
        art = parse_pdf(pdf, meta.get("title") or "")
        art.title = art.title or meta.get("title") or meta.get("name") or doc_id
        if not art.blocks:
            raise ValueError("no text found in the PDF (scanned images are not OCR'd)")
        study_types = classify_article(art, [], [])
        article = {
            "_id": doc_id, "pmid": doc_id, "pmcid": None, "doi": None, "title": art.title, "abstract": art.abstract,
            "journal": art.journal, "year": art.year, "authors": art.authors, "mesh_terms": [], "pub_types": [],
            "study_types": study_types, "full_text_available": True, "full_text_source": "user_pdf", "source": "upload",
            "file_name": meta.get("name"), "license": None, "question_ids": [], "ingest_status": "parsed",
            "ingest_version": INGEST_VERSION, "error": None, "updated_at": now(),
        }
        return article, self._chunks(doc_id, art, article, True, study_types)

    def _chunks(self, pmid: str, art: ParsedArticle, article: dict, full: bool, study_types: list[str]) -> list[dict]:
        drafts = chunk_article(pmid, art, self.s.chunk_min_tokens, self.s.chunk_max_tokens, self.s.chunk_overlap)
        return [{
            "_id": d.chunk_id, "chunk_id": d.chunk_id, "pmid": pmid, "section": d.section, "section_title": d.section_title,
            "order": d.order, "study_type": classify_chunk(d.text, d.section, study_types), "year": article["year"],
            "full_text_available": full, "text": d.text, "token_count": d.token_count,
            "updated_at": now()} for d in drafts]  # the "title: … | text: [Section]" header is rebuilt at embed time

    def parse_fingerprint(self) -> str:
        """Changes when the parser/chunker version or the chunk settings change, so those articles are re-parsed."""
        s = self.s
        return f"v{INGEST_VERSION}|{s.chunk_min_tokens}|{s.chunk_max_tokens}|{s.chunk_overlap}"

    def store_parsed(self, article: dict, chunks: list[dict]) -> bool:
        """Upsert the article and its chunks. Returns True if any chunk was added, removed or changed text.
        Unchanged chunks keep their embeddings, so nothing is re-embedded or duplicated."""
        db = self.svc.db
        new_ids = [c["_id"] for c in chunks]
        removed = db[mongo.CHUNKS].delete_many({"pmid": article["pmid"], "_id": {"$nin": new_ids}}).deleted_count
        old = {d["_id"]: d for d in db[mongo.CHUNKS].find({"_id": {"$in": new_ids}}, {"text": 1})}
        changed = bool(removed)
        for c in chunks:
            o = old.get(c["_id"])
            if o and o.get("text") == c["text"]:
                continue  # same text: keep the stored embedding (fields not in the upsert are left as they are)
            c["embedding"], c["embed_model"] = None, None
            changed = True
        article["parse_fingerprint"] = self.parse_fingerprint()
        mongo.bulk_upsert(db[mongo.CHUNKS], chunks)
        mongo.bulk_upsert(db[mongo.ARTICLES], [article])
        return changed

    def delete_document(self, doc_id: str) -> dict:
        """Remove an uploaded document everywhere: article, chunks, their cached embeddings, the stored PDF and its
        graph (Article/Chunk/Study nodes and every edge carrying its id; entities left with no edges go too)."""
        from ..graph.cleanup import delete_orphans
        from ..graph.writer import CLEAR
        db = self.svc.db
        art = db[mongo.ARTICLES].find_one({"_id": doc_id}, {"title": 1}) or {}
        chunks = list(db[mongo.CHUNKS].find({"pmid": doc_id}, {"text": 1, "section": 1, "section_title": 1}))
        cache_deleted = 0
        emb = self.svc.embedder
        if hasattr(emb, "key"):  # CachedEmbedder
            keys = [emb.key(embed_header(art.get("title") or doc_id, c) + c["text"], "document") for c in chunks]
            if keys:
                cache_deleted = db[mongo.EMBED_CACHE].delete_many({"_id": {"$in": keys}}).deleted_count
        out = {"doc_id": doc_id, "chunks": db[mongo.CHUNKS].delete_many({"pmid": doc_id}).deleted_count,
               "article": db[mongo.ARTICLES].delete_one({"_id": doc_id}).deleted_count,
               "pdf": pdf_store.remove_document(db, doc_id), "embed_cache": cache_deleted}
        try:
            self.svc.graph_write(CLEAR, pmid=doc_id)
            self.svc.graph_write("MATCH (n) WHERE (n:Article OR n:Chunk) AND n.pmid = $pmid DETACH DELETE n", pmid=doc_id)
            out["graph_orphans_removed"] = delete_orphans(self.svc.graph_write)
        except Exception as exc:
            out["graph_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out

    # ---------- stage 4 ----------
    def embed(self, pmid: str, force: bool = False) -> int:
        db, emb = self.svc.db, self.svc.embedder
        q = {"pmid": pmid} if force else {"pmid": pmid, "$or": [{"embedding": None}, {"embed_model": {"$ne": emb.name}}]}
        todo = list(db[mongo.CHUNKS].find(q, {"text": 1, "section": 1, "section_title": 1}))
        title = (db[mongo.ARTICLES].find_one({"_id": pmid}, {"title": 1}) or {}).get("title") or pmid
        bs = self.s.embed_batch_size  # one API call per batch, saved right away, so a failure loses little
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            vecs = emb.embed([embed_header(title, c) + c["text"] for c in batch], kind="document")
            mongo.bulk_upsert(db[mongo.CHUNKS], [{"_id": c["_id"], "embedding": mongo.to_stored_vector(v, self.s.embed_storage), "embed_model": emb.name,
                                                  "updated_at": now()} for c, v in zip(batch, vecs, strict=True)],
                              fields=("embedding", "embed_model", "updated_at"))
        db[mongo.ARTICLES].update_one({"_id": pmid}, {"$set": {"ingest_status": "embedded", "updated_at": now()}})
        return len(todo)

    # ---------- stage 5 ----------
    def graph(self, pmid: str) -> dict:
        from ..graph.extractor import extract_article
        from ..graph.writer import write_article
        db = self.svc.db
        article = db[mongo.ARTICLES].find_one({"_id": pmid})
        if article is None:  # direct callers (the API, a retry by PMID) may ask for an article that is not stored
            raise LookupError(f"{pmid} is not in the corpus: run the parse stage before the graph stage")
        chunks = list(db[mongo.CHUNKS].find({"pmid": pmid}, {"embedding": 0}).sort("order", 1))
        g = extract_article(self.svc.llm, pmid, article.get("title", ""), chunks, article.get("study_types", []),
                            max_windows=self.s.extract_max_windows, parallel=self.s.extract_parallel)
        from ..graph.concepts import expand_abbreviations, paper_abbreviations
        expanded = expand_abbreviations(g, paper_abbreviations(chunks), pmid)
        self.svc.normalizer.normalize_all(g.entities)
        out = write_article(self.svc.graph_write, g, article, chunks, extracted_by=f"{'gemini' if self.s.llm_provider == 'gemini' else 'claude'}:{self.svc.llm.extraction_model}",
                            write_many=self.svc.graph_write_many, read=self.svc.graph_read)
        out["abbreviations_expanded"] = expanded
        out["relabelled_chunks"] = self.apply_study_types(pmid, g, article)
        out["dropped"] = g.dropped
        db[mongo.ARTICLES].update_one({"_id": pmid}, {"$set": {"ingest_status": "graphed", "graph_stats": out,
                                                               "updated_at": now()}})
        return out

    def apply_study_types(self, pmid: str, g, article: dict) -> int:
        """Make Claude's per-study type the label of the chunks that study cites, so answer headings and filters
        agree with the graph. Chunks not tied to a study keep the keyword label. Returns chunks changed."""
        from .study_classifier import PRIORITY
        by_chunk: dict[str, set[str]] = {}
        study_type = {s.study_id: s.type for s in g.studies}
        for s in g.studies:
            for cid in s.chunk_ids:
                by_chunk.setdefault(cid, set()).add(s.type)
        for r in g.relations:
            if r.study_id in study_type:
                by_chunk.setdefault(r.chunk_id, set()).add(study_type[r.study_id])
        order = list(PRIORITY) + ["review", "other"]
        updates = []
        for cid, types in by_chunk.items():
            label = min(types, key=lambda t: order.index(t) if t in order else len(order))
            updates.append({"_id": cid, "study_type": label, "study_type_source": "claude"})
        if updates:
            mongo.bulk_upsert(self.svc.db[mongo.CHUNKS], updates, fields=("study_type", "study_type_source"))
        claude_types = sorted({s.type for s in g.studies} - {"other"})
        if claude_types:  # union: a type is never dropped because one of the two methods missed it
            keyword = [t for t in article.get("study_types", []) if t != "other"]
            union = sorted(set(keyword) | set(claude_types))
            self.svc.db[mongo.ARTICLES].update_one({"_id": pmid}, {"$set": {
                "study_types": union, "study_types_claude": claude_types, "study_types_keyword": keyword}})
        return len(updates)

    # ---------- orchestration ----------
    def run_one(self, t: CorpusEntry, stages=ALL_STAGES, force: bool = False) -> dict:
        key = t.pmid or t.pmcid or t.doi
        db = self.svc.db
        existing = find_existing(db, t)
        status = (existing or {}).get("ingest_status", "pending")
        if status == "failed":
            status = "pending"
        level = STATUS_ORDER.index(status) if status in STATUS_ORDER else 0
        prior_level = level
        if existing and existing.get("parse_fingerprint") != self.parse_fingerprint():
            level = 0  # parser or chunk settings changed: re-parse (unchanged chunks are kept as they are)
        pmid = t.pmid or (existing or {}).get("_id")  # rows known only by PMCID/DOI resume under their stored id
        stats: dict = {"key": key}
        if existing is None and "parse" not in stages:
            # e.g. --stages graph over the whole workbook: rows never ingested have nothing to work on. This is
            # not an error, so it must not drown the real ones; run the parse stage to bring them in.
            stats["skipped"] = "not ingested yet: include the parse stage first"
            return stats
        if existing and t.check_mode not in ("api", "pmids"):
            mapping = {"source_row": t.source_row, "source_link": t.source_link, "question_ids": t.question_ids}
            if t.license:
                mapping["license"] = t.license
            if any(existing.get(k) != v for k, v in mapping.items()):
                db[mongo.ARTICLES].update_one({"_id": existing["_id"]}, {"$set": mapping})
        with span("ingest_article", key=key, stages=list(stages)):
            try:
                timings: dict[str, float] = {}
                t0 = time.time()
                if "parse" in stages and (force or level < 1):
                    with span("parse", key=key):
                        article, chunks = self.parse(t)
                    timings["parse_s"] = round(time.time() - t0, 1)
                    if not _licence_allowed(article.get("license"), self.s.license_allowlist):
                        stats["skipped"] = f"licence {article.get('license')!r} not in ALLOWED_LICENSES"
                        return stats
                    changed = self.store_parsed(article, chunks)
                    pmid = article["pmid"]
                    stats.update(pmid=pmid, chunks=len(chunks), full_text=article["full_text_source"],
                                 study_types=article["study_types"], chunks_changed=changed)
                    level = 1
                    if not changed and not force and prior_level >= 2:
                        # identical chunks: keep embeddings and graph, restore the earlier status
                        level = prior_level
                        db[mongo.ARTICLES].update_one({"_id": pmid}, {"$set": {"ingest_status": STATUS_ORDER[level]}})
                if not pmid:
                    raise LookupError("article not parsed yet (run the parse stage)")
                if "embed" in stages and (force or level < 2 or self._stale_embeddings(pmid)):
                    t1 = time.time()
                    stats["embedded"] = self.embed(pmid, force=force)
                    timings["embed_s"] = round(time.time() - t1, 1)
                    level = 2
                if "graph" in stages and (force or level < 3):
                    t1 = time.time()
                    with span("graph", pmid=pmid):
                        stats["graph"] = self.graph(pmid)
                    timings["graph_s"] = round(time.time() - t1, 1)
                if timings:
                    stats["timings"] = timings
                return stats
            except Exception as exc:
                if pmid:
                    db[mongo.ARTICLES].update_one({"_id": pmid}, {"$set": {"ingest_status": "failed",
                                                                           "error": f"{type(exc).__name__}: {exc}"[:500],
                                                                           "updated_at": now()}}, upsert=False)
                stats["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                return stats

    def job_spend(self) -> float:
        return pricing.meter.total - getattr(self, "_spend_start", pricing.meter.total)

    def _safe_run_one(self, t: CorpusEntry, stages, force: bool) -> dict:
        """run_one records failures inside its own try, but anything raised before that (a Mongo blip while
        looking the row up, say) would otherwise escape and abort the whole run - losing every article still
        queued. One article's failure must never cost the other 299."""
        cap = self.s.max_job_cost_usd
        if cap and self.job_spend() >= cap:
            return {"key": t.pmid or t.pmcid or t.doi,
                    "skipped": f"MAX_JOB_COST_USD={cap} reached (spent ~${self.job_spend():.2f}); rerun to continue"}
        try:
            return self.run_one(t, stages, force)
        except Exception as exc:
            log.exception("unhandled failure on %s", t.pmid or t.pmcid or t.doi)
            return {"key": t.pmid or t.pmcid or t.doi, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    def _stale_embeddings(self, pmid: str) -> bool:
        return self.svc.db[mongo.CHUNKS].count_documents(
            {"pmid": pmid, "$or": [{"embedding": None}, {"embed_model": {"$ne": self.svc.embedder.name}}]}, limit=1) > 0

    def run(self, targets: list[CorpusEntry], stages=ALL_STAGES, force: bool = False, allow_over_cap: bool = False,
            progress: Callable[[dict], None] | None = None, workers: int = 1) -> dict:
        cap = self.s.max_articles
        if len(targets) > cap and not allow_over_cap:
            raise OverCapError(f"{len(targets)} unique articles in the input but MAX_ARTICLES={cap}. Raise MAX_ARTICLES "
                               f"or trim the list (use --allow-over-cap to ingest only the first {cap}).")
        targets = targets[:cap]
        self._spend_start = pricing.meter.total
        pmids_file = Path(self.s.raw_dir).parent / "pmids.txt"  # data/pmids.txt locally
        pmids_file.parent.mkdir(parents=True, exist_ok=True)
        results = []
        if workers <= 1:
            for i, t in enumerate(targets, 1):
                st = self._safe_run_one(t, stages, force)
                results.append(st)
                self.log(f"[{i}/{len(targets)}] {json.dumps(st, default=str)}")
                if progress:
                    progress(st)
        else:  # articles are independent: overlap network waits (Europe PMC, Claude, NLM) across articles
            import threading
            # build shared clients and load the models once, before threads race to create them
            _ = (self.svc.db, self.svc.epmc, self.svc.normalizer)
            if "graph" in stages:
                _ = (self.svc.llm, self.svc.graph_write, self.svc.graph_write_many)
            from concurrent.futures import ThreadPoolExecutor, as_completed
            lock, done = threading.Lock(), 0
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest") as pool:
                futures = [pool.submit(self._safe_run_one, t, stages, force) for t in targets]
                for fut in as_completed(futures):
                    st = fut.result()
                    with lock:
                        done += 1
                        results.append(st)
                        self.log(f"[{done}/{len(targets)}] {json.dumps(st, default=str)}")
                        if progress:
                            progress(st)
        pmids = sorted({r["pmid"] for r in results if r.get("pmid")} |
                       {d["_id"] for d in self.svc.db[mongo.ARTICLES].find({}, {"_id": 1})})
        pmids_file.write_text("\n".join(pmids) + "\n", encoding="utf-8")
        summary = self.summary()
        summary["run"] = {"targets": len(targets), "errors": sum(1 for r in results if r.get("error")),
                          "skipped": sum(1 for r in results if r.get("skipped")),
                          "estimated_cost_usd": round(self.job_spend(), 4)}
        self.log("ingestion summary " + json.dumps(summary, default=str))
        flush()
        return summary

    def summary(self) -> dict:
        db = self.svc.db
        by_status = Counter(d.get("ingest_status") for d in db[mongo.ARTICLES].find({}, {"ingest_status": 1}))
        by_source = Counter(d.get("full_text_source") for d in db[mongo.ARTICLES].find({}, {"full_text_source": 1}))
        out = {"articles_by_status": dict(by_status), "articles_by_full_text_source": dict(by_source),
               "chunks_total": db[mongo.CHUNKS].count_documents({}),
               "chunks_embedded": db[mongo.CHUNKS].count_documents({"embedding": {"$ne": None}}),
               "mongo": mongo.storage_stats(db)}
        try:
            out["neo4j"] = {"nodes": self.svc.graph_read("MATCH (n) RETURN count(n) AS c")[0]["c"],
                            "relationships": self.svc.graph_read("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]}
        except Exception as exc:
            out["neo4j"] = {"error": type(exc).__name__}
        return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ingest the article workbook into MongoDB + Neo4j")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--excel", help="article workbook (default ARTICLES_EXCEL)")
    src.add_argument("--pmids", help="text file, one PMID or PMCID per line")
    p.add_argument("--sheet", default="")
    p.add_argument("--stages", default=",".join(ALL_STAGES))
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-over-cap", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only the first N articles (smoke tests)")
    p.add_argument("--workers", type=int, default=3, help="articles processed in parallel (1 = one at a time)")
    p.add_argument("--only", default="", help="comma-separated Article IDs, PMIDs or PMCIDs from the workbook")
    p.add_argument("--load-questions", action="store_true", help="also load eval questions (QUESTIONS_FILE)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    svc = get_services()
    s = svc.settings
    targets = targets_from_pmids(a.pmids) if a.pmids else targets_from_excel(a.excel or s.articles_excel, a.sheet or s.articles_sheet, svc)
    if a.only:
        want = {x.strip().upper() for x in a.only.split(",") if x.strip()}
        targets = [t for t in targets if {str(t.article_id or "").upper(), str(t.pmid or ""), str(t.pmcid or "").upper()} & want]
        found = {str(v).upper() for t in targets for v in (t.article_id, t.pmid, t.pmcid) if v}
        missing = sorted(want - found)
        if missing:
            log.warning("--only: not in the workbook: %s", ", ".join(missing))
    if a.limit:
        targets = targets[:a.limit]
    stages = tuple(x.strip() for x in a.stages.split(",") if x.strip())
    out = Ingestor(svc).run(targets, stages, a.force, a.allow_over_cap, workers=max(1, a.workers))
    if a.load_questions:
        from ..eval.questions import load_questions_into_db
        out["eval_questions"] = load_questions_into_db(svc, s.questions_file, s.questions_sheet,
                                                       a.excel or s.articles_excel, golden_file=s.golden_file)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
