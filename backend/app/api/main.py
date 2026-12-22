"""ResearchOS API + dashboards (FastAPI). Run: uvicorn app.api.main:app

Security model (kept from the previous dashboards; they can spend API budget and expose the corpus):
- HTTP Basic auth on everything except /healthz; password from DASHBOARD_PASSWORD. When deployed on
  Render (RENDER env var present) the app refuses to start without one.
- State-changing calls need the X-ROS-Request header (blocks cross-site form posts / CSRF).
- Strict Content-Security-Policy; the pages render untrusted text with textContent only.
- Upload size limits; one background job at a time.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..core import pricing
from ..db import mongo
from ..services import Services, get_services
from .jobs import JobRunner

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent.parent / "web" / "static"
MAX_UPLOAD = 10 * 1024 * 1024
MAX_PDF = 40 * 1024 * 1024
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
PMID_RE = re.compile(r"^(\d{1,9}|PMC\d{1,10}|doc_[0-9a-f]{12})$")  # PMID, PMCID or uploaded document id


class Filters(BaseModel):
    pmids: list[str] | None = Field(None, max_length=500)
    study_types: list[str] | None = None
    sections: list[str] | None = None
    year_from: int | None = None
    year_to: int | None = None
    full_text_only: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)
    filters: Filters | None = None
    use_graph: bool = True
    rerank: bool = True
    extra_coverage: bool = False
    conversation_id: str | None = Field(None, max_length=40)  # set for a follow-up question
    regenerate: bool = False  # ignore a stored answer to the same question
    force_refresh: bool = False  # explicit cache-bypass alias for regenerate


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    filters: Filters | None = None
    top_k: int = Field(15, ge=1, le=50)
    use_graph: bool = True
    rerank: bool = True


class IngestRequest(BaseModel):
    pmids: list[str] | None = Field(None, max_length=500)
    use_uploaded_excel: bool = True
    stages: list[str] = ["parse", "embed", "graph"]
    force: bool = False
    allow_over_cap: bool = False
    limit: int = Field(0, ge=0)
    workers: int = Field(3, ge=1, le=8)  # articles in parallel; 1 would make the dashboard 3x slower than the CLI


class CorpusCheckRequest(BaseModel):
    offline: bool = False


def _filters(f: Filters | None) -> dict:
    return f.model_dump(exclude_none=True) if f else {}


def create_app(svc: Services | None = None, password: str | None = None, require_password: bool | None = None,
               start_jobs: bool = True) -> FastAPI:
    svc = svc or get_services()
    if password is None:
        password = svc.settings.dashboard_password.get_secret_value()
    if require_password is None:
        require_password = bool(os.getenv("RENDER"))
    if require_password and not password:
        raise RuntimeError("DASHBOARD_PASSWORD must be set when deployed")
    if not password:
        log.warning("DASHBOARD_PASSWORD not set: API and dashboards are unauthenticated (local use only)")
    runner = JobRunner(svc)

    @asynccontextmanager
    async def lifespan(_app):
        if start_jobs:
            try:
                n = runner.mark_interrupted()
                if n:
                    log.warning("marked %d unfinished jobs as interrupted", n)
            except Exception as exc:
                log.error("MongoDB not reachable at startup: %s", type(exc).__name__)
        yield
        from ..core.tracing import flush
        flush()

    app = FastAPI(title="ResearchOS researchos-v2", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.svc, app.state.runner = svc, runner
    origins = [o.strip() for o in svc.settings.cors_origins.split(",") if o.strip()]
    if origins:  # only for a separately hosted frontend; never "*"
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True,
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type", "X-ROS-Request"])

    @app.exception_handler(Exception)
    async def readable_errors(request: Request, exc: Exception):
        log.exception("request failed: %s", request.url.path)
        msg, status = f"{type(exc).__name__}: {exc}", 500
        try:
            import anthropic
            if isinstance(exc, anthropic.APIStatusError):
                body = getattr(exc, "body", None) or {}
                detail = (body.get("error") or {}).get("message") if isinstance(body, dict) else None
                msg, status = f"Claude API error {exc.status_code}: {detail or exc}", 502
            elif isinstance(exc, anthropic.APIConnectionError):
                msg, status = "Could not reach the Claude API (network).", 502
        except Exception:
            pass
        try:
            from google.genai import errors as gerr
            if isinstance(exc, gerr.APIError):
                msg, status = f"Gemini API error {exc.code}: {exc.message or exc}", 502
        except Exception:
            pass
        return JSONResponse({"detail": msg[:500]}, status_code=status)

    @app.middleware("http")
    async def security(request: Request, call_next):
        if request.url.path != "/healthz" and password and request.method != "OPTIONS":
            auth, ok = request.headers.get("authorization", ""), False
            if auth.lower().startswith("basic "):
                try:
                    _, _, given = base64.b64decode(auth[6:]).decode("utf-8").partition(":")
                    ok = secrets.compare_digest(given.encode(), password.encode())
                except Exception:
                    ok = False
            if not ok:
                return Response("Authentication required", status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="ResearchOS", charset="UTF-8"'})
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-ros-request") != "1":
            return JSONResponse({"detail": "missing X-ROS-Request header"}, status_code=403)
        resp = await call_next(request)
        resp.headers.update({"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
                             "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY", "Cache-Control": "no-store"})
        return resp

    # ---------- pages ----------
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ingest")

    for page in ("ingest", "search", "eval"):
        app.add_api_route(f"/{page}", (lambda p=page: FileResponse(STATIC / f"{p}.html")), include_in_schema=False)

    @app.get("/healthz")
    def healthz():  # Render health check: process is up (no dependency calls)
        return {"ok": True}

    # ---------- health ----------
    @app.get("/api/health")
    def health():
        from ..db import neo4j
        out: dict[str, Any] = {"mongo": mongo.ping(), "neo4j": neo4j.ping()}
        s = svc.settings
        # one tiny embedding call (cached after the first time); the reranker is only built, not called,
        # because every rerank is a paid LLM call
        for name, fn in (("embedder", lambda: svc.embedder.embed(["health"], kind="query")),
                         ("reranker", lambda: svc.reranker.name)):
            try:
                fn()
                out[name] = True
            except Exception as exc:
                out[name] = f"error: {type(exc).__name__}"
        try:
            out["llm"] = svc.llm.ping()
        except Exception as exc:
            out["llm"] = f"error: {type(exc).__name__}"
        out["config"] = {"llm_provider": s.llm_provider, "answer_model": s.answer_model,
                         "extraction_model": s.extraction_model, "embed_model": s.embed_model, "embed_dim": s.embed_dim,
                         "rerank_backend": svc.settings.rerank_backend,
                         "rerank_model": svc.settings.effective_rerank_model if svc.settings.rerank_backend == "llm" else "none",
                         "mongodb_db": s.mongodb_db, "neo4j_instance": s.neo4j_instance_name,
                         "langsmith": bool(s.langsmith_api_key.get_secret_value()) and s.langsmith_tracing,
                         "langsmith_project": s.langsmith_project}
        out["ok"] = all(v is True for k, v in out.items() if k not in ("config",))
        return out

    # ---------- ask / search ----------
    @app.post("/api/ask")
    def ask(req: AskRequest):
        from ..generation import conversation as conv
        from ..generation.answer import answer_question
        filters = _filters(req.filters)
        thread = conv.get(svc.db, req.conversation_id) if req.conversation_id else None
        if req.conversation_id and not thread:
            raise HTTPException(404, "conversation not found")
        history = conv.history_for_prompt(svc.db, thread)
        out, cached = None, False
        key = None if history else conv.answer_cache_key(
            svc, req.question, filters, req.use_graph, req.rerank, req.extra_coverage)
        with pricing.track() as spend:  # every model call made for THIS question: tokens and cost per step
            if key and not (req.regenerate or req.force_refresh):
                out = conv.cached_answer(svc, key)
                cached = out is not None
            if out is None:
                standalone = conv.rewrite_followup(svc.llm, history, req.question)
                res = answer_question(svc, req.question, filters, use_graph=req.use_graph, rerank=req.rerank,
                                      history=history, standalone=standalone, extra_coverage=req.extra_coverage)
                out = asdict(res)
                if key and res.answer_id and not res.insufficient_evidence and res.answer.strip():
                    conv.remember_answer(svc, key, res.answer_id)
        usage = spend.summary()
        if cached:  # served from history: nothing was spent now; show what the original answer cost
            out["original_usage"] = out.pop("usage", None)
        elif out.get("answer_id"):
            from bson import ObjectId
            svc.db[mongo.ANSWERS].update_one({"_id": ObjectId(out["answer_id"])}, {"$set": {"usage": usage}})
        out["usage"] = usage
        out["question"] = req.question
        if out.get("answer_id"):
            out.update(conv.add_turn(svc.db, thread["_id"] if thread else None, req.question,
                                     out.get("standalone_question") or req.question, out["answer_id"], cached))
        out["cached"] = cached
        return out

    @app.get("/api/conversations")
    def conversations(limit: int = 30):
        from ..generation import conversation as conv
        return conv.list_conversations(svc.db, min(max(limit, 1), 100))

    @app.get("/api/conversations/{conv_id}")
    def conversation(conv_id: str):
        from ..generation import conversation as conv
        c = conv.load_conversation(svc.db, conv_id)
        if not c:
            raise HTTPException(404, "conversation not found")
        return c

    @app.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str):
        from ..generation import conversation as conv
        if not conv.delete_conversation(svc.db, conv_id):
            raise HTTPException(404, "conversation not found")
        return {"deleted": conv_id}

    @app.post("/api/search")
    def search(req: SearchRequest):
        from ..retrieval.pipeline import enrich_graph_facts, retrieve
        with pricing.track() as spend:
            r = retrieve(svc, req.query, _filters(req.filters), use_graph=req.use_graph, rerank=req.rerank,
                         top_k=req.top_k)
        keep = ("chunk_id", "pmid", "section", "section_title", "study_type", "year", "text", "rerank_score",
                "rerank_score_source", "score", "article_title", "article_full_text", "full_article")
        return {"chunks": [{k: c.get(k) for k in keep} for c in r.chunks], "mode": r.mode,
                "full_article_pmids": r.full_article_pmids, "context_tokens": r.context_tokens,
                "off_topic": r.off_topic,
                "graph_facts": enrich_graph_facts(svc, r.graph.get("facts", [])[:25]), "usage": spend.summary(),
                "retrieval_debug": {"timings": r.timings, "full_article_pmids": r.full_article_pmids,
                                    "context_tokens": r.context_tokens, "context_chunks": len(r.chunks),
                                    "pmids_pre_rerank": r.pmids_pre_rerank,
                                    "pmids_post_rerank": r.pmids_post_rerank, "pmids_without_graph": r.pmids_without_graph,
                                    "rerank_backend": svc.settings.rerank_backend,
                                    "rerank_model": svc.settings.effective_rerank_model if svc.settings.rerank_backend == "llm" else "none",
                                    "rerank_top_k": svc.settings.rerank_top_k,
                                    "rerank_requested": req.rerank,
                                    "rerank_status": r.rerank_status}}

    # ---------- articles ----------
    @app.get("/api/articles")
    def articles(status: str | None = None, q: str | None = None, limit: int = 50, offset: int = 0):
        flt: dict[str, Any] = {}
        if status:
            flt["ingest_status"] = status
        if q:
            flt["$or"] = [{"title": {"$regex": re.escape(q[:100]), "$options": "i"}}, {"_id": q.strip()}]
        cur = svc.db[mongo.ARTICLES].find(flt, {"abstract": 0, "authors": 0, "mesh_terms": 0}).sort("source_row", 1)
        return {"total": svc.db[mongo.ARTICLES].count_documents(flt),
                "items": list(cur.skip(max(offset, 0)).limit(min(max(limit, 1), 200)))}

    @app.get("/api/articles/{pmid}")
    def article(pmid: str):
        if not PMID_RE.match(pmid):
            raise HTTPException(400, "bad id")
        a = svc.db[mongo.ARTICLES].find_one({"_id": pmid})
        if not a:
            raise HTTPException(404, "not found")
        a["chunks"] = list(svc.db[mongo.CHUNKS].find({"pmid": pmid}, {"embedding": 0}).sort("order", 1))
        return a

    # ---------- graph ----------
    @app.get("/api/graph/entity/{entity_id:path}")
    def entity(entity_id: str, limit: int = 100):
        from ..graph import queries
        rows = svc.graph_read(queries.NEIGHBOURHOOD, id=entity_id[:200], limit=min(max(limit, 1), 300))
        if not rows:
            raise HTTPException(404, "not found")
        return rows[0]

    @app.get("/api/graph/search")
    def entity_search(q: str, limit: int = 20):
        from ..graph import queries
        lq = queries.lucene_terms([q[:100]])
        return svc.graph_read(queries.FIND_ENTITIES, q=lq, limit=min(max(limit, 1), 50)) if lq else []

    # ---------- stats ----------
    @app.get("/api/stats")
    def stats():
        from ..ingestion.pipeline import Ingestor
        out = Ingestor(svc).summary()
        up = runner.latest_upload("articles")
        out["articles_workbook"] = {"name": up["name"], "uploaded": up["created_at"]} if up else None
        qup = runner.latest_upload("questions")
        out["questions_workbook"] = {"name": qup["name"], "uploaded": qup["created_at"]} if qup else None
        out["eval_questions"] = svc.db[mongo.EVAL_QUESTIONS].count_documents({})
        out["max_articles"] = svc.settings.max_articles
        pipeline = [{"$unwind": "$study_types"}, {"$group": {"_id": "$study_types", "n": {"$sum": 1}}}]
        out["articles_by_study_type"] = {d["_id"]: d["n"] for d in svc.db[mongo.ARTICLES].aggregate(pipeline)}
        return out

    # ---------- uploads ----------
    async def _read_upload(file: UploadFile, pdf: bool = False) -> bytes:
        raw = await file.read(MAX_UPLOAD + 1)
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "file larger than 10 MB")
        if pdf and not raw.startswith(b"%PDF"):
            raise HTTPException(415, "expected a PDF")
        if not pdf and not raw.startswith(b"PK"):
            raise HTTPException(415, "expected an .xlsx workbook")
        return raw

    @app.post("/api/uploads/pdfs")
    async def upload_pdfs(files: list[UploadFile] = File(...)):
        """Article PDFs for papers with no open-access full text. Each is tied to one article by its PMID,
        taken from the file name or, failing that, from a PMID or DOI printed in the PDF itself."""
        from ..ingestion import pdf_store
        if len(files) > 50:
            raise HTTPException(400, "upload at most 50 PDFs at a time")
        out = []
        for f in files:
            raw = await f.read()
            name = Path(f.filename or "file.pdf").name[:120]
            if not raw.startswith(b"%PDF"):
                out.append({"name": name, "ok": False, "reason": "not a PDF"})
                continue
            if len(raw) > 40 * 1024 * 1024:
                out.append({"name": name, "ok": False, "reason": "larger than 40 MB"})
                continue
            pmid, how = pdf_store.identify(name, raw, svc.resolver)
            if not pmid:
                out.append({"name": name, "ok": False, "reason": how})
                continue
            pdf_store.save(svc.db, pmid, name, raw)
            known = svc.db[mongo.ARTICLES].find_one({"_id": pmid}, {"full_text_source": 1})
            out.append({"name": name, "ok": True, "pmid": pmid, "identified_by": how,
                        "in_corpus": bool(known),
                        "already_full_text": bool(known and known.get("full_text_source") == "europepmc")})
        saved = [r["pmid"] for r in out if r.get("ok")]
        return {"results": out, "saved": saved,
                "note": "run ingestion for these articles to turn the PDFs into chunks, embeddings and graph entries"}

    # ---------- standalone documents: any PDF, no PMID needed ----------
    @app.post("/api/uploads/documents")
    async def upload_documents(files: list[UploadFile] = File(...), ingest_now: bool = Form(True)):
        """Your own PDFs. Each is filed under its PMID when one can be found (file named <PMID>.pdf or
        <PMCID>.pdf, a PMID printed in the PDF, or its DOI resolved through NCBI): PubMed then supplies the
        title, journal, year and MeSH terms, and the text still comes from your PDF. A PDF with no PMID becomes
        a document `doc_<sha256[:12]>`. Unless ingest_now=false, one job parses, chunks, embeds and graphs them."""
        from ..ingestion import pdf_store
        from ..ingestion.estimate import estimate_pdf
        from ..ingestion.pipeline import Ingestor
        if len(files) > 50:
            raise HTTPException(400, "upload at most 50 PDFs at a time")
        out = []
        for f in files:
            raw = await f.read(MAX_PDF + 1)
            name = Path(f.filename or "file.pdf").name[:120]
            if not raw.startswith(b"%PDF"):
                out.append({"name": name, "ok": False, "reason": "not a PDF"})
                continue
            if len(raw) > MAX_PDF:
                out.append({"name": name, "ok": False, "reason": f"larger than {MAX_PDF // (1024 * 1024)} MB"})
                continue
            try:
                pmid, how = pdf_store.identify(name, raw, svc.resolver)
            except Exception as exc:  # NCBI unreachable: still accept the PDF, just without a PMID
                pmid, how = None, f"PMID lookup failed ({type(exc).__name__})"
            sha_id = pdf_store.doc_id_for(raw)
            if pmid and pdf_store.is_own_upload(svc.db, sha_id) and not runner.busy:
                Ingestor(svc).delete_document(sha_id)  # same file uploaded earlier without a PMID: replace it
            doc_id, title = pdf_store.save_document(svc.db, raw, name, doc_id=pmid,
                                                    identified_by=how if pmid else "")
            out.append({"name": name, "ok": True, "doc_id": doc_id, "pmid": pmid, "title": title,
                        "identified_by": how if pmid else f"no PMID ({how})",
                        "estimated_cost_usd": estimate_pdf(raw, svc.settings)})
        ids = list(dict.fromkeys(r["doc_id"] for r in out if r.get("ok")))
        job_id = None
        if ids and ingest_now:
            job_id = ingest(IngestRequest(pmids=ids, force=True, workers=min(3, len(ids))))["job_id"]
        return {"results": out, "doc_ids": ids, "job_id": job_id,
                "estimated_cost_usd": round(sum(r.get("estimated_cost_usd") or 0 for r in out), 4)}

    @app.get("/api/documents")
    def list_documents():
        from ..ingestion import pdf_store
        docs = pdf_store.stored_documents(svc.db)
        arts = {a["_id"]: a for a in svc.db[mongo.ARTICLES].find(
            {"_id": {"$in": [d["doc_id"] for d in docs]}}, {"ingest_status": 1, "error": 1, "study_types": 1})}
        for d in docs:
            a = arts.get(d["doc_id"], {})
            d.update(status=a.get("ingest_status", "uploaded"), error=a.get("error"), study_types=a.get("study_types", []),
                     chunks=svc.db[mongo.CHUNKS].count_documents({"pmid": d["doc_id"]}))
        return {"documents": docs}

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        from ..ingestion import pdf_store
        from ..ingestion.pipeline import Ingestor
        if not PMID_RE.match(doc_id):
            raise HTTPException(400, "not a document id or PMID")
        if not pdf_store.is_own_upload(svc.db, doc_id) and not pdf_store.is_doc_id(doc_id):
            raise HTTPException(404, "no uploaded PDF with that id (workbook articles are not deleted here)")
        if runner.busy:
            raise HTTPException(409, "a job is running; delete once it has finished")
        out = Ingestor(svc).delete_document(doc_id)
        if not out["article"] and not out["pdf"]:
            raise HTTPException(404, "no such document")
        return out

    @app.get("/api/pdfs")
    def list_pdfs():
        """Every article that has a PDF, from either source, so the list matches the count on the button."""
        from ..ingestion import pdf_store
        rows = pdf_store.stored(svc.db)
        seen = {r["pmid"] for r in rows}
        for r in rows:
            r["source"] = "uploaded"
        folder = Path(svc.settings.pdf_dir)
        if folder.is_dir():
            for f in sorted(folder.glob("*.pdf")):
                if f.stem not in seen:
                    rows.append({"pmid": f.stem, "name": f.name, "bytes": f.stat().st_size, "source": "pdfs folder"})
        known = {a["_id"]: a.get("full_text_source") for a in
                 svc.db[mongo.ARTICLES].find({"_id": {"$in": [r["pmid"] for r in rows]}},
                                             {"full_text_source": 1})}
        for r in rows:
            r["in_corpus"] = r["pmid"] in known
            r["already_from_pdf"] = known.get(r["pmid"]) == "user_pdf"
        return {"pdfs": rows}

    @app.delete("/api/pdfs/{pmid}")
    def delete_pdf(pmid: str):
        from ..ingestion import pdf_store
        if not pdf_store.remove(svc.db, pmid):
            raise HTTPException(404, "no uploaded PDF for that article")
        return {"deleted": pmid}

    @app.post("/api/uploads/{kind}")
    async def upload(kind: str, file: UploadFile = File(...)):
        if kind not in ("articles", "questions", "golden"):
            raise HTTPException(400, "kind must be articles, questions or golden")
        raw = await _read_upload(file, pdf=kind == "golden")
        name = Path(file.filename or f"{kind}.xlsx").name[:120]
        runner.save_upload(name, raw, kind)
        path = runner.upload_path(kind, "")
        if kind == "golden":
            from ..eval.golden import read_golden
            try:
                g = read_golden(path)
            except Exception as exc:
                raise HTTPException(422, f"could not read expected answers: {exc}") from exc
            return {"name": name, "sheet": "expected answers", "rows": len(g), "mapping": {}}
        from ..ingestion.excel_loader import load_articles, load_questions
        try:
            t, rows = (load_articles if kind == "articles" else load_questions)(path)
        except Exception as exc:
            raise HTTPException(422, f"could not read workbook: {exc}") from exc
        return {"name": name, "sheet": t.sheet, "rows": len(rows),
                "mapping": {k: [t.headers[i] for i in v] for k, v in t.mapping.items()}}

    # ---------- jobs: corpus check, ingest, eval ----------
    @app.post("/api/corpus-check", status_code=202)
    def corpus_check(req: CorpusCheckRequest):
        def work(job_id: str):
            from ..ingestion.corpus_check import run
            path = runner.upload_path("articles", svc.settings.articles_excel)
            runner.update(job_id, log_line=f"checking {Path(path).name} ({'offline' if req.offline else 'live'})")
            summary = run(path, offline=req.offline, settings=svc.settings)
            runner.update(job_id, done_inc=1, log_line=f"status counts {summary['by_status']}")
            return summary
        return {"job_id": runner.submit("corpus_check", req.model_dump(), work)}

    @app.post("/api/ingest", status_code=202)
    def ingest(req: IngestRequest):
        from ..ingestion.corpus_check import CorpusEntry
        from ..ingestion.pipeline import Ingestor, OverCapError, targets_from_excel
        if req.pmids:
            bad = [p for p in req.pmids if not PMID_RE.match(p.strip())]
            if bad:
                raise HTTPException(400, f"not PMIDs/PMCIDs: {bad[:5]}")
            targets = [CorpusEntry(i, None, None, p if (p.isdigit() or p.startswith("doc_")) else None,
                                   p if p.startswith("PMC") else None, None,
                                   None, "none", "pending", None, [], None, "api") for i, p in enumerate(req.pmids, 1)]
        else:
            try:
                path = runner.upload_path("articles", svc.settings.articles_excel)
            except FileNotFoundError as exc:
                raise HTTPException(400, f"{exc} (or upload PDFs under 'Your own PDFs')") from exc
            targets = targets_from_excel(path, svc.settings.articles_sheet, svc)
        if req.limit:
            targets = targets[:req.limit]
        if len(targets) > svc.settings.max_articles and not req.allow_over_cap:
            raise HTTPException(409, f"{len(targets)} articles but MAX_ARTICLES={svc.settings.max_articles}")

        def work(job_id: str):
            runner.update(job_id, total=min(len(targets), svc.settings.max_articles))
            ing = Ingestor(svc, log_fn=lambda m: runner.update(job_id, log_line=m))

            def progress(st):
                runner.update(job_id, done_inc=0 if st.get("error") else 1, failed_inc=1 if st.get("error") else 0)
            try:
                return ing.run(targets, tuple(req.stages), req.force, req.allow_over_cap, progress=progress,
                               workers=req.workers)
            except OverCapError as exc:
                raise RuntimeError(str(exc)) from exc
        return {"job_id": runner.submit("ingest", {**req.model_dump(exclude={"pmids"}), "articles": len(targets)}, work)}

    @app.post("/api/eval/questions", status_code=202)
    def load_eval_questions():
        def work(job_id: str):
            from ..eval.questions import load_questions_into_db
            q = runner.upload_path("questions", svc.settings.questions_file)
            try:
                a = runner.upload_path("articles", svc.settings.articles_excel)
            except FileNotFoundError:
                a = None
            try:
                gold = runner.upload_path("golden", svc.settings.golden_file)
            except FileNotFoundError:
                gold = None
            out = load_questions_into_db(svc, q, svc.settings.questions_sheet, a, golden_file=gold)
            runner.update(job_id, done_inc=1, log_line=str(out))
            return out
        return {"job_id": runner.submit("eval_questions", {}, work)}

    @app.post("/api/eval/run", status_code=202)
    def run_eval():
        def work(job_id: str):
            from ..eval import run_eval as ev
            qs = list(svc.db[mongo.EVAL_QUESTIONS].find({}).sort("source_row", 1))
            if not qs:
                raise RuntimeError("no eval questions loaded")
            s = svc.settings
            runner.update(job_id, total=len(qs))
            meta = {"mode": "dashboard", "llm_provider": s.llm_provider, "answer_model": s.answer_model,
                    "embed_model": s.embed_model,
                    "rerank_model": s.effective_rerank_model if s.rerank_backend == "llm" else "none"}
            ask = ev.in_process_ask(svc=svc)
            if s.langsmith_api_key.get_secret_value():
                from ..eval.langsmith_eval import run_experiment
                rows, url = run_experiment(qs, ask, s, llm=svc.llm, prefix="researchos-v2-dashboard", metadata=meta)
                meta["langsmith_experiment"] = url
                runner.update(job_id, done_inc=len(qs), log_line=f"LangSmith experiment: {url or 'see LangSmith'}")
            else:
                rows = []
                for q in qs:  # one at a time so progress shows in the dashboard
                    rows += ev.evaluate([q], ask)
                    runner.update(job_id, done_inc=1, log_line=f"{q['q_id']}: {rows[-1].get('latency_s')}s")
            agg = ev.aggregate(rows)
            xlsx, md = ev.write_report(rows, agg, Path(s.reports_dir), any(q.get("expected_pmids") for q in qs), meta)
            from datetime import datetime
            svc.db[mongo.EVAL_RUNS].insert_one({"created_at": datetime.now(UTC), "meta": meta, "aggregate": agg,
                                                "rows": rows, "report": xlsx.name})
            return {**agg, "langsmith_experiment": meta.get("langsmith_experiment")}
        return {"job_id": runner.submit("eval", {}, work)}

    @app.get("/api/eval/runs")
    def eval_runs(limit: int = 10):
        runs = list(svc.db[mongo.EVAL_RUNS].find({}, {"rows.answer": 0}).sort("created_at", -1).limit(min(limit, 50)))
        for r in runs:
            r["_id"] = str(r["_id"])
        return runs

    @app.get("/api/ingest")
    def jobs(limit: int = 20):
        return {"jobs": runner.list(min(max(limit, 1), 100)), "busy": runner.busy}

    @app.get("/api/ingest/{job_id}")
    def job(job_id: str):
        j = runner.get(job_id)
        if not j:
            raise HTTPException(404, "not found")
        return j

    # ---------- reports ----------
    @app.get("/api/reports/{name}")
    def report(name: str):
        if not re.fullmatch(r"(corpus_check|eval_\d{4}-\d{2}-\d{2})\.(xlsx|md)", name):
            raise HTTPException(400, "bad report name")
        p = Path(svc.settings.reports_dir) / name
        if not p.exists():
            raise HTTPException(404, "not generated yet")
        return FileResponse(p, filename=name)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def _default_app() -> FastAPI:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app()


app = _default_app() if os.getenv("ROS_WEB_AUTOCREATE", "1") == "1" else None
