"""researchos-v2: API models (Gemini embeddings, LLM reranker, Gemini LLM), the guard against the old
researchoscv instances, standalone PDF documents, cost tracking and LangSmith tracing. No network: every
provider client here is a fake."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from test_api import AUTH, client, wait_job  # noqa: F401  (fixtures)

from app.core import pricing
from app.core.config import Settings

# ---------------------------------------------------------------- settings + guard


def test_defaults_are_the_low_cost_api_models():
    s = Settings(_env_file=None)
    assert (s.llm_provider, s.claude_model, s.extraction_model) == ("anthropic", "claude-haiku-5-5", "claude-haiku-5-5")
    assert (s.embed_backend, s.embed_model, s.embed_dim) == ("gemini", "gemini-embedding-2", 768)
    assert s.rerank_backend == "llm" and s.effective_rerank_model == "claude-haiku-5-5"
    assert s.mongodb_db == "researchos_v2" and s.neo4j_instance_name == "researchos-v2"
    assert s.articles_excel == "" and s.questions_file == "" and s.golden_file == ""  # nothing ingests by default


def test_gemini_provider_switches_every_llm_role():
    s = Settings(_env_file=None, llm_provider="gemini", gemini_model="gemini-x-lite")
    assert s.answer_model == s.extraction_model == s.effective_rerank_model == "gemini-x-lite"


@pytest.mark.parametrize("field,value", [
    ("mongodb_db", "researchoscv"),
    ("mongodb_uri", "mongodb+srv://app:<password>@researchoscv.abcd.mongodb.net/"),
    ("neo4j_instance_name", "researchoscv"),
    ("neo4j_database", "research_os_cv"),
])
def test_refuses_the_old_researchoscv_instances(field, value):
    s = Settings(_env_file=None, **{field: value})
    with pytest.raises(RuntimeError, match="researchoscv"):
        s.assert_new_instances()


def test_refuses_listed_old_hosts_and_accepts_new_instances():
    s = Settings(_env_file=None, neo4j_uri="neo4j+s://3a217b08.databases.neo4j.io", old_instance_hosts="3a217b08")
    with pytest.raises(RuntimeError, match="NEO4J_URI"):
        s.assert_new_instances()
    Settings(_env_file=None, neo4j_uri="neo4j+s://77ffee00.databases.neo4j.io",
             old_instance_hosts="3a217b08").assert_new_instances()


def test_context_budget_stays_under_the_haiku_long_prompt_tier():
    with pytest.raises(ValueError, match="CONTEXT_TOKEN_BUDGET"):
        Settings(_env_file=None, context_token_budget=95000)


# ---------------------------------------------------------------- pricing


def test_pricing_tiers_overrides_and_tracking(monkeypatch):
    assert pricing.cost("claude-haiku-5-5", 50_000, 50_000) == pytest.approx(0.03)  # $0.10 / $0.50 per 1M
    assert pricing.cost("claude-haiku-5-5", 200_000, 0) == pytest.approx(0.10)  # long-prompt tier: $0.50/M
    assert pricing.cost("unknown-model", 10) is None
    monkeypatch.setenv("MODEL_PRICES", '{"gemini-x-lite": [0.1, 0.4]}')
    assert pricing.cost("gemini-x-lite", 1_000_000, 1_000_000) == pytest.approx(0.5)
    before = pricing.meter.total
    with pricing.track() as t:
        pricing.record("claude-haiku-5-5", 10_000, 1_000)
    assert t.total == pytest.approx(0.0015) and pricing.meter.total - before == pytest.approx(0.0015)


# ---------------------------------------------------------------- embeddings


class FakeGenai:
    def __init__(self, dim=768):
        self.calls: list[dict] = []
        self.dim = dim
        self.models = self

    def embed_content(self, model, contents, config):
        from google.genai import types
        # like the real gemini-embedding-2: a plain list of strings is merged into ONE embedding
        n = len(contents) if all(isinstance(c, types.Content) for c in contents) else 1
        texts = [c.parts[0].text if isinstance(c, types.Content) else c for c in contents]
        self.calls.append({"model": model, "n": n, "task": config.task_type, "texts": texts,
                           "dim": config.output_dimensionality})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(i + 1)] * self.dim) for i in range(n)])


def test_gemini_embedder_one_vector_per_text_and_task_prefixes():
    from app.ingestion.pipeline import embed_header
    from app.models_ml.embedder import GeminiEmbedder
    fake = FakeGenai(768)
    e = GeminiEmbedder("", "gemini-embedding-2", 768, batch_size=2, client=fake)
    doc = embed_header("A | Title", {"section": "results", "section_title": "Results"}) + "chunk text"
    vecs = e.embed([doc, "b", "c"], kind="document")
    assert len(vecs) == 3 and all(len(v) == 768 for v in vecs)  # 16 chunks -> 16 vectors, not 1
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9) for v in vecs)
    assert [c["n"] for c in fake.calls] == [2, 1]
    assert {c["task"] for c in fake.calls} == {None}  # gemini-embedding-2 takes no task_type
    assert {c["dim"] for c in fake.calls} == {768}
    assert fake.calls[0]["texts"] == ["title: A / Title | text: [Results] chunk text", "title: none | text: b"]
    e.embed(["question?"], kind="query")
    assert fake.calls[-1]["texts"] == ["task: question answering | query: question?"]


def _quota_error(delay="7s"):
    from google.genai import errors
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}] if delay else []
    return errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED",
                                              "details": details}})


def test_gemini_embedder_waits_out_rate_limits_then_gives_a_clear_error():
    from app.models_ml.embedder import GeminiEmbedder
    fake, slept = FakeGenai(768), []
    real = fake.embed_content
    fails = {"n": 2}

    def flaky(model, contents, config):
        if fails["n"]:
            fails["n"] -= 1
            raise _quota_error("7s")
        return real(model, contents, config)
    fake.embed_content = flaky
    e = GeminiEmbedder("", "gemini-embedding-2", 768, client=fake, sleep=slept.append)
    assert len(e.embed(["a", "b"])) == 2 and slept == [7.0, 7.0]  # waited as Gemini asked, then succeeded

    def always(model, contents, config):
        raise _quota_error(None)
    fake.embed_content = always
    e = GeminiEmbedder("", "gemini-embedding-2", 768, client=fake, max_wait_s=30, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="(?i)enable billing"):
        e.embed(["a"])


def test_gemini_embedder_checks_the_dimension():
    from app.models_ml.embedder import GeminiEmbedder
    e = GeminiEmbedder("", "gemini-embedding-2", 768, client=FakeGenai(3072))
    with pytest.raises(RuntimeError, match="EMBED_DIM=768"):
        e.embed(["a"])


def test_cached_embedder_pays_for_each_text_once(svc):
    from app.db import mongo
    from app.models_ml.embedder import CachedEmbedder, HashEmbedder

    class Counting(HashEmbedder):
        n = 0

        def embed(self, texts, *, kind="document"):
            Counting.n += len(texts)
            return super().embed(texts, kind=kind)

    c = CachedEmbedder(Counting(64), svc.db[mongo.EMBED_CACHE])
    first = c.embed(["alpha", "beta", "alpha"])
    assert Counting.n == 2  # duplicates within one call are embedded once
    again = c.embed(["beta", "alpha", "gamma"])
    assert Counting.n == 3  # stored as float32, so compare approximately
    assert again[0] == pytest.approx(first[1], abs=1e-6) and again[1] == pytest.approx(first[0], abs=1e-6)
    assert c.embed(["alpha"], kind="query") and Counting.n == 4  # query vectors are cached separately


# ---------------------------------------------------------------- reranker


class ScoringLLM:
    extraction_model = answer_model = "fake-haiku"

    def __init__(self, scores=None, fail=False):
        self.scores, self.fail, self.calls = scores or {}, fail, []

    def structured(self, system, user, *, tool_name, schema, max_tokens=4000, model=None):
        self.calls.append((tool_name, model, user))
        if self.fail:
            raise RuntimeError("API down")
        return {"scores": [{"id": i, "score": s} for i, s in self.scores.items()]}


def test_llm_reranker_orders_by_score_and_caches():
    from app.models_ml.reranker import LLMReranker
    llm = ScoringLLM({0: 2, 1: 9, 2: 5})
    r = LLMReranker(llm, "fake-haiku", chunk_tokens=50)
    docs = ["unrelated text", "empagliflozin reduced fibrosis", "background " * 500]
    scores = r.score("does empagliflozin reduce fibrosis?", docs)
    assert sorted(range(3), key=lambda i: -scores[i]) == [1, 2, 0]
    assert llm.calls[0][0] == "rerank_scores" and llm.calls[0][1] == "fake-haiku"
    assert len(llm.calls[0][2].split()) < 200  # long passages are clipped before they are sent
    r.score("does empagliflozin reduce fibrosis?", docs)
    assert len(llm.calls) == 1  # second time comes from the cache


def test_llm_reranker_sinks_skipped_ids_and_falls_back_on_failure():
    from app.models_ml.reranker import LLMReranker, TracedReranker
    scores = LLMReranker(ScoringLLM({0: 3}), "m").score("q", ["a", "b"])
    assert scores[0] > scores[1]
    fb = TracedReranker(LLMReranker(ScoringLLM(fail=True), "m")).score("q", ["a", "b", "c"])
    assert fb == [0.0, -1.0, -2.0]  # fused order kept, question still answered


# ---------------------------------------------------------------- Gemini LLM


def _gemini_llm(text, finish="STOP"):
    from app.core.llm import GeminiLLM
    llm = GeminiLLM.__new__(GeminiLLM)
    from google.genai import types
    llm._types = types
    resp = SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))],
                           usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20,
                                                          thoughts_token_count=0))
    seen = {}

    def generate_content(model, contents, config):
        seen.update(model=model, config=config)
        return resp
    llm._c = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    llm.answer_model = llm.extraction_model = "gemini-x-lite"
    llm.answer_temperature = 0.2
    return llm, seen


def test_gemini_llm_structured_json_and_errors():
    from app.core.llm import OutputTruncated, StructuredOutputMissing
    llm, seen = _gemini_llm('{"in_scope": true}')
    schema = {"type": "object", "properties": {"in_scope": {"type": "boolean"}}}
    assert llm.structured("sys", "q", tool_name="question_scope", schema=schema) == {"in_scope": True}
    assert seen["config"].response_mime_type == "application/json" and seen["config"].response_json_schema == schema
    assert seen["config"].temperature == 0.0  # Gemini still takes temperature: deciding calls run at 0
    llm, _ = _gemini_llm('{"in_scope": tr', finish="MAX_TOKENS")
    with pytest.raises(OutputTruncated):
        llm.structured("sys", "q", tool_name="question_scope", schema=schema)
    llm, _ = _gemini_llm("sorry, no JSON")
    with pytest.raises(StructuredOutputMissing):
        llm.structured("sys", "q", tool_name="question_scope", schema=schema)
    llm, _ = _gemini_llm("plain answer")
    assert llm.complete("sys", "q") == "plain answer"


# ---------------------------------------------------------------- tracing


def test_tracing_is_a_no_op_without_a_langsmith_key():
    from app.core import tracing
    tracing.client.cache_clear()
    with tracing.span("x", a=1) as sp:
        sp.update(metadata={"b": 2})
    with tracing.generation("y", "claude-haiku-5-5") as g:
        g.update(usage_details={"input": 1, "output": 1})
    assert tracing.current_trace_id() is None
    tracing.flush()


# ---------------------------------------------------------------- standalone PDFs


def _real_pdf(title="Empagliflozin and cardiac fibrosis in a test model") -> bytes:
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    lines = [title, "", "Abstract", "Empagliflozin reduced cardiac fibrosis in TAC mice in this synthetic test.",
             "", "Methods", "Mice underwent transverse aortic constriction and received empagliflozin daily.",
             "", "Results", "Fibrosis area fell by 40 percent compared with vehicle in treated mice.",
             "Collagen deposition was lower and ejection fraction was preserved."]
    page.insert_text((72, 72), "\n".join(lines), fontsize=10)
    doc.set_metadata({"title": title})
    return doc.tobytes()


def test_own_pdf_upload_ingests_without_pubmed_and_can_be_deleted(client, svc):  # noqa: F811
    from app.db import mongo
    from app.ingestion import pdf_store
    epmc_calls: list = []
    real_meta = svc.epmc.metadata
    svc.epmc.metadata = lambda *a, **k: (epmc_calls.append((a, k)), real_meta(*a, **k))[1]
    data = _real_pdf()
    r = client.post("/api/uploads/documents", headers=AUTH, files=[
        ("files", ("my paper.pdf", data, "application/pdf")),
        ("files", ("notes.txt", b"hello", "text/plain")),
    ])
    assert r.status_code == 200, r.text
    body = r.json()
    doc_id = body["doc_ids"][0]
    assert pdf_store.is_doc_id(doc_id) and doc_id == pdf_store.doc_id_for(data)
    ok = {x["name"]: x for x in body["results"]}
    assert ok["my paper.pdf"]["title"].startswith("Empagliflozin") and ok["notes.txt"]["ok"] is False
    assert body["job_id"]
    job = wait_job(client, body["job_id"])
    assert job["status"] == "done", job
    art = svc.db[mongo.ARTICLES].find_one({"_id": doc_id})
    assert art["source"] == "upload" and art["full_text_source"] == "user_pdf"
    assert svc.db[mongo.CHUNKS].count_documents({"pmid": doc_id}) > 0
    assert svc.db[mongo.CHUNKS].count_documents({"pmid": doc_id, "embedding": None}) == 0
    assert epmc_calls == []  # a PDF without a PMID is never looked up in Europe PMC

    listed = client.get("/api/documents", headers=AUTH).json()["documents"]
    assert listed[0]["doc_id"] == doc_id and listed[0]["chunks"] > 0

    # same file again -> same document, not a second copy
    again = client.post("/api/uploads/documents", headers=AUTH,
                        files=[("files", ("renamed.pdf", data, "application/pdf"))], data={"ingest_now": "false"})
    assert again.json()["doc_ids"] == [doc_id] and again.json()["job_id"] is None
    assert len(client.get("/api/documents", headers=AUTH).json()["documents"]) == 1

    d = client.delete(f"/api/documents/{doc_id}", headers=AUTH)
    assert d.status_code == 200, d.text
    assert svc.db[mongo.ARTICLES].count_documents({"_id": doc_id}) == 0
    assert svc.db[mongo.CHUNKS].count_documents({"pmid": doc_id}) == 0
    assert any("DETACH DELETE" in w[0] for w in svc.fake_graph.writes)
    assert client.delete(f"/api/documents/{doc_id}", headers=AUTH).status_code == 404
    assert client.delete("/api/documents/123456", headers=AUTH).status_code == 404  # not an upload of yours
    assert client.delete("/api/documents/not-an-id", headers=AUTH).status_code == 400


def test_own_pdf_with_a_pmid_is_filed_and_cited_by_pmid(client, svc, monkeypatch):  # noqa: F811
    """Your PDF of PubMed article 900002: id = PMID, metadata from PubMed, text from YOUR PDF (not PMC's XML)."""
    from app.db import mongo
    from app.ingestion import pdf_store
    data = _real_pdf("Some first line of the PDF that is not the real title")
    # uploaded once under an unhelpful name -> doc_ id
    first = client.post("/api/uploads/documents", headers=AUTH, data={"ingest_now": "false"},
                        files=[("files", ("scan.pdf", data, "application/pdf"))]).json()
    assert first["doc_ids"] == [pdf_store.doc_id_for(data)]
    # the same file named by its PMID -> filed as 900002 and the doc_ copy is replaced
    r = client.post("/api/uploads/documents", headers=AUTH,
                    files=[("files", ("900002.pdf", data, "application/pdf"))]).json()
    assert r["doc_ids"] == ["900002"] and r["results"][0]["identified_by"] == "file name"
    assert wait_job(client, r["job_id"])["status"] == "done"
    art = svc.db[mongo.ARTICLES].find_one({"_id": "900002"})
    assert art["title"].startswith("Synthetic study: empagliflozin")       # PubMed metadata
    assert art["journal"] == "Synthetic Journal of Cardiology" and art["year"] == 2024
    assert art["full_text_source"] == "user_pdf" and art["source"] == "upload"  # but YOUR text, not PMC XML
    assert all(c["chunk_id"].startswith("900002:") for c in svc.db[mongo.CHUNKS].find({"pmid": "900002"}))
    ids = [d["doc_id"] for d in client.get("/api/documents", headers=AUTH).json()["documents"]]
    assert ids == ["900002"]
    assert client.delete("/api/documents/900002", headers=AUTH).status_code == 200
    assert svc.db[mongo.ARTICLES].count_documents({"_id": "900002"}) == 0


def test_ingest_without_a_workbook_is_a_clear_400(client):  # noqa: F811
    r = client.post("/api/ingest", headers=AUTH, json={})
    assert r.status_code == 400 and "upload" in r.json()["detail"]


def test_job_budget_cap_stops_new_articles(svc, monkeypatch):
    from app.ingestion.corpus_check import CorpusEntry
    from app.ingestion.pipeline import Ingestor
    svc.settings.max_job_cost_usd = 0.01
    ing = Ingestor(svc)
    ing._spend_start = pricing.meter.total - 1.0  # pretend this job already spent $1
    t = CorpusEntry(1, None, None, "900001", None, None, None, "none", "pending", None, [], None, "api")
    assert "MAX_JOB_COST_USD" in ing._safe_run_one(t, ("parse",), False)["skipped"]


# ---------------------------------------------------------------- LangSmith evals (fake LangSmith client)


class FakeLS:
    def __init__(self):
        self.examples: list[SimpleNamespace] = []
        self.ds = SimpleNamespace(id="ds1")

    def has_dataset(self, dataset_name):
        return bool(self.examples)

    def read_dataset(self, dataset_name):
        return self.ds

    def create_dataset(self, name, description=""):
        self.name = name
        return self.ds

    def list_examples(self, dataset_id=None, dataset_name=None):
        return list(self.examples)

    def create_examples(self, dataset_id, examples):
        for e in examples:
            self.examples.append(SimpleNamespace(id=f"e{len(self.examples)}", **e))

    def update_example(self, eid, inputs, outputs, metadata):
        ex = next(e for e in self.examples if e.id == eid)
        ex.inputs, ex.outputs, ex.metadata = inputs, outputs, metadata

    def read_project(self, project_name):
        return SimpleNamespace(url=f"https://smith.langchain.com/o/x/projects/p/{project_name}")


def fake_evaluate(target, data, evaluators, experiment_prefix, metadata, client, max_concurrency):  # noqa: F811
    out = []
    for ex in data:
        run = SimpleNamespace(outputs=target(ex.inputs))
        results = []
        for ev in evaluators:
            for r in ev(run, ex)["results"]:
                results.append(SimpleNamespace(key=r["key"], score=r["score"]))
        out.append({"run": run, "evaluation_results": {"results": results}})
    return type("Results", (), {"__iter__": lambda self: iter(out), "experiment_name": f"{experiment_prefix}-abc"})()


def test_langsmith_experiment_syncs_dataset_scores_and_returns_rows(monkeypatch, svc):
    import langsmith

    from app.eval import langsmith_eval as le
    fake = FakeLS()
    monkeypatch.setattr(le, "client", lambda: fake)
    monkeypatch.setattr(langsmith, "evaluate", fake_evaluate)
    qs = [{"q_id": "Q1", "question": "Does empagliflozin reduce cardiac fibrosis?", "expected_pmids": ["900002"],
           "golden_key_points": [], "expected_study_types": ["animal"]}]

    def ask(question, use_graph=True, answer=True):
        dbg = {"pmids_pre_rerank": ["900002"], "pmids_post_rerank": ["900002"], "timings": {}}
        if not answer:
            return {"retrieval_debug": dbg}
        return {"answer": "Yes [900002].", "citations": [{"pmid": "900002"}], "citation_validity": 1.0,
                "invalid_citations": [], "study_type_breakdown": {"animal": 1}, "abstract_only_pmids": [],
                "retrieval_debug": dbg, "latency_s": 1.2, "_evidence_text": "Empagliflozin reduced fibrosis",
                "_cost_usd": 0.004}

    class Judge:
        def structured(self, system, user, *, tool_name, schema, max_tokens=800, model=None):
            return {"score": 0.9, "reason": "fine"}

    rows, url = le.run_experiment(qs, ask, svc.settings, llm=Judge(), prefix="t")
    assert le.dataset_name(svc.settings) == "researchos-v2-questions"
    assert fake.examples[0].inputs == {"q_id": "Q1", "question": qs[0]["question"]}
    assert rows[0]["recall@5_post_rerank"] == 1.0 and rows[0]["study_type_coverage"] == 1.0
    assert rows[0]["cost_usd"] == 0.004
    assert rows[0]["groundedness"] == 0.9 and rows[0]["answer_relevance"] == 0.9
    assert url.endswith("t-abc")
    # re-pushing an unchanged question creates no duplicate example
    le.push_dataset(qs, svc.settings, fake)
    assert len(fake.examples) == 1


def test_reset_clears_data_but_keeps_collections(svc):
    from app.db import reset
    svc.db["articles"].insert_many([{"_id": "1"}, {"_id": "2"}])
    svc.db["chunks"].insert_one({"_id": "1:a"})
    assert reset.mongo_counts(svc.db)["articles"] == 2
    assert reset.clear_mongo(svc.db) == {"articles": 2, "chunks": 1}
    assert svc.db["articles"].count_documents({}) == 0  # delete_many keeps the collection (and indexes) on Atlas
    left = {"n": 7000}

    def fake_read(cypher, **p):
        n = min(left["n"], p["batch"])
        left["n"] -= n
        return [{"deleted": n}]
    assert reset.clear_neo4j(fake_read, batch=5000) == 7000


def test_reset_refuses_the_old_instances(monkeypatch):
    from app.core import config
    from app.db import reset
    monkeypatch.setattr(reset, "get_settings", lambda: config.Settings(_env_file=None, mongodb_db="researchoscv"))
    with pytest.raises(RuntimeError, match="researchoscv"):
        reset.main(["--dry-run"])


def test_parallel_extraction_gives_the_same_graph_as_sequential():
    """Windows are sent concurrently but merged in order: identical studies, entities, relations, numbering."""
    import random
    import time as _t

    from app.graph.extractor import extract_article
    chunks = [{"chunk_id": f"P1:results:{i}", "section": "results", "section_title": "Results", "order": i,
               "text": f"Drug{i % 3} reduced fibrosis in mice by {i} percent in experiment {i}. " * 40}
              for i in range(12)]

    class SlowLLM:
        def structured(self, system, user, *, tool_name, schema, max_tokens=4000, model=None):
            _t.sleep(random.random() / 50)  # finish out of order
            ids = [line.split('"')[1] for line in user.splitlines() if line.startswith("<chunk id=")]
            studies, ents, rels = [], [], []
            for n, cid in enumerate(ids):
                i = int(cid.rsplit(":", 1)[1])
                ev = f"Drug{i % 3} reduced fibrosis in mice by {i} percent"
                studies.append({"ref": f"s{n}", "type": "animal", "chunk_id": cid, "evidence": ev})
                ents.append({"name": f"Drug{i % 3}", "label": "Drug", "synonyms": []})
                ents.append({"name": "fibrosis", "label": "Condition", "synonyms": []})
                rels.append({"type": "TESTS", "source": f"s{n}", "target": f"Drug{i % 3}", "chunk_id": cid, "evidence": ev})
            return {"studies": studies, "entities": ents, "relations": rels}

    seq = extract_article(SlowLLM(), "P1", "T", chunks, ["animal"], max_windows=16, parallel=1)
    par = extract_article(SlowLLM(), "P1", "T", chunks, ["animal"], max_windows=16, parallel=4)
    as_t = lambda g: ([(s.study_id, s.chunk_ids, s.evidence) for s in g.studies],  # noqa: E731
                      [(e.name, e.label) for e in g.entities], [(r.type, r.source, r.target, r.chunk_id) for r in g.relations])
    assert len(seq.studies) == 12 and as_t(seq) == as_t(par)


def test_pdfs_live_in_gridfs_so_large_files_fit(svc, tmp_path):
    """A MongoDB document is capped at 16 MB; the upload limit is 40 MB, so PDF bytes go to GridFS."""
    from app.ingestion import pdf_store
    big = b"%PDF-1.4\n" + b"0" * (20 * 1024 * 1024)
    doc_id, _ = pdf_store.save_document(svc.db, big, "big.pdf")
    rec = svc.db[pdf_store.UPLOADS].find_one({"pmid": doc_id})
    assert "data" not in rec and rec["file_id"] is not None and rec["bytes"] == len(big)
    assert pdf_store.path_for(svc.db, tmp_path, doc_id).read_bytes() == big
    pdf_store.save_document(svc.db, big, "big.pdf")  # re-upload replaces the stored file, no orphan
    assert svc.db[f"{pdf_store.PDF_BUCKET}.files"].count_documents({}) == 1
    assert pdf_store.remove_document(svc.db, doc_id)
    assert svc.db[f"{pdf_store.PDF_BUCKET}.files"].count_documents({}) == 0
    # records written before GridFS (bytes inline) still read
    svc.db[pdf_store.UPLOADS].insert_one({"kind": pdf_store.KIND, "pmid": "123", "data": b"%PDF-old"})
    assert pdf_store.path_for(svc.db, tmp_path, "123").read_bytes() == b"%PDF-old"


def test_answer_prompt_is_kept_under_the_long_prompt_price_tier(svc):
    """Passages are dropped only on an EXACT count over the limit: lowest-ranked extra passages first, complete
    articles never; an estimate or a failed count never drops anything."""
    from app.generation.answer import fit_prompt
    full = [{"chunk_id": f"A:results:{i}", "pmid": "A", "section": "results", "section_title": "Results",
             "full_article": True, "text": "full article text " * 200} for i in range(3)]
    extra = [{"chunk_id": f"B{i}:results:0", "pmid": f"B{i}", "section": "results", "section_title": "Results",
              "text": f"ranked passage {i} " * 300} for i in range(10)]
    chunks = full + extra

    class Counting:
        answer_model = "m"
        calls = 0
        fail = False

        def count_tokens(self, system, user, **kw):
            Counting.calls += 1
            if Counting.fail:
                raise RuntimeError("count endpoint down")
            return len(user) // 4

    svc._llm = Counting()
    kept, prompt, n, dropped, exact = fit_prompt(svc, "q?", chunks, [], None, None, limit=10**6)
    assert kept == chunks and dropped == 0 and not exact and Counting.calls == 0  # far under: no count, no change
    kept, prompt, n, dropped, exact = fit_prompt(svc, "q?", chunks, [], None, None, limit=9000)
    assert exact and n <= 9000 and dropped > 0
    assert kept[:3] == full and kept[3:] == extra[: len(kept) - 3]  # full articles kept; lowest-ranked go first
    kept, prompt, n, dropped, exact = fit_prompt(svc, "q?", chunks, [], None, None, limit=100)
    assert kept == full and n > 100  # only full articles left: kept whole, reported over the limit
    Counting.fail = True
    kept, prompt, n, dropped, exact = fit_prompt(svc, "q?", chunks, [], None, None, limit=9000)
    assert kept == chunks and dropped == 0 and not exact  # count failed: nothing removed on an estimate


def test_claude_calls_send_no_temperature():
    """Claude's Messages API (2026-10-21) rejects temperature/top_p/top_k on every model: none may be sent."""
    import json

    import anthropic
    import httpx2

    from app.core.llm import ClaudeLLM
    sent: list[dict] = []

    def handler(req):
        body = json.loads(req.content)
        sent.append(body)
        name = body["tools"][0]["name"]
        return httpx2.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                                          "content": [{"type": "tool_use", "id": "t1", "name": name,
                                                       "input": {"ok": True}}],
                                          "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 2}})

    llm = ClaudeLLM("x", "claude-haiku-5-5", "claude-haiku-5-5")
    llm._c = anthropic.Anthropic(api_key="x", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
                                 max_retries=0)
    llm.structured("sys", "u", tool_name="rerank_scores", schema={"type": "object"})
    assert not {"temperature", "top_p", "top_k"} & set(sent[0])


def test_same_question_reuses_saved_entities_and_rerank_scores(svc):
    """Reproducibility without temperature: the deciding calls are saved and reused, across restarts too."""
    from app.core import decisions
    from app.models_ml.reranker import LLMReranker
    from app.retrieval.graph_retriever import question_terms
    store = svc.db[decisions.COLLECTION]

    class Entities:
        extraction_model = "m"
        calls = 0

        def structured(self, system, user, **kw):
            Entities.calls += 1
            return {"entities": [{"name": f"BMPR2-{Entities.calls}", "label": "Gene", "synonyms": []}]}

    first = question_terms("What is the role of BMPR2?", Entities(), store)
    again = question_terms("  what is the role of BMPR2 ", Entities(), store)  # same question, other spelling
    assert first == again and Entities.calls == 1

    llm = ScoringLLM({0: 2, 1: 9})
    docs = ["unrelated", "BMPR2 signalling in PAECs"]
    s1 = LLMReranker(llm, "m", store=store).score("What is the role of BMPR2?", docs)
    s2 = LLMReranker(ScoringLLM({0: 9, 1: 0}), "m", store=store).score("what is the role of bmpr2", docs)
    assert s1 == s2 and len(llm.calls) == 1  # a fresh reranker (as after a restart) reuses the saved scores
    llm3 = ScoringLLM({0: 4})
    s3 = LLMReranker(llm3, "m", store=store).score("What is the role of BMPR2?", docs + ["a new passage"])
    assert [round(x, 3) for x in s3[:2]] == [round(x, 3) for x in s1[:2]]  # saved scores reused
    assert "[0] a new passage" in llm3.calls[0][2] and "unrelated" not in llm3.calls[0][2]  # only the new one is scored




def test_evidence_table_keeps_grounded_rows_and_labels_direct_or_indirect():
    from app.generation.answer import clean_evidence_table
    rows = [
        {"finding": "Empagliflozin reduced fibrosis in TAC mice.", "citation": "[PMID:900002 §Results]",
         "study_type": "animal", "evidence": "direct", "basis": "primary study in this article"},
        {"finding": "SGLT2 inhibitors lowered HF hospitalisation in trials.", "citation": "[PMID:900002 §Introduction]",
         "study_type": "human", "evidence": "Indirect", "basis": "cited from other work",
         "original_study": "EMPA-REG OUTCOME, 2015"},
        {"finding": "Made-up claim.", "citation": "[PMID:111 §Results]", "study_type": "human", "evidence": "direct",
         "basis": "x"},  # not an article the answer was given: dropped
        {"finding": "Empagliflozin reduced fibrosis in TAC mice.", "citation": "[PMID:900002 §Results]",
         "study_type": "animal", "evidence": "direct", "basis": "dup"},  # duplicate: dropped
        {"finding": "Cells.", "citation": "[PMID:doc_0123456789ab §Methods]", "study_type": "in vitro",
         "evidence": "direct", "basis": "own experiment"},
    ]
    out = clean_evidence_table(rows, {"900002", "doc_0123456789ab"})
    assert [(r["pmid"], r["evidence"], r["study_type"]) for r in out] == [
        ("900002", "direct", "animal"), ("900002", "indirect", "human"), ("doc_0123456789ab", "direct", "in_vitro")]
    assert out[1]["section"] == "Introduction"
    assert out[1]["original_study"] == "EMPA-REG OUTCOME, 2015"


def test_summary_coverage_lists_every_finding_the_summary_leaves_out():
    from app.generation.answer import clean_evidence_table, summary_coverage_of
    rows = clean_evidence_table([
        {"finding": "A", "citation": "[PMID:1 §Results]", "study_type": "human", "evidence": "direct", "basis": "x"},
        {"finding": "B", "citation": "[PMID:2 §Results]", "study_type": "animal", "evidence": "direct", "basis": "x"},
        {"finding": "C", "citation": "[PMID:2 §Discussion]", "study_type": "review", "evidence": "indirect",
         "basis": "cited from other work"},
    ], {"1", "2"})
    summary = "- A and B agree [PMID:1 §Results] [PMID:2 §results]."
    uncovered, cov = summary_coverage_of(summary, rows)
    assert uncovered == [2] and cov == round(2 / 3, 3)  # the Discussion finding is listed, not lost
    assert summary_coverage_of("", []) == ([], None)


def test_indirect_review_result_is_not_labelled_review():
    from app.generation.answer import clean_evidence_table
    out = clean_evidence_table([
        {"finding": "Mouse TAC study reduced fibrosis.", "citation": "[PMID:2 §Discussion]",
         "study_type": "review", "evidence": "indirect", "basis": "reported in review",
         "original_study": "Smith et al., 2019"},
    ], {"2"})
    assert out[0]["study_type"] == "other"
    assert out[0]["original_study"] == "Smith et al., 2019"


def test_answer_first_and_empty_heading_formatting():
    from app.generation.answer import clean_answer_first, suppress_empty_study_headings, correct_sotatercept_attribution
    assert clean_answer_first("Mechanism one [PMID:1 §Results]. Mechanism two. Mechanism three.") == "Mechanism one. Mechanism two. Mechanism three."
    text = "## Ex vivo\nNot covered as a separate study type\n\n## Animal\n- A finding."
    assert suppress_empty_study_headings(text) == "## Animal\n- A finding."
    sot = "Sotatercept reduced PVR (>18%) and improved 6MWD (>24 m) in the long-term phase 2a SPECTRA trial (97 of 106 patients)"
    assert correct_sotatercept_attribution(sot) == "Sotatercept reduced PVR (>18%) and improved 6MWD (>24 m) in the phase 2 PULSAR trial (106 patients)"


def test_judges_get_labelled_evidence_with_cited_passages_first():
    """The groundedness / rubric judges must see what the answer cited, labelled like its citations; a plain
    50-60K-character prefix hid most of a 75-95K-token context and had no labels to check citations against."""
    from types import SimpleNamespace as NS

    from app.eval.run_eval import judge_evidence
    chunks = [{"chunk_id": f"P{i}:results:0", "pmid": f"P{i}", "section": "results", "section_title": "Results",
               "text": f"passage {i} " + "x" * 3000} for i in range(60)]
    r = NS(chunks=chunks, graph={"facts": [{"pmid": "P1", "source": "BMPR2", "rel": "AFFECTS", "target": "PAH",
                                            "evidence": "loss of BMPR2"}]})
    cits = [{"pmid": "P59", "section": "Results", "chunk_ids": ["P59:results:0"]}]  # the LAST-ranked passage
    ev = judge_evidence(r, cits, limit=20000)
    assert ev.startswith("[PMID:P59 §Results] (cited)\npassage 59")  # cited first, labelled
    assert "[PMID:P0 §Results]\npassage 0" in ev and "passage 30" not in ev  # then the rest, up to the limit
    assert "[graph fact PMID:P1] BMPR2 AFFECTS PAH" in ev


def test_judge_evidence_loads_cited_passages_missing_from_retrieval(svc):
    """A cached answer may cite passages today's retrieval does not return: they come from MongoDB by chunk_id."""
    from types import SimpleNamespace as NS

    from app.db import mongo
    from app.eval.run_eval import judge_evidence
    svc.db[mongo.CHUNKS].insert_one({"_id": "36017548:results:2", "chunk_id": "36017548:results:2", "pmid": "36017548",
                                     "section": "results", "section_title": "Results", "text": "guideline passage"})
    r = NS(chunks=[{"chunk_id": "X:results:0", "pmid": "X", "section": "results", "text": "other"}], graph={})
    ev = judge_evidence(r, [{"pmid": "36017548", "chunk_ids": ["36017548:results:2"]}], db=svc.db)
    assert ev.startswith("[PMID:36017548 §Results] (cited)\nguideline passage")


def test_graph_facts_bring_their_source_passage_when_the_article_is_absent(svc):
    """A fact from an article with no passage in the evidence brings the passage it was extracted from."""
    from app.db import mongo
    from app.generation.answer import fact_source_passages
    svc.db[mongo.ARTICLES].insert_one({"_id": "36017548", "title": "2022 ESC/ERS guidelines", "year": 2022})
    svc.db[mongo.CHUNKS].insert_many([
        {"_id": "36017548:results:4", "chunk_id": "36017548:results:4", "pmid": "36017548", "section": "results",
         "section_title": "Results", "text": "Sotatercept reduced PVR in a phase 2 trial.", "embedding": [0.1]},
        {"_id": "A:results:0", "chunk_id": "A:results:0", "pmid": "A", "section": "results", "text": "x"}])
    chunks = [{"chunk_id": "A:results:1", "pmid": "A", "section": "results", "text": "in evidence"}]
    facts = [{"pmid": "36017548", "chunk_id": "36017548:results:4", "source": "Sotatercept", "rel": "AFFECTS"},
             {"pmid": "A", "chunk_id": "A:results:0"},          # article already in the evidence: nothing added
             {"pmid": "B", "chunk_id": "B:results:9"}]          # chunk not stored: skipped
    out = fact_source_passages(svc, facts, chunks, limit=8)
    assert [c["chunk_id"] for c in out] == ["36017548:results:4"]
    assert out[0]["article_title"] == "2022 ESC/ERS guidelines" and out[0]["from_graph_fact"] and "embedding" not in out[0]
    assert fact_source_passages(svc, facts, chunks, limit=0) == []


# ---------- one node per entity name ----------

def test_entity_rows_one_row_per_name():
    from app.graph.extractor import EntityX
    from app.graph.writer import entity_rows
    rows, id_of = entity_rows([EntityX("BMP10", "Biomarker", id="LOCAL:biomarker:bmp10"),
                               EntityX("BMP10", "Gene", ["bone morphogenetic protein 10"], id="HGNC:20869",
                                       xrefs={"hgnc": "HGNC:20869"}),
                               EntityX("Serotonin", "Drug", id="RXNORM:1")])
    assert len(rows) == 2
    bmp = next(r for r in rows if r["name"] == "BMP10")
    assert bmp["id"] == "ENT:bmp10" and bmp["types"] == ["Gene", "Biomarker"] and bmp["top"] == "Gene"
    assert bmp["ontology_id"] == "HGNC:20869" and "bone morphogenetic protein 10" in bmp["synonyms"]
    assert id_of[("Biomarker", "BMP10")] == id_of[("Gene", "BMP10")] == "ENT:bmp10"


def test_writer_merges_entities_by_name_and_links_by_entity_id():
    from app.graph.extractor import ArticleGraph, EntityX, RelationX
    from app.graph.writer import write_article
    g = ArticleGraph("1", entities=[EntityX("BMP10", "Biomarker", id="LOCAL:biomarker:bmp10"),
                                    EntityX("BMP10", "Gene", id="HGNC:20869"), EntityX("SMAD", "Pathway", id="M:1")],
                     relations=[RelationX("REGULATES", "BMP10", "SMAD", "Biomarker", "Pathway", "1:results:0", "q")])
    calls = []
    out = write_article(lambda c, **p: calls.append((c, p)), g, {"title": "t"}, [{"chunk_id": "1:results:0", "section": "results"}], "x")
    merges = [(c, p) for c, p in calls if "MERGE (n:Entity" in c]
    assert len(merges) == 1 and out["entities"] == 2 and out["relations"] == 1
    assert "REMOVE n:Drug:Gene" in merges[0][0] and "SET n:Gene)" in merges[0][0]
    rel = next((c, p) for c, p in calls if "[x:REGULATES" in c)
    assert "(s:Entity {id: r.src})" in rel[0] and rel[1]["rows"][0]["src"] == "ENT:bmp10"


def test_merge_plan_groups_duplicates():
    from app.graph.merge_entities import plan
    nodes = [{"eid": "a", "labels": ["Biomarker"], "types": None, "degree": 5,
              "props": {"name": "BMP10", "id": "LOCAL:biomarker:bmp10"}},
             {"eid": "b", "labels": ["Gene"], "types": None, "degree": 1,
              "props": {"name": "BMP10", "id": "HGNC:20869", "hgnc": "HGNC:20869", "synonyms": ["BMP-10"]}},
             {"eid": "c", "labels": ["Drug"], "types": None, "degree": 2, "props": {"name": "bmp10", "id": "MESH:C1"}},
             {"eid": "d", "labels": ["Condition"], "types": None, "degree": 1, "props": {"name": "PAH", "id": "MESH:D2"}},
             {"eid": "e", "labels": ["Outcome"], "types": None, "degree": 0, "props": {"name": "--", "id": ""}}]
    groups, report = plan(nodes)
    assert report["no_name"] == 1 and len(groups) == 2
    bmp = next(g for g in groups if g["key"] == "bmp10")
    assert bmp["eid"] == "b" and sorted(bmp["olds"]) == ["a", "c"]  # survivor already has the winning type
    r = bmp["row"]
    assert r["etype"] == "Gene" and r["types"] == ["Gene", "Drug", "Biomarker"] and r["id"] == "ENT:bmp10"
    assert r["ontology_id"] == "HGNC:20869" and r["xrefs"] == {"hgnc": "HGNC:20869"} and "BMP-10" in r["synonyms"]
    pah = next(g for g in groups if g["key"] == "pah")
    assert pah["olds"] == [] and pah["row"]["id"] == "ENT:pah"


def test_merge_refuses_odd_relationship_types():
    from app.graph.merge_entities import apply
    groups = [{"eid": "a", "olds": ["b"], "row": {}}]
    with pytest.raises(ValueError):
        apply(lambda c, **p: [{"t": "X`]-() DETACH DELETE n //"}], lambda c, **p: None, groups)


def test_merge_ids_only_exact_headings():
    from app.graph.concepts import merge_ids
    assert merge_ids("Estrogen", {"mesh_id": "D004967", "mesh_label": "Estrogens"}) == ["MESH:D004967"]
    # a broader heading never merges: HFrEF and HFpEF both look up to "Heart Failure"
    assert merge_ids("Heart failure with reduced ejection fraction", {"mesh_id": "D006333", "mesh_label": "Heart Failure"}) == []
    assert merge_ids("BMP10", {"hgnc": "HGNC:20869"}) == ["HGNC:20869"]
    assert merge_ids("empagliflozin", {"rxnorm": "1545653"}) == ["RXNORM:1545653"]


def test_find_abbreviations():
    from app.graph.concepts import find_abbreviations, paper_abbreviations
    text = ("Patients with pulmonary arterial hypertension (PAH) and heart failure with reduced ejection fraction "
            "(HFrEF) were enrolled (n = 40). Right ventricular systolic pressure (RVSP) rose (Fig. 2).")
    got = dict(find_abbreviations(text))
    assert got["PAH"] == "pulmonary arterial hypertension"
    assert got["HFrEF"] == "heart failure with reduced ejection fraction"
    assert got["RVSP"] == "Right ventricular systolic pressure"
    assert "n = 40" not in got and "Fig. 2" not in got
    assert paper_abbreviations([{"text": text}])["PAH"] == "pulmonary arterial hypertension"


def test_expand_abbreviations_paper_scoped_and_not_genes():
    from app.graph.concepts import expand_abbreviations
    from app.graph.extractor import ArticleGraph, EntityX, RelationX
    g = ArticleGraph("7", entities=[EntityX("PAH", "Condition"), EntityX("BMP10", "Gene"),
                                    EntityX("pulmonary arterial hypertension", "Condition")],
                     relations=[RelationX("ASSOCIATED_WITH", "BMP10", "PAH", "Gene", "Condition", "7:r:0", "q")])
    n = expand_abbreviations(g, {"PAH": "pulmonary arterial hypertension", "BMP10": "bone morphogenetic protein 10"}, "7")
    assert n == 1 and g.entities[0].name == "pulmonary arterial hypertension" and "PAH" in g.entities[0].synonyms
    assert g.entities[1].name == "BMP10" and g.relations[0].target == "pulmonary arterial hypertension"
    assert g.entities[0].merged == ["PAH | abbreviation defined in PMID 7"]


def test_entity_rows_merge_by_ontology_id_and_resolve_existing():
    from app.graph.extractor import EntityX
    from app.graph.writer import RESOLVE, entity_rows
    ents = [EntityX("Estrogen", "Drug", xrefs={"mesh_id": "D004967", "mesh_label": "Estrogens"}),
            EntityX("Estrogens", "Drug", xrefs={"mesh_id": "D004967", "mesh_label": "Estrogens"}),
            EntityX("HFrEF", "Condition", xrefs={"mesh_id": "D006333", "mesh_label": "Heart Failure"}),
            EntityX("HFpEF", "Condition", xrefs={"mesh_id": "D006333", "mesh_label": "Heart Failure"})]
    rows, id_of = entity_rows(ents)
    assert len(rows) == 3  # estrogen pair merged; HFrEF/HFpEF stay apart
    est = next(r for r in rows if "estrogen" in r["keys"])
    assert est["keys"] == ["estrogen", "estrogens"] and est["merge_ids"] == ["MESH:D004967"]
    assert "Estrogens | same MESH:D004967" in est["merged"]
    assert id_of[("Drug", "Estrogens")] == id_of[("Drug", "Estrogen")]

    seen = []
    def read(cypher, rows):
        seen.append(cypher)
        return [{"req": r["id"], "ids": ["ENT:oestrogen"]} for r in rows if "MESH:D004967" in r["merge_ids"]]
    rows2, id_of2 = entity_rows(ents, read)
    assert seen == [RESOLVE] and id_of2[("Drug", "Estrogen")] == "ENT:oestrogen"
    assert id_of2[("Condition", "HFrEF")] == "ENT:hfref"


def test_merge_plan_layers():
    from app.graph.merge_entities import plan
    nodes = [
        {"eid": "1", "labels": ["Drug"], "types": None, "degree": 3, "pmids": ["9"],
         "props": {"name": "Estrogen", "id": "MESH:D004967", "mesh_id": "D004967", "mesh_label": "Estrogens"}},
        {"eid": "2", "labels": ["Drug"], "types": None, "degree": 1, "pmids": ["9"],
         "props": {"name": "Estrogens", "id": "MESH:D004967", "mesh_id": "D004967", "mesh_label": "Estrogens"}},
        {"eid": "3", "labels": ["Condition"], "types": None, "degree": 2, "pmids": ["5"],
         "props": {"name": "PAH", "id": "LOCAL:condition:pah"}},
        {"eid": "4", "labels": ["Condition"], "types": None, "degree": 5, "pmids": ["6"],
         "props": {"name": "Pulmonary arterial hypertension", "id": "MESH:D000081029"}},
        {"eid": "5", "labels": ["Condition"], "types": None, "degree": 1, "pmids": ["5", "8"],
         "props": {"name": "AS", "id": "LOCAL:condition:as"}},
        {"eid": "6", "labels": ["Gene"], "types": None, "degree": 1, "pmids": ["5"],
         "props": {"name": "PAH", "id": "HGNC:8582", "hgnc": "HGNC:8582"}},
    ]
    defs = {"5": {"PAH": "pulmonary arterial hypertension", "AS": "aortic stenosis"}, "8": {"AS": "ankylosing spondylitis"}}
    groups, report = plan(nodes, defs)
    by = {g["row"]["name"]: g for g in groups}
    assert by["Estrogen"]["olds"] == ["2"] and by["Estrogen"]["layers"] == ["ontology id"]
    pah = by["Pulmonary arterial hypertension"]
    assert pah["olds"] == ["3"] and pah["layers"] == ["abbreviation"] and "PAH" in pah["row"]["synonyms"]
    assert "PAH | abbreviation defined in PMID 5" in pah["row"]["merged"] and pah["row"]["keys"] == ["pulmonary arterial hypertension"]
    assert by["PAH"]["olds"] == [] and by["PAH"]["row"]["etype"] == "Gene"  # the gene is never expanded
    assert by["AS"]["olds"] == [] and report["abbreviation_conflicts"] == [
        {"name": "AS", "long_forms": ["ankylosing spondylitis", "aortic stenosis"]}]
