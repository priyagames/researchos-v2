"""Ingestion -> retrieval -> answer, end to end on mongomock + fakes (no network, no keys)."""
from __future__ import annotations

import pytest

from app.db import mongo
from app.generation.answer import answer_question, validate_citations
from app.generation.prompts import build_context, section_label
from app.graph.writer import write_article
from app.ingestion.corpus_check import CorpusEntry
from app.ingestion.pipeline import Ingestor, OverCapError
from app.retrieval import pipeline as rp


def target(pmid, pmcid=None, row=1):
    return CorpusEntry(row, f"R{row}", None, pmid, pmcid, None, None, "none", "pending", "CC BY", ["Q6"], None, "test")


def test_dedupe_chunks_prefers_passage_id_and_falls_back_to_text():
    first = {"chunk_id": "1:results:0", "_id": "1:results:0", "pmid": "1", "text": "first"}
    duplicate = {"chunk_id": "1:results:0", "_id": "1:results:0", "pmid": "1", "text": "same passage"}
    legacy_duplicate = {"pmid": "2", "section": "abstract", "text": "legacy"}
    legacy_copy = {"pmid": "2", "section": "abstract", "text": "legacy"}

    assert rp.dedupe_chunks([first, duplicate, legacy_duplicate, legacy_copy]) == [
        first,
        legacy_duplicate,
    ]


@pytest.fixture
def fake_hybrid(monkeypatch):
    """Atlas $vectorSearch/$search are not available in mongomock: rank by cosine on the stored vectors."""
    def hybrid(db, query, qvec, filters=None, limit=60, **kw):
        flt = rp._mongo_post_filter(filters or {})
        docs = [d for d in db[mongo.CHUNKS].find({**flt, "embedding": {"$ne": None}})]
        for d in docs:
            d["score"] = sum(a * b for a, b in zip(qvec, mongo.from_stored_vector(d.pop("embedding")), strict=True))
        docs.sort(key=lambda d: -d["score"])
        return {"chunks": docs[:limit], "mode": "test", "vector": [], "text": []}
    monkeypatch.setattr(rp, "hybrid_search", hybrid)


def test_ingest_is_idempotent(svc):
    ing = Ingestor(svc)
    out = ing.run([target("900002", "PMC900002", 2), target("900001", None, 3)])
    db = svc.db
    a = db[mongo.ARTICLES].find_one({"_id": "900002"})
    assert a["ingest_status"] == "graphed" and a["full_text_source"] == "europepmc" and a["full_text_available"]
    assert set(a["study_types"]) >= {"animal", "ex_vivo"} and a["question_ids"] == ["Q6"] and a["source_row"] == 2
    b = db[mongo.ARTICLES].find_one({"_id": "900001"})
    assert b["full_text_available"] is False and b["full_text_source"] == "none" and "human" in b["study_types"]
    n_chunks = db[mongo.CHUNKS].count_documents({})
    assert db[mongo.CHUNKS].count_documents({"embedding": None}) == 0
    assert db[mongo.CHUNKS].find_one({"_id": "900002:table:0"})["section"] == "table"
    assert out["articles_by_status"] == {"graphed": 2}
    calls = len(svc.llm.calls)
    ing.run([target("900002", "PMC900002", 2), target("900001", None, 3)])  # second run: nothing to redo
    assert db[mongo.CHUNKS].count_documents({}) == n_chunks and len(svc.llm.calls) == calls
    ing.run([target("900002", "PMC900002", 2)], force=True)  # forced: re-done, still no duplicates
    assert db[mongo.CHUNKS].count_documents({}) == n_chunks


def test_over_cap_refuses(svc):
    svc.settings.max_articles = 1
    with pytest.raises(OverCapError):
        Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])


def test_licence_gate(svc):
    svc.settings.allowed_licenses = "CC0"
    st = Ingestor(svc).run_one(target("900002", "PMC900002"))
    assert "skipped" in st and svc.db[mongo.ARTICLES].count_documents({}) == 0


def test_graph_writer_provenance(svc):
    Ingestor(svc).run([target("900002", "PMC900002")])
    rel_writes = [(c, p) for c, p in svc.fake_graph.writes if "MERGE (s)-[x:" in c]
    assert rel_writes, "relationships written"
    for _, p in rel_writes:
        for r in p["rows"]:
            assert r["pmid"] == "900002" and r["chunk_id"].startswith("900002:") and r["by"].startswith("claude:")
            assert 0 <= r["confidence"] <= 1
    assert any("[x:AFFECTS" in c for c, _ in rel_writes) and any("[x:TESTS" in c for c, _ in rel_writes)


def test_writer_drops_relations_without_chunk():
    from app.graph.extractor import ArticleGraph, EntityX, RelationX
    g = ArticleGraph("1", entities=[EntityX("a", "Drug", id="D:a"), EntityX("b", "Outcome", id="O:b")],
                     relations=[RelationX("AFFECTS", "a", "b", "Drug", "Outcome", "1:results:9", "q")])
    calls = []
    out = write_article(lambda c, **p: calls.append(c), g, {"title": "t"}, [{"chunk_id": "1:results:0", "section": "results"}], "x")
    assert out["relations"] == 0


def test_ask_end_to_end(svc, fake_hybrid):
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    res = answer_question(svc, "Does empagliflozin reduce cardiac fibrosis?")
    assert res.citations and res.citations[0].pmid == "900002"
    assert res.invalid_citations == ["PMID:123456 §Results"] and res.citation_validity == 0.5
    assert "123456" not in res.answer and res.graph_facts[0]["rel"] == "AFFECTS"
    assert "animal" in res.study_type_breakdown and res.abstract_only_pmids == []
    assert svc.db[mongo.ANSWERS].count_documents({}) == 1
    assert res.retrieval_debug["pmids_post_rerank"][0] in ("900002", "900001")


def test_citation_validator_sections():
    chunks = [{"pmid": "1", "section": "results", "section_title": "Results", "chunk_id": "1:results:0"},
              {"pmid": "1", "section": "methods", "section_title": "Materials and Methods", "chunk_id": "1:methods:0"}]
    text, cites, invalid, total = validate_citations(
        "A [PMID:1 §Results]. B [PMID:1 §Materials and Methods; PMID:2 §Results]. C [PMID:1 §Discussion].", chunks)
    assert total == 4 and invalid == ["PMID:2 §Results", "PMID:1 §Discussion"]
    assert text == "A [PMID:1 §Results]. B [PMID:1 §Materials and Methods]. C."
    assert {c.section for c in cites} == {"Results", "Materials and Methods"}


def test_status_reports_missing_and_failed(svc, tmp_path):
    from app.ingestion.status import status

    from test_units import _workbook
    p = tmp_path / "a.xlsx"
    _workbook(p)
    svc.db[mongo.ARTICLES].insert_one({"_id": "111", "ingest_status": "failed", "error": "503"})
    s = status(svc, str(p))
    assert s["workbook_unique_articles"] == 2 and s["in_database"] == 1 and s["failed"] == 1 and s["not_loaded_yet"] == 1


def test_no_duplicate_work_unless_chunks_change(svc):
    ing = Ingestor(svc)
    ing.run([target("900002", "PMC900002")])
    db = svc.db
    n_chunks = db[mongo.CHUNKS].count_documents({})
    llm_calls = len(svc.llm.calls)
    embedded = []
    orig = svc.embedder.embed
    svc._embedder.embed = lambda texts, kind="document": (embedded.extend(texts), orig(texts, kind=kind))[1]

    # older articles without a fingerprint are re-parsed once; identical chunks -> no embedding, no Claude call
    db[mongo.ARTICLES].update_one({"_id": "900002"}, {"$unset": {"parse_fingerprint": ""}})
    st = ing.run_one(target("900002", "PMC900002"))
    assert st["chunks_changed"] is False and not embedded and len(svc.llm.calls) == llm_calls
    assert db[mongo.ARTICLES].find_one({"_id": "900002"})["ingest_status"] == "graphed"
    assert db[mongo.CHUNKS].count_documents({}) == n_chunks

    # plain rerun: nothing at all
    assert ing.run_one(target("900002", "PMC900002")) == {"key": "900002"}

    # different chunk settings -> re-parse; changed chunks are re-embedded and the graph is rebuilt, no duplicates
    svc.settings.chunk_min_tokens, svc.settings.chunk_max_tokens = 4, 10
    st = ing.run_one(target("900002", "PMC900002"))
    assert st["chunks_changed"] is True and embedded and len(svc.llm.calls) > llm_calls
    ids = [c["_id"] for c in db[mongo.CHUNKS].find({"pmid": "900002"})]
    assert len(ids) == len(set(ids)) and db[mongo.CHUNKS].count_documents({"embedding": None}) == 0


def test_extraction_windows_keep_tables_when_capped():
    from app.graph.extractor import windows
    chunks = [{"chunk_id": f"1:discussion:{i}", "section": "discussion", "order": i, "text": "x", "token_count": 3000}
              for i in range(10)]
    chunks += [{"chunk_id": "1:table:0", "section": "table", "order": 50, "text": "t", "token_count": 500},
               {"chunk_id": "1:results:0", "section": "results", "order": 5, "text": "r", "token_count": 500}]
    first = [c["chunk_id"] for w in windows(chunks)[:2] for c in w]
    assert first[:2] == ["1:results:0", "1:table:0"]  # results and tables survive any window cap


def test_rows_without_pmid_resume(svc):
    svc.epmc.metadata_orig = svc.epmc.metadata

    def meta(pmid=None, pmcid=None, doi=None, use_cache=True):  # a PMC-only row whose record has no PMID
        rec = svc.epmc.metadata_orig(pmid="900002")
        return {**rec, "pmid": None} if (pmcid == "PMC900002" or pmid is None) else svc.epmc.metadata_orig(pmid=pmid)
    svc.epmc.metadata = meta
    t = target(None, "PMC900002")
    ing = Ingestor(svc)
    first = ing.run_one(t)
    assert first.get("graph") and svc.db[mongo.ARTICLES].find_one({"_id": "PMC900002"})["ingest_status"] == "graphed"
    calls = len(svc.llm.calls)
    assert ing.run_one(t) == {"key": "PMC900002"} and len(svc.llm.calls) == calls  # no re-parse, no Claude call


def test_claude_study_type_wins_for_cited_chunks(svc):
    Ingestor(svc).run([target("900002", "PMC900002")])
    c = svc.db[mongo.CHUNKS].find_one({"_id": "900002:results:0"})
    assert c["study_type"] == "animal" and c["study_type_source"] == "claude"
    a = svc.db[mongo.ARTICLES].find_one({"_id": "900002"})
    assert a["study_types_claude"] == ["animal"] and set(a["study_types"]) >= {"animal", "ex_vivo"}


def test_graph_write_is_one_transaction(svc):
    batches = []
    svc._gwm = lambda stmts: batches.append(stmts)
    Ingestor(svc).run([target("900002", "PMC900002")])
    assert len(batches) == 1 and batches[0][0][0].strip().startswith("MATCH (a:Article")  # CLEAR first, same tx
    assert any("[x:AFFECTS" in c for c, _ in batches[0])


def test_graph_queries_are_ranked():
    from app.graph import queries
    assert "ORDER BY hits DESC" in queries.EVIDENCE_PATHS and "ORDER BY hits DESC" in queries.FACTS


def test_only_filter_and_mapping_sync(svc, tmp_path, monkeypatch):
    from app.ingestion import pipeline as pl

    from test_units import _workbook
    p = tmp_path / "a.xlsx"
    _workbook(p)
    picked = []
    monkeypatch.setattr(pl.Ingestor, "run", lambda self, targets, *a, **k: picked.extend(targets) or {})
    monkeypatch.setattr(pl, "get_services", lambda: svc)
    pl.main(["--excel", str(p), "--only", "R2,111"])
    assert sorted(t.article_id for t in picked) == ["R1", "R2"]
    # mapping refreshed on a workbook run even if the article was first loaded from a PMID list
    svc.db[mongo.ARTICLES].insert_one({"_id": "111", "pmid": "111", "ingest_status": "graphed", "parse_fingerprint": "x"})
    t = [x for x in picked if x.article_id == "R1"][0]
    monkeypatch.undo()
    pl.Ingestor(svc).run_one(t, stages=())
    doc = svc.db[mongo.ARTICLES].find_one({"_id": "111"})
    assert doc["source_row"] == t.source_row and sorted(doc["question_ids"]) == sorted(t.question_ids)


def test_parallel_workers_same_result(svc):
    out = Ingestor(svc).run([target("900002", "PMC900002"), target("900001")], workers=3)
    assert out["articles_by_status"] == {"graphed": 2} and out["run"]["errors"] == 0


def test_body_sections_are_extracted_for_non_reviews():
    from app.graph.extractor import windows
    chunks = [{"chunk_id": "1:body:0", "section": "body", "order": 0, "text": "x", "token_count": 10}]
    assert windows(chunks, article_types=["other"]) == [chunks]


def test_full_articles_are_read_whole(svc, fake_hybrid):
    """The best-ranked articles reach Claude complete and in document order, not as a few ranked passages."""
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    svc.settings.max_chunks_per_article, svc.settings.rerank_top_k = 1, 2  # ranking keeps almost nothing
    svc.settings.min_passages = 2
    svc.settings.full_article_top_n = 1
    r = rp.retrieve(svc, "Does empagliflozin reduce cardiac fibrosis?")
    assert "900002" in r.full_article_pmids and r.context_tokens > 0
    stored = list(svc.db[mongo.CHUNKS].find({"pmid": "900002"}))
    got = [c for c in r.chunks if c["pmid"] == "900002"]
    assert len(got) == len(stored)                                   # every chunk of the article
    assert [c["chunk_id"] for c in got] == [c["chunk_id"] for c in
                                            sorted(stored, key=lambda c: c.get("order", 0))]  # document order
    assert all(c.get("full_article") for c in got)
    assert all(c.get("rerank_score") is not None for c in got)
    assert any(c.get("rerank_score_source") == "article" for c in got)
    ctx = build_context(r.chunks, [])
    assert "COMPLETE ARTICLE PMID:900002" in ctx and "Further passages" in ctx


def test_min_passages_floor_overrides_lower_rerank_top_k(svc, fake_hybrid):
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    svc.settings.rerank_top_k = 2
    svc.settings.min_passages = 4
    svc.settings.full_article_top_n = 0
    r = rp.retrieve(svc, "Does empagliflozin reduce cardiac fibrosis?")
    assert len(r.chunks) >= 4


def test_full_article_expansion_can_be_disabled_per_retrieval(svc, fake_hybrid):
    Ingestor(svc).run([target("900002", "PMC900002")])
    svc.settings.full_article_top_n = 1

    r = rp.retrieve(svc, "Does empagliflozin reduce cardiac fibrosis?", full_article_top_n=0)

    assert r.full_article_pmids == []
    assert not any(c.get("full_article") for c in r.chunks)


def test_full_article_budget_falls_back_to_passages(svc, fake_hybrid):
    """An article too long for the token budget stays as its ranked passages instead of being cut off."""
    Ingestor(svc).run([target("900002", "PMC900002")])
    svc.settings.context_token_budget = 5
    r = rp.retrieve(svc, "Does empagliflozin reduce cardiac fibrosis?")
    assert r.full_article_pmids == [] and not any(c.get("full_article") for c in r.chunks)
    plain = rp.diversify(r.candidates, svc.settings.rerank_top_k, svc.settings.max_chunks_per_article)
    assert len(r.chunks) == len(plain)  # the budget never costs us the passages we would have sent anyway


def test_citation_keys_use_readable_sections():
    assert section_label("body") == "Body" and section_label("results", "3. Results") == "3. Results"
    chunks = [{"pmid": "1", "section": "body", "section_title": None, "chunk_id": "1:body:0"}]
    text, cites, invalid, _ = validate_citations("A finding [PMID:1 §Body].", chunks)
    assert not invalid and cites[0].pmid == "1"


def test_review_articles_are_marked_for_the_attribution_label(svc, fake_hybrid):
    """A primary paper must never be labelled "(reported in review)": only review articles carry the marker,
    on the article header when it is sent whole and on each passage line otherwise."""
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    svc.db[mongo.ARTICLES].update_one({"_id": "900001"}, {"$set": {"study_types": ["review"]}})
    svc.db[mongo.ARTICLES].update_one({"_id": "900002"}, {"$set": {"study_types": ["animal"]}})

    svc.settings.full_article_top_n = 0  # every article appears as ranked passages
    ctx = build_context(rp.retrieve(svc, "Does empagliflozin reduce cardiac fibrosis?").chunks, [])
    lines = [ln for ln in ctx.splitlines() if ln.startswith("[PMID:")]
    assert lines and all("REVIEW ARTICLE" in ln for ln in lines if "900001" in ln)
    assert not any("REVIEW ARTICLE" in ln for ln in lines if "900002" in ln)

    svc.settings.full_article_top_n = 4  # whole articles: the marker is on the header
    ctx = build_context(rp.retrieve(svc, "Does empagliflozin reduce cardiac fibrosis?").chunks, [])
    heads = [ln for ln in ctx.splitlines() if ln.startswith("### COMPLETE ARTICLE")]
    assert len(heads) == 2
    assert all("REVIEW ARTICLE" in h for h in heads if "900001" in h)
    assert not any("REVIEW ARTICLE" in h for h in heads if "900002" in h)


def test_greek_letters_keep_entities_apart():
    """TGF-beta and TGF-alpha are different molecules: stripping the Greek letter would merge them into one node."""
    from app.graph.extractor import EntityX, norm
    from app.graph.normalizer import local_id
    assert norm("TGF-β") != norm("TGF-α")
    assert norm("IL-1β") != norm("IL-1α")
    assert local_id(EntityX(name="TGF-β", label="Gene")) != local_id(EntityX(name="TGF-α", label="Gene"))
    assert norm("NF-κB") == "nf kappab" and norm("TNF-α") == "tnf alpha"


def test_nameless_entities_never_share_one_node():
    """A name that normalises to nothing must not become a shared id, or every such entity merges together."""
    from app.graph.extractor import EntityX, norm
    from app.graph.normalizer import local_id
    for name in ("—", "...", "::"):
        assert norm(name) == "" and local_id(EntityX(name=name, label="Gene")) == ""


def test_graph_cleanup_targets_entities_only_and_batches(svc):
    """Cleanup must never touch Article, Study or Chunk nodes, and must keep deleting until none are left."""
    from app.graph import cleanup
    from app.graph.queries import ENTITY_LABELS

    seen: list[dict] = []

    def read(cypher, **params):
        seen.append(params)
        assert "Article" not in cypher and "Study" not in cypher and "Chunk" not in cypher
        return [{"label": "Gene", "n": 3}, {"label": "Drug", "n": 1}]

    assert cleanup.orphan_counts(read) == {"Gene": 3, "Drug": 1}
    assert seen[0]["labels"] == list(ENTITY_LABELS)

    remaining = [2, 2, 1]  # two full batches then a short one: the short batch ends the loop

    class Counters:  # what neo4j's write() actually returns: summary counters, not rows
        def __init__(self, n):
            self.nodes_deleted = n

    def write(cypher, **params):
        assert "DELETE n" in cypher and "RETURN" not in cypher and params["batch"] == 2
        return Counters(remaining.pop(0) if remaining else 0)

    assert cleanup.delete_orphans(write, batch=2) == 5 and remaining == []
    assert cleanup.deleted_count(None) == 0 and cleanup.deleted_count(Counters(7)) == 7


def test_graph_stage_skips_rows_that_were_never_ingested(svc):
    """--stages graph over the whole workbook must skip un-ingested rows cleanly, not crash on each one."""
    ing = Ingestor(svc)
    ing.run([target("900002", "PMC900002")])
    out = ing.run([target("900002", "PMC900002"), target("111111"), target("222222")], stages=("graph",), force=True)
    assert out["run"]["errors"] == 0 and out["run"]["skipped"] == 2
    assert svc.db[mongo.ARTICLES].count_documents({}) == 1  # nothing was created for the skipped rows
    with pytest.raises(LookupError, match="not in the corpus"):
        ing.graph("333333")  # a direct call still reports the reason instead of an AttributeError


@pytest.mark.parametrize("workers", [1, 3])
def test_one_article_blowing_up_never_aborts_the_run(svc, monkeypatch, workers):
    """A failure outside run_one's own error handling must be recorded against that article, not kill the run."""
    import app.ingestion.pipeline as pl
    real = pl.find_existing

    def boom(db, t):
        if t.pmid == "900001":
            raise RuntimeError("transient database blip")
        return real(db, t)

    monkeypatch.setattr(pl, "find_existing", boom)
    out = Ingestor(svc).run([target("900002", "PMC900002"), target("900001")], workers=workers)
    assert out["run"]["errors"] == 1 and out["articles_by_status"] == {"graphed": 1}  # the other one still landed


def test_a_graph_facts_own_passage_always_reaches_the_answer(svc, fake_hybrid, monkeypatch):
    """Claude is given the fact regardless, so if the reranker drops its chunk the answer cites a finding whose
    surrounding text was never shown, and that article can never be picked for a full read."""
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    orphan = svc.db[mongo.CHUNKS].find_one({"pmid": "900001"})

    def graph_with_a_fact(question, read, llm=None, **kw):
        return {"pmids": [], "chunk_ids": [], "studies": [], "terms": [], "entities": [],
                "facts": [{"source": "x", "rel": "AFFECTS", "target": "y", "pmid": "900001",
                           "chunk_id": orphan["_id"]}]}

    monkeypatch.setattr(rp, "graph_retrieve", graph_with_a_fact)
    svc.settings.rerank_top_k, svc.settings.max_chunks_per_article = 1, 1
    svc.settings.full_article_top_n = 0
    r = rp.retrieve(svc, "Does empagliflozin reduce cardiac fibrosis?")
    assert orphan["_id"] in {c["_id"] for c in r.chunks}


def test_a_long_article_cannot_monopolise_the_candidate_pool(svc, monkeypatch):
    """A 200-chunk guideline has 200 chances to fill a 40-slot pool; a 20-chunk review has 20. Without a cap
    before reranking, the short article never reaches the reranker however relevant it is."""
    # The long article ranks ahead of everything; the short one is last, as it would be if its chunks were
    # being squeezed out. Other articles stand in for the rest of a real corpus, so leftover slots are not
    # simply handed back to the long article.
    long_doc = [{"_id": f"long:{i}", "chunk_id": f"long:{i}", "pmid": "LONG", "section": "body",
                 "text": f"t{i}", "score": 1.0, "order": i} for i in range(200)]
    others = [{"_id": f"a{a}:{i}", "chunk_id": f"a{a}:{i}", "pmid": f"A{a}", "section": "body",
               "text": f"o{i}", "score": 0.95, "order": i} for a in range(20) for i in range(3)]
    short_doc = [{"_id": f"short:{i}", "chunk_id": f"short:{i}", "pmid": "SHORT", "section": "body",
                  "text": f"s{i}", "score": 0.9, "order": i} for i in range(20)]

    def all_of_it(db, query, qvec, filters=None, limit=60, **kw):
        return {"chunks": long_doc + others + short_doc, "mode": "test", "vector": [], "text": []}

    monkeypatch.setattr(rp, "hybrid_search", all_of_it)
    monkeypatch.setattr(rp, "graph_retrieve", lambda *a, **k: {"pmids": [], "chunk_ids": [], "facts": [],
                                                               "studies": [], "entities": []})
    svc.settings.retrieve_candidates, svc.settings.candidate_chunks_per_article = 40, 8
    svc.settings.full_article_top_n, svc.settings.rerank_top_k = 0, 40

    r = rp.retrieve(svc, "anything", rerank=False)
    capped = [c["pmid"] for c in r.chunks]
    assert capped.count("LONG") <= 8                      # its share, not its length
    assert len(set(capped)) >= 10                         # the pool stays varied

    svc.settings.candidate_chunks_per_article = 0         # cap off: length alone buys the pool
    uncapped = [c["pmid"] for c in rp.retrieve(svc, "anything", rerank=False).chunks]
    assert uncapped.count("LONG") > 8 and len(set(uncapped)) < len(set(capped))
