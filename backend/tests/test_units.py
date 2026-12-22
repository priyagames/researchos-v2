"""Unit tests: parser, chunker, study classifier, id resolution, normaliser, RRF, citation validator."""
from __future__ import annotations

from openpyxl import Workbook

from app.graph.extractor import EntityX, extract_article, quote_ok
from app.graph.normalizer import Normalizer
from app.ingestion.chunker import chunk_article, estimate_tokens, split_sentences
from app.ingestion.corpus_check import check_rows, summarise
from app.ingestion.excel_loader import load_articles, load_questions
from app.ingestion.id_resolver import ids_from_row, parse_link
from app.ingestion.parser import Block, ParsedArticle, parse_jats, section_kind
from app.ingestion.study_classifier import classify_article, classify_chunk
from app.retrieval.fusion import rrf

from conftest import FIX, FakeLLM


def test_parser_sections_tables_figures():
    a = parse_jats((FIX / "jats_full.xml").read_text())
    assert (a.pmid, a.pmcid, a.doi, a.year) == ("900002", "PMC900002", "10.9999/syn.2024.002", 2024)
    kinds = [b.kind for b in a.blocks]
    assert kinds == ["abstract", "introduction", "methods", "results", "discussion", "table", "figure"]
    methods = a.blocks[2].text
    assert "Ex vivo perfusion." in methods and "Baseline characteristics" not in methods  # table not duplicated
    table = a.blocks[5].text
    assert "Group: TAC + empagliflozin; n: 10; EF (%): 51" in table
    assert all("thank nobody" not in b.text for b in a.blocks)  # acknowledgements skipped


def test_section_kind_mapping():
    assert section_kind("2. Materials and Methods") == "methods"
    assert section_kind("Results and Discussion") == "results"
    assert section_kind("Background") == "introduction"
    assert section_kind("Conclusions") == "conclusion"
    assert section_kind("TGF-β in fibroblast activation") == "body"


def test_chunker_never_crosses_sections_and_ids_are_deterministic():
    long = " ".join(f"Finding number {i} was observed in the cohort." for i in range(120))
    art = ParsedArticle(title="T", blocks=[Block("results", "Results", [long]), Block("discussion", "Discussion", ["Short point."])])
    c1 = chunk_article("1", art, 300, 500, 0.12)
    c2 = chunk_article("1", art, 300, 500, 0.12)
    assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
    assert c1[-1].chunk_id == "1:discussion:0" and c1[0].chunk_id == "1:results:0"
    assert all(c.section == "results" for c in c1[:-1])
    assert all("Short point" not in c.text for c in c1[:-1])
    assert max(c.token_count for c in c1) <= 500
    # overlap: consecutive results chunks share a sentence
    assert set(split_sentences(c1[0].text)) & set(split_sentences(c1[1].text))
    assert c1[0].embed_text.startswith("[T] [Results]")


def test_chunker_tables_are_single_chunks():
    a = parse_jats((FIX / "jats_full.xml").read_text())
    tables = [c for c in chunk_article("900002", a) if c.section == "table"]
    assert len(tables) == 1 and tables[0].text.startswith("Table 1 Baseline")


def test_sentence_split_keeps_abbreviations():
    assert split_sentences("Mice (e.g. C57BL/6) were used. Results followed.") == ["Mice (e.g. C57BL/6) were used.", "Results followed."]
    assert estimate_tokens("one two three four five six seven eight nine ten") == 13


def test_study_classifier_keeps_all_types():
    a = parse_jats((FIX / "jats_full.xml").read_text())
    types = classify_article(a, [], ["Animals", "Mice"])
    assert "animal" in types and "ex_vivo" in types
    assert classify_chunk("Isolated hearts were perfused ex vivo.", "methods", types) == "ex_vivo"
    assert classify_chunk("These data support antifibrotic effects.", "discussion", ["animal"]) == "animal"
    review = ParsedArticle(abstract="In this review we summarise TGF-beta signalling.", blocks=[])
    assert classify_article(review, ["Review"]) == ["review"]
    human = ParsedArticle(abstract="We randomised 300 patients in a clinical trial.", blocks=[])
    assert "human" in classify_article(human)
    assert classify_chunk("A 2018 mouse study used TAC.", "discussion", ["review"]) == "animal"
    assert classify_chunk("The review authors conclude that therapy is beneficial.", "conclusion", ["review"]) == "review"
    assert classify_chunk("PASMCs isolated from women showed reduced proliferation.", "results", ["human", "ex_vivo"]) == "ex_vivo"
    assert "human" in classify_article(ParsedArticle(
        abstract="Mutation frequency and disease penetrance were assessed in 1550 patients.",
        blocks=[]))


def test_link_parsing():
    assert parse_link("https://pubmed.ncbi.nlm.nih.gov/12446767/").pmid == "12446767"
    assert parse_link("https://pmc.ncbi.nlm.nih.gov/articles/PMC139860/").pmcid == "PMC139860"
    assert parse_link("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC139860").pmcid == "PMC139860"
    assert parse_link("https://europepmc.org/article/MED/12446767").pmid == "12446767"
    assert parse_link("https://europepmc.org/article/PMC/PMC139860").pmcid == "PMC139860"
    assert parse_link("https://doi.org/10.3389/fcvm.2026.1749548").doi == "10.3389/fcvm.2026.1749548"
    assert parse_link("https://www.publisher.com/doi/full/10.1161/CIRC.123.456?x=1").doi == "10.1161/circ.123.456"
    ids = ids_from_row("41717580", "12913529", None, ["https://pmc.ncbi.nlm.nih.gov/articles/PMC999/"])
    assert (ids.pmid, ids.pmcid) == ("41717580", "PMC12913529")  # explicit columns win over links


def _workbook(path, header_row=3):
    wb = Workbook()
    ws = wb.active
    ws.title = "Master"
    for _ in range(header_row - 1):
        ws.append(["Title banner"])
    ws.append(["Article ID", "Question IDs", "Article title", "PMID", "PMCID", "PubMed URL", "License", "XML validation"])
    ws.append(["R1", "Q2", "Paper one", "111", "PMC111", "https://pubmed.ncbi.nlm.nih.gov/111/", "CC BY", "Live byte-range signature confirmed"])
    ws.append(["R2", "Q2, Q6", "Paper two", None, None, "https://pubmed.ncbi.nlm.nih.gov/222/", "Unknown", "No authorized XML URL located"])
    ws.append(["R3", "Q6", "Paper one", "111", None, "https://pubmed.ncbi.nlm.nih.gov/111/", None, None])  # duplicate
    ws.append(["R4", "Q9", "No ids", None, None, "https://example.org/article", None, None])
    q = wb.create_sheet("Questions")
    q.append(["#", "Library Q", "Question", "Category"])
    q.append([1, "Q2", "What are the key signaling pathways in endothelial dysfunction?", "Mechanisms"])
    q.append([2, "Q6", "What are the molecular mechanisms of cardiac fibrosis?", "Mechanisms"])
    wb.save(path)


def test_excel_loader_and_offline_corpus_check(tmp_path):
    p = tmp_path / "a.xlsx"
    _workbook(p)
    t, rows = load_articles(p)
    assert t.sheet == "Master" and t.header_row == 3 and len(rows) == 4
    assert rows[1].question_ids == ["Q2", "Q6"] and rows[1].source_row == 5
    entries = check_rows(rows, None, tmp_path)
    assert [e.status for e in entries] == ["full_text_ok", "abstract_only", "duplicate", "unresolved"]
    assert entries[1].pmid == "222" and entries[2].duplicate_of_row == 4
    assert sorted(entries[0].question_ids) == ["Q2", "Q6"]  # duplicate's questions merged
    s = summarise(entries, max_articles=1)
    assert s["by_status"]["duplicate"] == 1 and s["over_cap"] == 1
    _, qs = load_questions(p)
    assert [q.q_id for q in qs] == ["Q2", "Q6"]


def test_normaliser_offline_ids_are_deterministic():
    n = Normalizer(None, online=False)
    e = n.normalize(EntityX("Cardiac Fibrosis", "Condition"))
    assert e.id == "LOCAL:condition:cardiac fibrosis"
    assert n.normalize(EntityX("cardiac  fibrosis", "Condition")).id == e.id


def test_rrf():
    fused = rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [x for x, _ in fused][:2] == ["b", "c"]
    assert abs(dict(fused)["b"] - (1 / 62 + 1 / 61)) < 1e-12


def test_empty_rank_fusion_falls_back_to_vector_and_text_search(monkeypatch):
    from app.retrieval import hybrid_retriever

    vector = {"_id": "32133741:abstract:0", "pmid": "32133741", "text": "target paper"}
    text = {"_id": "other:abstract:0", "pmid": "other", "text": "text match"}

    class Collection:
        def aggregate(self, pipeline):
            stage = pipeline[0]
            if "$rankFusion" in stage:
                return []
            if "$vectorSearch" in stage:
                return [vector]
            if "$search" in stage:
                return [text]
            raise AssertionError(f"unexpected pipeline stage: {stage}")

    class Database:
        def __getitem__(self, key):
            return Collection()

    monkeypatch.setattr(hybrid_retriever, "_rank_fusion_supported", None)
    result = hybrid_retriever.hybrid_search(Database(), "HFpEF", [0.1], limit=10)

    assert result["mode"] == "python_rrf"
    assert {chunk["pmid"] for chunk in result["chunks"]} == {"32133741", "other"}


def test_extractor_drops_unverified_and_invalid():
    a = parse_jats((FIX / "jats_full.xml").read_text())
    chunks = [{"chunk_id": c.chunk_id, "section": c.section, "section_title": c.section_title, "text": c.text,
               "token_count": c.token_count} for c in chunk_article("900002", a)]
    g = extract_article(FakeLLM(), "900002", a.title, chunks, ["animal"])
    assert [s.type for s in g.studies] == ["animal"]  # fabricated ex vivo quote dropped
    assert {r.type for r in g.relations} == {"TESTS", "AFFECTS"}
    assert g.dropped == 3
    assert quote_ok("reduced cardiac fibrosis in TAC mice", "Empagliflozin reduced cardiac fibrosis in TAC mice.")


def test_structured_falls_back_when_forced_tool_choice_is_rejected(monkeypatch):
    import anthropic
    import httpx

    from app.core.llm import ClaudeLLM, StructuredOutputMissing

    class Block:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class Resp:
        def __init__(self, content):
            self.content, self.stop_reason = content, "end_turn"
            self.usage = Block(input_tokens=1, output_tokens=1)

    calls = []

    class Messages:
        def create(self, **kw):
            calls.append(kw["tool_choice"]["type"])
            if kw["tool_choice"]["type"] == "tool":
                req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                raise anthropic.BadRequestError('tool_choice: type "tool" and "any" are not supported for this model',
                                                response=httpx.Response(400, request=req), body=None)
            if calls.count("auto") == 1:
                return Resp([Block(type="tool_use", name="answer", input={"answer_markdown": "ok"})])
            return Resp([Block(type="text", text="plain prose")])

    def build(force: bool = True):
        llm = ClaudeLLM.__new__(ClaudeLLM)
        llm._c = Block(messages=Messages())
        llm.answer_model = llm.extraction_model = "m"
        llm._forced_ok = {}
        llm._force_tool_choice = force
        return llm

    llm = build()
    assert llm.structured("s", "u", tool_name="answer", schema={"type": "object"}) == {"answer_markdown": "ok"}
    assert calls == ["tool", "auto"]
    try:  # second call skips the forced attempt; prose is surfaced for the caller to use
        llm.structured("s", "u", tool_name="answer", schema={"type": "object"})
        raise AssertionError("expected StructuredOutputMissing")
    except StructuredOutputMissing as exc:
        assert exc.text == "plain prose"
    assert calls == ["tool", "auto", "auto"]

    calls.clear()  # FORCE_TOOL_CHOICE=0: the rejected attempt is never made, not even once per process
    build(force=False).structured("s", "u", tool_name="answer", schema={"type": "object"})
    assert calls == ["auto"]


def test_corpus_check_marks_outages_as_check_failed(tmp_path):
    from app.ingestion.excel_loader import ArticleRow
    from app.ingestion.id_resolver import Ids, ServiceUnavailable

    class Down:
        def fill(self, ids):
            return ids, {"pmid": "111", "pmcid": "PMC111", "isOpenAccess": "Y"}

        def has_fulltext_xml(self, pmcid):
            raise ServiceUnavailable("fullTextXML unavailable (503)")

    class Gone:
        def fill(self, ids):
            raise ServiceUnavailable("search unavailable (503)")

    row = ArticleRow(6, "S", "R1", "t", "111", "PMC111", None, None, [], [])
    e = check_rows([row], Down(), tmp_path, verify_xml=True)[0]
    assert e.status == "check_failed" and "rerun" in "; ".join(e.notes)
    e = check_rows([row], Gone(), tmp_path)[0]
    assert e.status == "check_failed"
    assert Ids  # imported for clarity


def test_corpus_check_uses_record_without_xml_download(tmp_path):
    from app.ingestion.excel_loader import ArticleRow

    class R:
        def fill(self, ids):
            return ids, {"pmid": "111", "pmcid": "PMC111", "isOpenAccess": "Y", "inEPMC": "Y"}

        def has_fulltext_xml(self, pmcid):
            raise AssertionError("XML must not be downloaded by default")

    row = ArticleRow(6, "S", "R1", "t", "111", "PMC111", None, None, [], [])
    assert check_rows([row], R(), tmp_path)[0].status == "full_text_ok"


def test_corpus_check_stops_calling_when_service_is_down(tmp_path):
    from app.ingestion.excel_loader import ArticleRow
    from app.ingestion.id_resolver import ServiceUnavailable
    calls = []

    class Down:
        def fill(self, ids):
            calls.append(1)
            raise ServiceUnavailable("search unavailable (503)")

    rows = [ArticleRow(i, "S", f"R{i}", f"title {i}", str(1000 + i), None, None, None, [], []) for i in range(30)]
    out = check_rows(rows, Down(), tmp_path)
    assert len(calls) == 10 and all(e.status == "check_failed" for e in out)


def test_normalizer_skips_names_no_vocabulary_can_hold():
    """Study-specific constructs cost 2-4 NLM round trips each before failing; they go straight to a local id."""
    from app.graph.normalizer import worth_lookup
    for name in ("empagliflozin", "cardiac fibrosis", "TGF-β", "PDE5 inhibitors", "miR-181b-5p", "Sugen 5416"):
        assert worth_lookup(name), name
    for name in ("Hollow Prussian blue nanoparticles encapsulating betamethasone sodium phosphate",
                 "Atorvastatin-pretreated mesenchymal stem cell-derived extracellular vesicles",
                 "DSS/PB@BSP", ""):
        assert not worth_lookup(name), name


def test_truncated_tool_output_is_never_passed_off_as_an_answer():
    """Hitting max_tokens mid-tool-call returns a partial dict; returning it silently is how a blank answer
    reaches the user looking successful."""
    import pytest

    from app.core.llm import ClaudeLLM, OutputTruncated

    class Block:
        type, name = "tool_use", "answer"

        def __init__(self, data):
            self.input = data

    class Resp:
        def __init__(self, data, stop):
            self.content, self.stop_reason = [Block(data)], stop

    llm = ClaudeLLM.__new__(ClaudeLLM)
    llm.answer_model = llm.extraction_model = "m"
    llm._forced_ok, llm._force_tool_choice = {}, False

    llm._create = lambda *a, **k: Resp({"answer_markdown": "done"}, "tool_use")
    assert llm.structured("s", "u", tool_name="answer", schema={}) == {"answer_markdown": "done"}

    llm._create = lambda *a, **k: Resp({}, "max_tokens")
    with pytest.raises(OutputTruncated) as got:
        llm.structured("s", "u", tool_name="answer", schema={}, max_tokens=4000)
    assert got.value.partial == {} and got.value.max_tokens == 4000


def test_truncated_question_entities_are_still_used():
    """A cut-off entity list is a usable prefix, unlike a cut-off answer: losing it would drop graph retrieval."""
    from app.core.llm import OutputTruncated
    from app.retrieval.graph_retriever import question_terms

    class Cut:
        def structured(self, *a, **k):
            raise OutputTruncated("question_entities", {"entities": [{"name": "TGF-β", "label": "Pathway"}]}, 2000)

    assert question_terms("What drives cardiac fibrosis?", Cut()) == [{"name": "TGF-β", "label": "Pathway"}]

    class CutEmpty:
        def structured(self, *a, **k):
            raise OutputTruncated("question_entities", {}, 2000)

    names = [e["name"] for e in question_terms("What drives cardiac fibrosis?", CutEmpty())]
    assert "fibrosis" in names  # nothing usable arrived: fall back to keywords from the question


def test_pdf_identify_prefers_the_filename_then_the_printed_ids(monkeypatch):
    from app.ingestion import pdf_store

    class Ids:
        def __init__(self, pmid=None, pmcid=None):
            self.pmid, self.pmcid = pmid, pmcid

    class Resolver:
        def idconv(self, doi):
            return Ids(pmid="12345678") if doi == "10.1172/jci94753" else Ids()

    monkeypatch.setattr(pdf_store, "_pdf_text", lambda d, pages=2: "")
    assert pdf_store.identify("28891814.pdf", b"%PDF")[0] == "28891814"
    assert pdf_store.identify("PMC5617658.pdf", b"%PDF")[0] == "PMC5617658"

    monkeypatch.setattr(pdf_store, "_pdf_text", lambda d, pages=2: "J Clin Invest. doi:10.1172/JCI94753 .")
    assert pdf_store.identify("whatever.pdf", b"%PDF", Resolver())[0] == "12345678"

    monkeypatch.setattr(pdf_store, "_pdf_text", lambda d, pages=2: "doi:10.9999/unknown")
    pmid, why = pdf_store.identify("whatever.pdf", b"%PDF", Resolver())
    assert pmid is None and "not in PubMed" in why
