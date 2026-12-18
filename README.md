# ResearchOS v2 (researchos-v2)

Biomedical research intelligence for scientists. Upload your own PDFs (or, optionally, a PubMed article
workbook); ResearchOS parses the **full text**, keeps **every study type** (human, animal, ex vivo, in vitro) as
direct evidence, builds an evidence graph, and answers research questions with citations to the document and section.

v2 is the researchoscv code with low-cost **API models** in place of the self-hosted ones:

| Role | researchoscv | researchos-v2 |
|---|---|---|
| Answers | Claude Sonnet 5.5 | **Claude Haiku 5.5** (or Gemini with `LLM_PROVIDER=gemini`) |
| Graph extraction, scope check | Claude Haiku 5.5 | Claude Haiku 5.5 |
| Embeddings | fastembed `BAAI/bge-large-en-v1.5` / bge-m3, 1024-d, self-hosted | **`gemini-embedding-2`**, 768-d, API (cached) |
| Reranking | fastembed `BAAI/bge-reranker-base` / v2-m3, self-hosted | **one LLM call per question** (Haiku 5.5) |
| Tracing / evals | Langfuse | **LangSmith** (traces with cost, datasets, experiments, LLM-judge) |
| Databases | Atlas `researchoscv`, Aura `researchoscv` | **new** Atlas `researchos-v2` / db `researchos_v2`, new Aura `researchos-v2` |
| Corpus | Excel workbook of ~192 links | **your own PDFs**; the workbook is optional and never auto-ingested |

The app refuses to start against the old `researchoscv` instances. Rough costs are in
[docs/COST_ESTIMATE.md](docs/COST_ESTIMATE.md). Design and data model: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Derived from [ImprintLab/Medical-Graph-RAG](https://github.com/ImprintLab/Medical-Graph-RAG) (MIT); see [NOTICE](NOTICE).

```
backend/app/
  api/          FastAPI app: /api/uploads/documents, /api/documents, /api/ask, /api/search, /api/ingest, /api/eval, dashboards
  core/         config, llm (Claude / Gemini), pricing (cost + budget), tracing (LangSmith)
  db/           mongo.py, neo4j.py, bootstrap.py (collections, 768-d vector index, constraints)
  ingestion/    pdf_store + pdf_parser (your PDFs), estimate, excel_loader, id_resolver, corpus_check, europepmc,
                parser (JATS), chunker, study_classifier, pipeline
  models_ml/    embedder (Gemini + Mongo cache), reranker (LLM)
  graph/        extractor (strict JSON), normalizer (MeSH/RxNorm/HGNC), writer (MERGE + provenance), queries
  retrieval/    graph_retriever, hybrid_retriever ($rankFusion / RRF), fusion, pipeline
  generation/   prompts (grouped by study type), answer (citation validation), conversation
  eval/         questions loader, run_eval, langsmith_eval (datasets, experiments, judge)
  web/static/   dashboards
infra/          provision/ (atlas.sh, neo4j.md, aura.sh), .env.example
render.yaml     Render Blueprint (one web service: researchos-v2-api)
```

## Quick start: test with your own PDFs

```bash
cp infra/.env.example .env      # fill in: MONGODB_URI, NEO4J_*, ANTHROPIC_API_KEY, GEMINI_API_KEY, LANGSMITH_API_KEY
cd backend
pip install -e ".[pdf,dev]"
python -m app.db.bootstrap --all --wait
uvicorn app.api.main:app --reload            # open http://localhost:8000/ingest
```

On **/ingest → Your own PDFs**, choose files and press **Upload and ingest**. A PDF whose PMID can be found (file
name, PMID printed in it, or its DOI) is filed and cited by PMID with PubMed's metadata; its text still comes from your
PDF. PDFs are stored in GridFS, so files up to the 40 MB upload limit fit (a MongoDB document alone is capped at 16 MB). Each PDF becomes a document
`doc_<sha256[:12]>` (the same file uploaded again updates the same document), with an estimated cost shown before the
job runs. One job parses, chunks, embeds and graphs them; the list shows each document's status and a × to delete it
everywhere (MongoDB, embedding cache, Neo4j). Then ask questions on **/search**: under every answer, "N in / M out tokens · K calls · $cost" opens a per-step
breakdown (off-topic check, graph lookup, question embedding, rerank, answer). `/api/ask` and `/api/search` return the
same numbers as `usage`; a repeat answered from history shows $0 plus what the original cost.
To start over, `python3 -m app.db.reset` deletes all data (keeps indexes; asks you to type the database name).
`GET /api/health` reports MongoDB, Neo4j, embedder, LLM status and the active models.

## 1. Provision

See [infra/provision/README.md](infra/provision/README.md):

```bash
cp infra/.env.example .env                      # then fill in; .env is git-ignored
infra/provision/atlas.sh                        # NEW Atlas project/cluster researchos-v2, db researchos_v2
# NEW Neo4j AuraDB instance researchos-v2: infra/provision/neo4j.md (one Free instance per tenant)
```

Both are managed services, so no local database is needed: Atlas M0 and AuraDB Free run the same vector,
search and graph features the deployed app uses.

## 2. Bootstrap

```bash
cd backend
pip install -e ".[pdf,dev]"                     # no local models: LLM, embeddings and rerank are API calls
python -m app.db.bootstrap --all --wait         # collections, indexes, chunk_vec (768-d) + chunk_text, Neo4j constraints
```

## 3. Optional: PubMed workbook (corpus check, then ingest)

Nothing here runs unless you upload a workbook (on /ingest, under "Optional: PubMed article workbook") and press
**Start ingestion**, or run the CLI with an explicit `--excel` path.

```bash
# workbooks stay local and git-ignored (data/input/), or upload them on /ingest and /eval
# relative data paths resolve against the repository root
python -m app.ingestion.excel_loader ../data/input/articles.xlsx       # shows sheets, headers, column mapping
python -m app.ingestion.corpus_check ../data/input/articles.xlsx   # -> data/reports/corpus_check.{xlsx,md}
python -m app.ingestion.pipeline --excel ../data/input/articles.xlsx --load-questions
python -m app.ingestion.pipeline --pmids ../data/pmids.txt               # rebuild from the PMID list
```

Every ingestion job stops starting new articles once its estimated spend passes `MAX_JOB_COST_USD` (default $5);
the job summary reports `estimated_cost_usd`. Ingestion is idempotent per PMID / document id (upserts and MERGE keyed by PMID / chunk_id), resumes after failures, and
refuses to start when the workbook has more unique articles than `MAX_ARTICLES` instead of silently dropping
some. `--stages parse,embed,graph`, `--force` and `--limit N` are available. Each run logs articles by status,
chunk totals, MongoDB storage and Neo4j node/relationship counts.

## 4. Run

```bash
uvicorn app.api.main:app --reload             # http://localhost:8000/ingest, /search, /eval
curl -u x:$DASHBOARD_PASSWORD -H 'X-ROS-Request: 1' -H 'Content-Type: application/json' \
     -d '{"question":"What is the role of TGF-β signaling in cardiac fibrosis?"}' localhost:8000/api/ask
```

**PDFs for workbook articles.** (Different from "Your own PDFs" above.) Europe PMC JATS XML is always preferred; a PDF is the fallback for a paper with no
open-access body, and is parsed into the same sections, chunks and embeddings. Two sources, disk first:
`PDF_DIR/<PMID>.pdf` for the CLI, and PDFs uploaded on the ingest dashboard (`POST /api/uploads/pdfs`), which
are kept in Mongo so they survive a restart and work on a host with an ephemeral disk. An upload is tied to one
article by its file name when that is a PMID or PMCID, else by a PMID or DOI printed in the PDF (resolved through
NCBI); a file that yields neither is reported back rather than guessed at. Uploading alone changes nothing: use
"Ingest PDF articles" on the dashboard, which runs parse, chunk, embed and graph (forced) for the articles that
have a PDF and nothing else - unlike "Start ingestion", which runs the whole workbook.

**Full-article answers.** No article may take more than `CANDIDATE_CHUNKS_PER_ARTICLE` (default 8) of the
candidate slots, so a long document cannot crowd out shorter papers before reranking. Ranking then chooses the
articles; the LLM reads them whole. The best-ranked
`FULL_ARTICLE_TOP_N` (default 4) articles are expanded to every chunk in document order, within
`CONTEXT_TOKEN_BUDGET`, so no study is missed because its passage ranked low and no finding is cut off
mid-sentence. Human, animal, ex vivo and in vitro studies are all reported as direct evidence under their own
headings. A result the cited article attributes to other work is marked `(reported in review)` when that article is
a review and `(cited from other work)` when it is not, so a primary paper is never called a review; either way the
label is provenance, not a downgrade. Each extra full article is roughly 8k input tokens: raising `FULL_ARTICLE_TOP_N`
costs proportionally more per question, lowering it to 0 restores passage-only retrieval.

**Entity identity across articles.** Entities are normalised to shared ids (RxNorm, HGNC, MeSH, else
`LOCAL:<label>:<name>`) and MERGEd, so the same drug or gene is one node however many articles mention it.
Relationships keep `{pmid, chunk_id}` in their merge key, so two articles reporting the same claim stay two edges
with their own provenance rather than collapsing into one. Name normalisation spells out Greek letters, so
TGF-beta and TGF-alpha (or IL-1beta and IL-1alpha) stay separate entities; a name with no normalised form is
dropped rather than given a shared id. Changing an id leaves the old node behind:
`python -m app.graph.cleanup [--delete]` reports and removes entity nodes nothing points at.

**Off-topic questions.** One cheap extraction-model call per question decides whether the question belongs to
biomedical research at all. It runs first, on its own, so a question outside that scope (weather, coding,
chit-chat) costs that one call - roughly $0.00004, about 25,000 such questions per dollar - and nothing else:
no graph call, no search, no articles sent to the LLM, no answer call. Verdicts are cached by question text and
never expire (whether a question is biomedical does not depend on what has been ingested), so a repeat costs
nothing at all. An in-scope question pays the same call, about half a second, before retrieval starts. The check is deliberately one-sided - any question a
life scientist might ask is in scope, and it fails open if the model errors - because refusing a real question
costs more than answering an odd one. "In scope but not in this corpus" is NOT off topic: that question is
answered normally and the answer reports the evidence gap. Set `SCOPE_CHECK=0` to turn it off.

**Conversations.** `/api/ask` returns a `conversation_id`. Send it back with the next question to ask a follow-up:
the follow-up is rewritten into a standalone question for search (shown as "Searched as …"), and the last three
turns are given to the LLM as context (never as citable evidence). `GET /api/conversations` lists history,
`GET /api/conversations/{id}` reloads a thread, `DELETE` removes it from history (answers are kept).
A first question asked again with the same corpus, settings and model returns the saved answer with no API call;
re-ingestion or any setting change invalidates it, and `"regenerate": true` forces a fresh answer.
History is shared by everyone who has the dashboard password (there are no per-user accounts yet).

### Answer quality steps

Three steps around answer generation (`app/generation/quality.py`), on by default. Each one fails open, so a
broken step never blocks an answer.

| Step | What it does | Cost / time |
|---|---|---|
| `ANSWER_PLAN` | splits the question into the parts a complete answer must cover; the answer reports each part's coverage | one small call, runs alongside retrieval |
| `ASPECT_SEARCH` | a part with no evidence at all gets one targeted search (hybrid + rerank), adding up to `ASPECT_SEARCH_MAX_CHUNKS` passages | only when a part is uncovered; no LLM call |
| `CITATION_CHECK` | checks every cited sentence, summary bullet and evidence row against the passages it cites; unsupported claims are removed and listed | parallel batches on the extraction model, ~5-10 s |

Findings an article only cites from other work now go under "Reported in reviews and other work" (with their
material in brackets); the material headings hold only studies the cited article performed. Answers carry
`aspects` and `citation_check`; eval rows add `claims_removed`, `removed_claims` and `aspects_covered`.
Compare with the steps off: `python -m app.eval.run_eval --pack ... --compare CITATION_CHECK=false`.

## 5. Evaluate (LangSmith)

With `LANGSMITH_API_KEY` set, every LLM, embedding and rerank call is traced in the LangSmith project
`researchos-v2` with token counts and cost, and each eval run is a **LangSmith experiment** on the dataset
`researchos-v2-questions` (synced from the loaded questions; re-pushing updates examples by `q_id`).

```bash
# load questions (+ optional golden expected answers) from files you upload on /eval or pass by path
QUESTIONS_FILE=../data/input/questions.xlsx python -m app.eval.run_eval --load --retrieval-only

python -m app.eval.run_eval --retrieval-only                 # cheap tuning: recall + evidence coverage, no answers
python -m app.eval.run_eval                                  # full answers with Haiku 5.5 -> experiment + workbook
python -m app.eval.run_eval --compare CLAUDE_MODEL=claude-sonnet-5-5   # same dataset, second experiment
python -m app.eval.run_eval --questions Q2,Q6 --no-judge     # a few questions, skip the LLM judge
```

Scores per question (in LangSmith and in `data/reports/eval_<date>.{md,xlsx}`):
- recall@5/10/15 against expected PMIDs / document ids (before/after rerank, with/without graph);
- citation validity, study-type coverage, golden key-point coverage (evidence and answer), abstract-only reliance;
- **groundedness** (share of the answer's claims supported by the retrieved evidence) and **answer relevance**,
  judged by the cheap model (`EVAL_JUDGE_MODEL` to change it);
- cost (USD, from token usage) and latency; verdict / comment columns for scientists in the workbook.

### Knowledge-pack eval set (MVP 10 questions)

The scientists' knowledge pack is a JSON eval file (`researchos_evals.json`, kept git-ignored in
`data/input/` with the other question files): 10 cardiovascular questions, each with a reference framework,
expert-chosen PMIDs, key points (required/optional, each with a short `match` phrase) and the pack's rubric.

```bash
python -m app.eval.run_eval --pack ../data/input/researchos_evals.json            # load + run only the pack
python -m app.eval.run_eval --pack ../data/input/researchos_evals.json --questions RQ-03,RQ-08
```

Pack questions get the usual scores (recall against the expert PMIDs, key-point coverage via the `match`
phrases, citation validity, ...) plus, in LangSmith experiments, a **rubric judge**
(`app/eval/knowledge_pack.py`): retrieval relevance, coverage, citation correctness, evidence-type
classification, contradiction handling and unsupported claims, each 0-2; hard fails (fabricated PMID/DOI/quote,
current-state claims from static PDFs only, copying the reference); required key-point coverage; and
`rubric_pass` (no hard fail, every dimension >= 1, mean >= 1.5, as set in the file). The reference answers are
grading frameworks, not sources. The pack still requires scientists to audit every citation by hand.

The /eval dashboard runs the same experiment and links to it. `--compare` accepts LLM, rerank and retrieval
settings (`CLAUDE_MODEL`, `LLM_PROVIDER`, `GEMINI_MODEL`, `RERANK_MODEL`, `FULL_ARTICLE_TOP_N`, ...) but not
`EMBED_*`, which would need re-ingestion. Answers are cached: a rerun only pays for questions whose question,
settings, prompt version or corpus changed (`--no-cache` to force).

## Deploy on Render

Render Dashboard → New → Blueprint → this repository. `render.yaml` creates one web service, `researchos-v2-api`
(no models service). Enter the `sync: false` secrets when prompted, add the service's outbound IPs to the Atlas
access list, run `python -m app.db.bootstrap --all --wait` in the Render Shell, then use `/ingest`.

## Tests

```bash
cd backend && pytest -q                         # unit + pipeline + API tests (mongomock, fakes; no keys)
RUN_INTEGRATION=1 pytest -q -m integration      # real MongoDB + Neo4j; runs in CI, not locally
```

## Security

Secrets come only from the environment or the git-ignored `.env` (gitleaks runs in pre-commit and CI).
Atlas: IP allow-list (never `0.0.0.0/0`), least-privilege `researchos_v2_app`, TLS. Neo4j: `neo4j+s://` only.
The API requires a dashboard password when deployed, checks a CSRF header on writes and sets a strict CSP.
