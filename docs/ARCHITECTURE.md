# ResearchOS v2 (researchos-v2) architecture

ResearchOS is a biomedical research-intelligence MVP for cardiology. It reads full articles (Europe PMC
open-access JATS XML, or user-supplied PDFs; abstracts when neither exists), reports every study type
(human, animal, ex vivo, in vitro) as direct evidence, and cites every claim by PMID and section.

```mermaid
flowchart LR
  subgraph Input
    X[articles.xlsx<br/>article links] --> R[excel_loader + id_resolver]
    Q[questions.xlsx<br/>25 eval questions]
  end
  R --> CC[corpus_check<br/>full_text_ok / abstract_only /<br/>unresolved / duplicate]
  R --> EP[Europe PMC REST<br/>metadata + fullTextXML]
  EP --> RAW[(data/raw<br/>JATS + JSON)]
  EP --> P[parser<br/>sections, tables, figures]
  PDF[data/input/pdfs] --> P
  P --> SC[study_classifier] --> CH[chunker<br/>300-500 tok, 12% overlap<br/>pmid:section:index]
  CH --> M[(MongoDB Atlas M0<br/>db researchos_v2<br/>articles, chunks)]
  CH --> EMB[embedder<br/>gemini-embedding-2, 768-d<br/>+ Mongo cache] --> M
  CH --> EX[LLM extraction, Haiku 5.5<br/>strict JSON + quote check] --> NO[normalizer<br/>MeSH / RxNorm / HGNC] --> G[(Neo4j AuraDB<br/>instance researchos-v2)]

  subgraph Ask
    U[question] --> QE[question entities<br/>Haiku 5.5] --> GR[graph retrieval<br/>PMIDs, chunk_ids, facts]
    GR --> HY
    U --> HY[hybrid search<br/>$rankFusion: $vectorSearch + $search<br/>with and without graph filter]
    HY --> RR[LLM rerank, one Haiku 5.5 call<br/>60 -> 15]
    RR --> GEN[Haiku 5.5 answer<br/>grouped by study type]
    GR --> GEN
    GEN --> CV[citation validator] --> A[(answers)]
  end
  M -.-> HY
  G -.-> GR
  LS[LangSmith] -.traces + cost.- EX & HY & RR & GEN & EMB
```

## Components

| Concern | Choice | Where |
|---|---|---|
| Primary store | MongoDB Atlas M0, NEW cluster `researchos-v2`, database `researchos_v2`: articles, chunks + vectors, app collections | `app/db/mongo.py`, `app/db/bootstrap.py` |
| Vector + keyword search | Atlas Vector Search index `chunk_vec`, Atlas Search index `chunk_text` (lucene.english). Only these two (M0 limit) | `app/retrieval/hybrid_retriever.py` |
| Graph | NEW Neo4j AuraDB instance `researchos-v2`, database `neo4j`; Neo4j 5.26 + APOC locally | `app/db/neo4j.py`, `app/graph/*` |
| Embeddings | Gemini API `gemini-embedding-2` at `EMBED_DIM`=768, L2-normalized in the app; task types RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY; identical text is never embedded twice (`embed_cache`) | `app/models_ml/embedder.py` |
| Rerank | One structured LLM call per question scores the candidate pool 0-10 (passages clipped to ~300 tokens); falls back to the fused order on failure | `app/models_ml/reranker.py` |
| LLM | `claude-haiku-5-5` via the Anthropic SDK for answers, extraction, scope check and rerank (prompt caching on system prompts); or Gemini (`LLM_PROVIDER=gemini`, `GEMINI_MODEL`). `CONTEXT_TOKEN_BUDGET` keeps every call under Haiku 5.5's 100K-token price tier | `app/core/llm.py` |
| Tracing / evals | LangSmith runs for ingest, parse, embed, extract, graph, retrieve, hybrid search, rerank, generate; model calls carry token usage and cost from `core/pricing.py`. Evals are LangSmith experiments with metric and LLM-judge evaluators | `app/core/tracing.py`, `app/eval/langsmith_eval.py` |
| API + UI | FastAPI; dashboards for ingestion, search and evaluation served from the same service | `app/api/main.py`, `app/web/static/` |

## Data model

**MongoDB `researchos_v2`**

- `articles` (`_id` = PMID): identifiers, title, abstract, journal, year, authors, MeSH, `study_types[]`,
  `full_text_available`, `full_text_source` (europepmc | user_pdf | none), `license`, `source_row`,
  `source_link`, `question_ids[]`, `ingest_status` (pending | parsed | embedded | graphed | failed), `ingest_version`.
- `chunks` (`_id` = `chunk_id` = `{pmid}:{section}:{index}`): section kind and title, order, `study_type`,
  year, `full_text_available`, text, token count, `embedding`, `embed_model`. The `[Title] [Section]` header
  is added only to the text that is embedded, not stored.
- `users`, `projects`, `queries`, `answers` (answer, citations, graph facts, study-type breakdown,
  invalid citations, LangSmith trace id), `eval_questions`, `eval_runs`, plus `ingest_jobs`, `uploads`
  (workbooks uploaded through the dashboard) and `entity_cache` (normaliser lookups).

**Neo4j** (constraints from `python -m app.db.bootstrap --neo4j`)

```
(:Article {pmid, title, year, journal, full_text_available})
(:Study {study_id, pmid, type, design, species, n, population})
(:Chunk {chunk_id, pmid, section})            pointer only; text stays in MongoDB
(:Entity:Drug|Gene|Condition|Outcome|Biomarker|Population|Pathway|Procedure {id: "ENT:<normalised name>", name, synonyms,
   entity_type, entity_types, ontology_id, mesh_id|rxnorm|hgnc})
   One node per name: a name extracted as different types in different papers (BMP10 as Gene and as Biomarker)
   is one node, labelled with the highest-priority type (Gene > Procedure > Drug > Pathway > Condition > Biomarker > Outcome
   > Population); every type seen is kept in entity_types. Names with the same meaning also become one node, by
   exact rules only (graph/concepts.py): the same RxNorm/HGNC id, the same MeSH id when the MeSH heading IS the
   name (so HFrEF and HFpEF, both "Heart Failure" in MeSH, stay apart), or an abbreviation the paper itself
   defines (never for genes). Each node keeps `keys`, `merge_ids` and a `merged_from` audit line per name folded in.
   Graphs written before this change are merged with `python3 -m app.graph.merge_entities --apply`.

(Article)-[:REPORTS]->(Study)-[:SUPPORTED_BY]->(Chunk)
(Study)-[:TESTS]->(Drug|Procedure)   (Study)-[:STUDIES]->(Condition)   (Study)-[:IN]->(Population)
(Study)-[:MEASURES]->(Outcome|Biomarker)
(Drug|Gene|Pathway)-[:AFFECTS {direction, effect_size, p_value, study_id}]->(Outcome|Biomarker|Condition)
(Gene|Biomarker)-[:ASSOCIATED_WITH {direction, study_id}]->(Condition|Outcome)
(Drug|Gene|Pathway)-[:REGULATES]->(Gene|Pathway|Biomarker)     (Gene)-[:PARTICIPATES_IN]->(Pathway)
```

Every relationship carries `pmid`, `chunk_id`, `extracted_by`, `confidence`; entity relationships also
carry the supporting quote. `Pathway`, `REGULATES` and `PARTICIPATES_IN` extend the spec because the
question set asks about signalling pathways (TGF-β, BMPR2, eNOS/NO).

## Retrieval and answer

1. The LLM lists the question's entities (with synonyms); they are matched against the Neo4j full-text
   index over entity names and synonyms.
2. Graph: studies linked to those entities and their supporting chunks, plus provenance-carrying facts.
3. Hybrid search in MongoDB with `$rankFusion` ($vectorSearch + $search); when the cluster does not
   support `$rankFusion` (it needs MongoDB 8.1+), both run separately and are fused with RRF (k = 60) in
   Python. It runs once with the graph's PMID filter and once without, and both lists plus the graph's own
   chunks are fused, so the graph can promote papers but never hide ones it missed.
4. The top `RETRIEVE_CANDIDATES` (60) are scored by one LLM rerank call; `RERANK_TOP_K` (15) go to the answer model.
5. The LLM answers under Human / Animal / Ex vivo / In vitro / Reviews headings, citing `[PMID:x §Section]`,
   labelling abstract-only sources and flagging conflicts and gaps.
6. Every citation is checked against the context (PMID and section); invalid ones are removed and
   reported, and the validity rate is stored with the answer and its LangSmith trace id.
7. Accuracy checks (`generation/verify.py`) run over the finished answer. A valid citation shows a claim points
   at a real passage, not that it says what the passage says, so each cited sentence is re-read against **its own
   passage alone** — the neighbouring passage in the answer prompt is what makes an overreach feel reasonable —
   and marked `supported`, `over_scoped` or `unsupported`. Sentences citing the same passages share one call,
   capped by `CLAIM_VERIFY_MAX_CALLS`. Four further checks need no model call: a number that appears in no cited
   passage (`quantity`), an absence asserted about the world rather than the corpus (`absence`), a gap entry the
   answer's own evidence rows cover, which is dropped and reported (`selection`), and a settled-effect verb resting
   on evidence below the observational tier (`strength`), and a scope value the cited passage cannot support
   (`scope_field`), which is reported and reset to `unstated` - requiring the fields would otherwise invite
   filling them in from expectation. Every evidence row also carries its scope — system,
   population, n, direction, magnitude and design tier — each `unstated` when the article does not state it, never
   inferred. Counts per mode, `claim_support_rate` and `defects_per_100_claims` are stored with the answer and
   reported per question and in aggregate by `app.eval.run_eval`, so a fix is measured across the whole question
   set rather than on the question it was tuned against.

## Deployment (Render + Atlas + AuraDB)

```mermaid
flowchart LR
  B[Browser] -- HTTPS + Basic auth --> API[researchos-v2-api<br/>Render web, Docker, starter<br/>disk /var/data]
  API -- TLS, IP allow-list --> AT[(MongoDB Atlas M0<br/>researchos-v2, AP_SOUTH_1)]
  API -- neo4j+s --> AU[(Neo4j AuraDB<br/>researchos-v2)]
  API -- HTTPS --> CL[Anthropic API: Haiku 5.5]
  API -- HTTPS --> GM[Gemini API: embeddings]
  API -- HTTPS --> LS[LangSmith]
  API -- HTTPS --> EPMC[Europe PMC / NCBI / NLM]
```

- `render.yaml` defines one web service; secrets are `sync: false` (entered in the Render dashboard) and
  `DASHBOARD_PASSWORD` is generated by Render. No models service and no model downloads: the image has no PyTorch.
- Changing `EMBED_MODEL` or `EMBED_DIM` needs a re-embed (`--stages embed --force`) and a rebuilt `chunk_vec`
  (`bootstrap --recreate-vector`).
- Atlas allows only listed IPs: add the API's outbound ranges from the Render dashboard (`ALLOW_IPS` in
  `infra/provision/atlas.sh`).
- The API disk holds raw JATS/JSON (`RAW_DIR`) and reports, so the M0 database (no automated backups) can be
  rebuilt with one command from `data/pmids.txt` and the raw files.

## M0 limits

- 512 MB storage. Embeddings are stored as BSON float32 vectors (binData), about 3 KB per 768-d vector
  instead of ~10 KB as an array of doubles. Roughly 300 articles × ~40 chunks × (~3 KB vector + ~2.5 KB text)
  ≈ 80 MB of documents, plus the vector and text indexes; the ingestion summary logs data, storage and index
  size after every run.
- About 100 operations per second: writes go through `bulk_write` batches of `INGEST_BATCH_SIZE` with retry
  and exponential backoff.
- No automated backups: keep `data/raw/` and `data/pmids.txt`; `python -m app.ingestion.pipeline --pmids data/pmids.txt` rebuilds.

## Security and governance

- Secrets only from the environment or a git-ignored `.env`; `gitleaks` in pre-commit and CI.
- Atlas: IP access list (scripts refuse `0.0.0.0/0`), `researchos_v2_app` has `readWrite` on `researchos_v2`
  only, TLS through `mongodb+srv`. Neo4j: `neo4j+s://` required for any remote host.
- API: Basic auth on everything but `/healthz` (the app refuses to start on Render without a password),
  CSRF header on state-changing calls, strict CSP, no `innerHTML`, upload size and type checks, report
  download names allow-listed, one background job at a time.
- LangSmith metadata holds ids, counts, timings, token usage and cost, not article text or secrets. Eval runs send the
  question, the answer and (to the judge model) the retrieved evidence. No PII is stored.
- The app refuses to connect to any MongoDB/Neo4j setting containing `researchoscv` (or a host in `OLD_INSTANCE_HOSTS`).
- Article licences are recorded on each article; `ALLOWED_LICENSES` can restrict ingestion to approved
  licences (the supplied catalogue marks every article "intended reuse requires review").
