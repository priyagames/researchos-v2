# Cost estimate (researchos-v2)

Estimates from the list prices in `backend/app/core/pricing.py` (USD per 1M tokens, Dec 2026). Check them
against the providers' pricing pages before relying on them; override any price with `MODEL_PRICES`.

| Model | Input | Output | Used for |
|---|---|---|---|
| `claude-haiku-5-5` (prompts ≤ 100K tokens) | $0.10 | $0.50 | answers, graph extraction, rerank, scope check, eval judge |
| `claude-haiku-5-5` (prompts > 100K tokens) | $0.50 | $2.50 | never reached: `CONTEXT_TOKEN_BUDGET` < 90K |
| `gemini-embedding-2` | $0.20 | — | chunk and query embeddings |
| `claude-sonnet-5-5` (old answer model, `--compare` only) | $3.00 | $15.00 | comparison experiments |

Actual spend is recorded per call in LangSmith (`usage_metadata` with cost), per ingestion job
(`estimated_cost_usd` in the job summary) and per eval question (`cost_usd` column).

## Ingest 10 PDFs

Assumption: a typical research paper is ~10,000 tokens of text (~40,000 characters).

| Step | Tokens per paper | Cost per paper |
|---|---|---|
| Embeddings: chunks + 12% overlap + section headers | ~12,000 in | $0.0024 |
| Graph extraction: 3 windows × (3,500 text + 1,500 prompt) in, ~1,200 out each | ~15,000 in, ~3,600 out | $0.0033 |
| **Total** | | **≈ $0.006** |

**10 PDFs ≈ $0.06.** A 40-page review (~40K tokens) is ≈ $0.02. Re-uploading the same file re-runs extraction
but not embeddings (cached), unless the chunk text changed. `MAX_JOB_COST_USD` (default $5) stops a job early.

## Answer 25 questions

| Call per question | Tokens | Cost |
|---|---|---|
| Scope check | ~400 in, ~40 out | $0.00006 |
| Question entities (graph lookup) | ~600 in, ~150 out | $0.00014 |
| Query embedding | ~40 | ~$0.00001 |
| Rerank: 60 passages × ~300 tokens | ~18,600 in, ~1,000 out | $0.0024 |
| Answer: up to 45K tokens of evidence + prompt | ~48,000 in, ~3,000 out | $0.0063 |
| **Total** | | **≈ $0.009** |

**25 questions ≈ $0.22.** A full LangSmith eval run adds the no-graph recall variant (one more rerank) and the
judge calls (groundedness + relevance): ≈ $0.005 more per question, **≈ $0.34 for 25 questions**. Repeated
questions are served from the answer cache at no cost.

## Compared with researchoscv

- Answers with Claude Sonnet 5.5 cost ≈ $0.19 per question (≈ $4.70 for 25) vs ≈ $0.006 with Haiku 5.5. Run
  `python -m app.eval.run_eval --compare CLAUDE_MODEL=claude-sonnet-5-5` to check the quality difference on your
  own questions before relying on Haiku.
- The self-hosted bge embedder and reranker had no per-call cost, but needed a separate always-on models service
  (Render 4 GB `pro` plan in the old blueprint). researchos-v2 drops that service; its embedding and rerank calls
  cost about $0.003 per question and $0.002 per paper.
- Lowering `FULL_ARTICLE_TOP_N` (default 4) or `CONTEXT_TOKEN_BUDGET` (default 45,000) is the main lever on
  answer cost; `RERANK_BACKEND=none` saves the rerank call at some loss of ranking quality.
