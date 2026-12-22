"""Runtime settings (pydantic-settings). Every value comes from the environment or a local,
git-ignored `.env`; nothing secret is hard-coded or logged. See infra/.env.example."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO = Path(__file__).resolve().parents[3]
# relative data paths resolve against the repository root in a checkout, else the working directory (Docker /app)
BASE_DIR = _REPO if (_REPO / "backend").is_dir() else Path.cwd()
OLD_INSTANCE = "researchoscv"
_PATH_FIELDS = ("articles_excel", "questions_file", "golden_file", "pdf_dir", "raw_dir", "reports_dir")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore")

    app_name: str = "researchos-v2"

    # MongoDB Atlas (primary store: app data, articles, chunks, vectors, keyword search)
    mongodb_uri: SecretStr = SecretStr("mongodb://localhost:27017/?directConnection=true")
    mongodb_db: str = "researchos_v2"

    # Neo4j AuraDB (graph). AuraDB Free only allows the default database name "neo4j".
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    neo4j_database: str = "neo4j"
    neo4j_instance_name: str = "researchos-v2"
    old_instance_hosts: str = ""  # comma-separated hosts / instance ids of the OLD researchoscv instances (refused)

    # LLM: Claude Haiku 5.5 by default (answers, extraction, rerank, scope check); Gemini as an alternative
    llm_provider: str = "anthropic"  # anthropic | gemini
    anthropic_api_key: SecretStr = SecretStr("")
    claude_model: str = "claude-haiku-5-5"
    claude_extraction_model: str = ""  # falls back to claude_model
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = ""  # required when LLM_PROVIDER=gemini: the current GA Flash-Lite id from Google's docs
    gemini_extraction_model: str = ""  # falls back to gemini_model

    # Embeddings: Gemini API (no self-hosted models)
    embed_model: str = "gemini-embedding-2"
    embed_dim: int = 768
    embed_backend: str = "gemini"  # gemini | hash (tests only)
    embed_batch_size: int = 50
    embed_storage: str = "binary"  # binary (BSON float32 vector, ~3x smaller, for M0's 512 MB) | array
    embed_max_wait_s: float = 300  # total time to wait out Gemini 429 rate limits per batch before failing
    embed_cache: bool = True  # reuse embeddings of identical text (keyed by model + dim + sha256)
    # Reranking: one LLM call per question scores the candidate pool
    rerank_model: str = ""  # defaults to the extraction model of the active provider
    rerank_backend: str = "llm"  # llm | none
    rerank_chunk_tokens: int = 300  # each candidate is cut to about this many tokens for the rerank call
    rerank_top_k: int = 15
    min_passages: int = 23
    retrieve_candidates: int = 60
    max_chunks_per_article: int = 4  # diversity: at most this many context passages from one article (0 = no cap)
    candidate_chunks_per_article: int = 8  # diversity BEFORE reranking: one long article cannot fill the pool
    full_article_top_n: int = 4  # send the COMPLETE text of this many top-ranked articles to Claude (0 = passages only)
    context_token_budget: int = 45000  # hard ceiling on the evidence sent to Claude, so a long article cannot run away
    # hard ceiling on the answer call's REAL input tokens: Haiku 5.5 bills a prompt over 100K tokens at 5x the input
    # price. Only when a prompt would exceed this are the lowest-ranked extra passages dropped (full articles never)
    answer_prompt_token_limit: int = 95000
    # graph facts from articles with no passage in the evidence bring the passage they came from (0 = off)
    graph_fact_passages: int = 8
    answer_max_tokens: int = 16000
    # accuracy checks (generation/verify.py). The quantity, absence, selection and strength checks are free and
    # always run; claim_verify adds the scope check, which re-reads each claim against its own passage alone
    # (one extraction-model call per group of claims citing the same passages).
    claim_verify: bool = True
    claim_verify_max_calls: int = 12  # cap per answer; the largest claim groups are checked first
    # Gemini only (Claude's API no longer takes temperature): deciding calls run at 0, the answer at this value
    answer_temperature: float = 0.2
    # reuse the question-entity and rerank decisions for a question, so it selects the same papers every run
    decision_cache: bool = True  # whole articles over a large corpus produce long answers; see OutputTruncated
    force_tool_choice: bool = True  # 0 skips the forced-tool attempt models like Sonnet 5.5 reject (saves one 400)
    scope_check_first: bool = False  # True: off-topic check alone first (cheapest for off-topic questions, slower)
    scope_check: bool = True  # one cheap call per question: answer off-topic questions without spending a full answer
    # answer quality (generation/quality.py): each step fails open and can be switched off to compare
    answer_plan: bool = True  # one cheap call (in parallel with retrieval): the parts a complete answer must cover
    aspect_search: bool = True  # targeted search only for parts with no evidence at all (no extra LLM call)
    aspect_search_max_chunks: int = 12
    citation_check: bool = True  # check every cited claim against its passages; remove unsupported ones
    citation_check_batch: int = 12  # claims per check call (calls run in parallel)
    extract_parallel: int = 4  # graph-extraction calls per article at once (results merged in order: same graph)
    extract_max_windows: int = 16  # graph extraction: windows of an article sent to the LLM (covers a whole article)
    max_job_cost_usd: float = 5.0  # an ingestion job stops once its estimated spend passes this (0 = no cap)

    # Corpus
    # empty by default: nothing is ingested until a workbook or PDF is uploaded on /ingest
    articles_excel: str = ""
    articles_sheet: str = ""  # auto-detected when empty
    questions_file: str = ""
    questions_sheet: str = ""
    golden_file: str = ""  # question library with "Expected answer" frameworks
    pdf_dir: str = "data/input/pdfs"
    raw_dir: str = "data/raw"
    reports_dir: str = "data/reports"
    max_articles: int = 200
    ingest_batch_size: int = 200
    allowed_licenses: str = ""  # comma-separated licence prefixes, e.g. "CC BY,CC0"; empty = no licence gate
    ncbi_api_key: SecretStr = SecretStr("")
    contact_email: str = ""

    # Chunking (tokens are approximated, see ingestion/chunker.py)
    chunk_min_tokens: int = 300
    chunk_max_tokens: int = 500
    chunk_overlap: float = 0.12

    # LangSmith (tracing, cost and evals). Off when LANGSMITH_API_KEY is empty.
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "researchos-v2"
    langsmith_endpoint: str = ""  # e.g. https://eu.api.smith.langchain.com for the EU region
    langsmith_tracing: bool = True

    # Web
    dashboard_password: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("DASHBOARD_PASSWORD", "ROS_DASHBOARD_PASSWORD"))
    cors_origins: str = ""  # comma-separated; for a separately hosted frontend

    @model_validator(mode="after")
    def _resolve_paths(self):
        for f in _PATH_FIELDS:
            v = getattr(self, f)
            if v and not Path(v).is_absolute():
                object.__setattr__(self, f, str(BASE_DIR / v))
        return self

    @model_validator(mode="after")
    def _checks(self):
        if self.context_token_budget >= 90000:
            # Haiku 5.5 bills prompts over 100K input tokens at a higher rate; keep the answer call below that
            raise ValueError("CONTEXT_TOKEN_BUDGET must stay below 90000 (prompt + evidence under 100K tokens)")
        if self.llm_provider not in ("anthropic", "gemini"):
            raise ValueError(f"LLM_PROVIDER must be anthropic or gemini, not {self.llm_provider!r}")
        return self

    def assert_new_instances(self) -> None:
        """researchos-v2 must never read or write the original researchoscv databases."""
        targets = {"MONGODB_URI": self.mongodb_uri.get_secret_value(), "MONGODB_DB": self.mongodb_db,
                   "NEO4J_URI": self.neo4j_uri, "NEO4J_DATABASE": self.neo4j_database,
                   "NEO4J_INSTANCE_NAME": self.neo4j_instance_name}
        blocked = [OLD_INSTANCE] + [h.strip().lower() for h in self.old_instance_hosts.split(",") if h.strip()]
        bad = [k for k, v in targets.items()
               if any(b in (v or "").lower() or b in (v or "").lower().replace("_", "").replace("-", "") for b in blocked)]
        if bad:
            raise RuntimeError(f"{', '.join(bad)} point at the old {OLD_INSTANCE} instances; "
                               "researchos-v2 needs its own MongoDB Atlas cluster and Neo4j instance")

    @property
    def answer_model(self) -> str:
        return self.gemini_model if self.llm_provider == "gemini" else self.claude_model

    @property
    def extraction_model(self) -> str:
        if self.llm_provider == "gemini":
            return self.gemini_extraction_model or self.gemini_model
        return self.claude_extraction_model or self.claude_model

    @property
    def effective_rerank_model(self) -> str:
        return self.rerank_model or self.extraction_model

    @property
    def license_allowlist(self) -> list[str]:
        return [x.strip() for x in self.allowed_licenses.split(",") if x.strip()]



@lru_cache
def get_settings() -> Settings:
    return Settings()
