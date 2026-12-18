# researchos-v2-api: FastAPI + dashboards + ingestion jobs. Small image: no PyTorch, no model downloads.
# The LLM (Claude Haiku 5.5 or Gemini), embeddings (gemini-embedding-2) and reranking (one LLM call) are APIs.
FROM python:3.12-slim

ARG EXTRAS=pdf
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
RUN pip install ".[${EXTRAS}]" && mkdir -p /app/data && chown app /app/data

USER app
ENV PORT=8000
EXPOSE 8000
# exactly one worker: background jobs run on a thread inside this process
CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
