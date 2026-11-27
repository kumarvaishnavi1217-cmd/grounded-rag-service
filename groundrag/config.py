"""Runtime settings, read from RAG_* environment variables (or a .env file)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag@localhost:5433/rag"

    # retrieval models
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str | None = None  # auto: mps / cuda / cpu

    # chunking
    chunk_words: int = 200
    chunk_stride: int = 160

    # retrieval pipeline
    bm25_k1: float = 0.9   # Anserini defaults
    bm25_b: float = 0.4
    first_stage_k: int = 100
    rrf_k: int = 60
    rerank_depth: int = 30
    # Fusion / reranking weights. Defaults are the untuned baseline; tuned values come from the FiQA dev
    # split (groundrag tune-dev) and are applied via env vars / .env, never chosen on the test split.
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    rerank_weight: float = 1.0  # 1 = reranker score only, 0 = first-stage order only
    hnsw_ef_search: int = 200
    context_k: int = 5

    # generation: any OpenAI-compatible chat endpoint (llama.cpp server, vLLM, Ollama, OpenAI)
    llm_base_url: str = "http://localhost:8080/v1"
    llm_model: str = "qwen2.5-3b-instruct"
    llm_api_key: str = "not-needed"
    llm_max_tokens: int = 300
    llm_timeout_s: float = 120.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
