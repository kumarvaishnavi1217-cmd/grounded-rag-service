"""FastAPI service: hybrid search, cited answers, and document ingestion."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import db
from .config import Settings, get_settings
from .generate import LLMClient
from .ingest import Document, ingest
from .models import CrossEncoderReranker, Embedder, Reranker, SentenceEmbedder
from .retrieval import HybridRetriever

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(10, ge=1, le=100)
    mode: Mode = "hybrid_rerank"


class HitOut(BaseModel):
    chunk_id: int
    doc_id: str
    score: float
    text: str
    bm25_rank: int | None
    dense_rank: int | None


class SearchResponse(BaseModel):
    hits: list[HitOut]
    timings_ms: dict[str, float]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=10)


class Source(BaseModel):
    n: int
    doc_id: str
    chunk_id: int
    text: str


class StatementOut(BaseModel):
    text: str
    citations: list[int]


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    statements: list[StatementOut]
    sources: list[Source]
    timings_ms: dict[str, float]


class DocumentIn(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200)
    title: str = ""
    body: str = Field(min_length=1)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=1000)


def create_app(settings: Settings | None = None, embedder: Embedder | None = None,
               reranker: Reranker | None = None, llm: LLMClient | None = None) -> FastAPI:
    settings = settings or get_settings()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["pool"] = db.make_pool(settings)
        with state["pool"].connection() as conn:
            db.create_schema(conn, settings.embed_dim)
        emb = embedder or SentenceEmbedder(settings.embed_model, settings.query_instruction, settings.device)
        rr = reranker if reranker is not None else CrossEncoderReranker(settings.rerank_model, settings.device)
        state["embedder"] = emb
        state["retriever"] = HybridRetriever(settings, emb, rr)
        state["llm"] = llm or LLMClient(settings)
        yield
        state["pool"].close()

    app = FastAPI(title="Grounded RAG Service", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        with state["pool"].connection() as conn:
            row = conn.execute("SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)").fetchone()
        return {"status": "ok", "documents": row[0], "chunks": row[1]}

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest):
        with state["pool"].connection() as conn:
            res = state["retriever"].search(conn, req.query, req.top_k, req.mode)
        return SearchResponse(hits=[HitOut(**h.__dict__) for h in res.hits], timings_ms=res.timings_ms)

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        t0 = time.perf_counter()
        with state["pool"].connection() as conn:
            res = state["retriever"].search(conn, req.question, req.top_k, "hybrid_rerank")
        passages = [h.text for h in res.hits]
        try:
            gen = state["llm"].answer(req.question, passages)
        except Exception as e:  # upstream LLM unavailable
            raise HTTPException(status_code=502, detail=f"LLM backend error: {type(e).__name__}") from e
        timings = {"retrieval": res.timings_ms["total"], "generation": gen.latency_ms,
                   "total": round((time.perf_counter() - t0) * 1e3, 2)}
        return AskResponse(
            answer=gen.answer, abstained=gen.abstained,
            statements=[StatementOut(text=s.text, citations=s.citations) for s in gen.statements],
            sources=[Source(n=i, doc_id=h.doc_id, chunk_id=h.chunk_id, text=h.text) for i, h in enumerate(res.hits, 1)],
            timings_ms=timings)

    @app.post("/documents")
    def add_documents(req: IngestRequest):
        docs = [Document(d.doc_id, d.body, d.title) for d in req.documents]
        with state["pool"].connection() as conn:
            stats = ingest(conn, docs, state["embedder"], settings)
        return stats

    return app


def app_factory() -> FastAPI:  # for `uvicorn groundrag.api:app_factory --factory`
    return create_app()
