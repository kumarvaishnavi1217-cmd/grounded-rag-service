"""Hybrid retrieval: BM25 (in SQL) + dense (pgvector HNSW), fused with RRF, then cross-encoder reranking."""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import psycopg

from .config import Settings
from .models import Embedder, Reranker
from .text import analyze

BM25_SQL = """
WITH s AS (
    SELECT n_chunks::float8 AS n, avg_len FROM corpus_stats WHERE id = 1
), q AS (  -- one row per distinct query term: weight = query tf * Lucene idf (float8 throughout)
    SELECT t.term, count(*)::float8 * ln(1 + (s.n - t.df + 0.5) / (t.df + 0.5)) AS w
    FROM unnest(%(terms)s::text[]) AS u(term)
    JOIN term_stats t ON t.term = u.term
    CROSS JOIN s
    GROUP BY t.term, t.df, s.n
)
SELECT p.chunk_id,
       sum(q.w * p.tf / (p.tf + %(k1)s::float8 * (1 - %(b)s::float8 + %(b)s::float8 * p.dl / s.avg_len))) AS score
FROM q
JOIN postings p ON p.term = q.term
CROSS JOIN s
GROUP BY p.chunk_id
ORDER BY score DESC
LIMIT %(k)s
"""

DENSE_SQL = """
SELECT chunk_id, 1 - (embedding <=> %(q)s) AS score
FROM chunks
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


@dataclass
class Hit:
    chunk_id: int
    doc_id: str = ""
    text: str = ""
    score: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)


def bm25_search(conn: psycopg.Connection, query: str, k: int, k1: float = 0.9, b: float = 0.4) -> list[tuple[int, float]]:
    terms = analyze(query)
    if not terms:
        return []
    with conn.cursor() as cur:
        cur.execute(BM25_SQL, {"terms": terms, "k": k, "k1": k1, "b": b})
        return [(int(c), float(s)) for c, s in cur.fetchall()]


def dense_search(conn: psycopg.Connection, qvec, k: int, ef_search: int = 200) -> list[tuple[int, float]]:
    with conn.cursor() as cur:
        cur.execute(f"SET hnsw.ef_search = {int(ef_search)}")
        cur.execute(DENSE_SQL, {"q": qvec, "k": k})
        return [(int(c), float(s)) for c, s in cur.fetchall()]


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60,
             weights: Sequence[float] | None = None) -> list[tuple[int, float]]:
    """(Weighted) reciprocal rank fusion (Cormack et al., 2009): score = sum_i w_i / (k + rank_i)."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        if w == 0:
            continue
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def _minmax(x: Sequence[float]) -> list[float]:
    lo, hi = min(x), max(x)
    return [0.0] * len(x) if hi == lo else [(v - lo) / (hi - lo) for v in x]


def interpolate(first_stage: Sequence[float], rerank: Sequence[float], weight: float) -> list[float]:
    """Blend min-max-normalised reranker and first-stage scores: weight * rerank + (1 - weight) * first stage."""
    if not first_stage:
        return []
    return [weight * r + (1 - weight) * f for f, r in zip(_minmax(first_stage), _minmax(rerank), strict=True)]


def fetch_chunks(conn: psycopg.Connection, ids: Sequence[int]) -> dict[int, tuple[str, str]]:
    if not ids:
        return {}
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_id, doc_id, text FROM chunks WHERE chunk_id = ANY(%s)", (list(ids),))
        return {int(c): (d, t) for c, d, t in cur.fetchall()}


class HybridRetriever:
    MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")

    def __init__(self, settings: Settings, embedder: Embedder, reranker: Reranker | None):
        self.s = settings
        self.embedder = embedder
        self.reranker = reranker

    def search(self, conn: psycopg.Connection, query: str, top_k: int = 10, mode: str = "hybrid_rerank") -> SearchResult:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        s, t = self.s, {}
        t0 = time.perf_counter()
        bm25 = dense = []
        if mode == "bm25" or (mode != "dense" and s.bm25_weight > 0):
            bm25 = bm25_search(conn, query, s.first_stage_k, s.bm25_k1, s.bm25_b)
        t1 = time.perf_counter()
        t["bm25"] = (t1 - t0) * 1e3
        if mode != "bm25":
            qvec = self.embedder.encode_query(query)
            t2 = time.perf_counter()
            t["embed_query"] = (t2 - t1) * 1e3
            dense = dense_search(conn, qvec, s.first_stage_k, s.hnsw_ef_search)
            t["dense"] = (time.perf_counter() - t2) * 1e3
        t3 = time.perf_counter()

        bm25_rank = {c: r for r, (c, _) in enumerate(bm25, 1)}
        dense_rank = {c: r for r, (c, _) in enumerate(dense, 1)}
        if mode == "bm25":
            ranked = bm25
        elif mode == "dense":
            ranked = dense
        else:
            ranked = rrf_fuse([[c for c, _ in bm25], [c for c, _ in dense]], s.rrf_k, [s.bm25_weight, s.dense_weight])
        t["fuse"] = (time.perf_counter() - t3) * 1e3

        n_fetch = max(top_k, s.rerank_depth) if mode == "hybrid_rerank" else top_k
        candidates = ranked[:n_fetch]
        t4 = time.perf_counter()
        meta = fetch_chunks(conn, [c for c, _ in candidates])
        t["fetch"] = (time.perf_counter() - t4) * 1e3
        hits = [Hit(c, *meta[c], score=sc, bm25_rank=bm25_rank.get(c), dense_rank=dense_rank.get(c))
                for c, sc in candidates if c in meta]

        if mode == "hybrid_rerank" and self.reranker is not None and hits:
            # Rerank the head of the fused list; the tail keeps its fused order below it.
            t5 = time.perf_counter()
            head, tail = hits[: s.rerank_depth], hits[s.rerank_depth:]
            scores = interpolate([h.score for h in head], self.reranker.score(query, [h.text for h in head]),
                                 s.rerank_weight)
            for h, sc in zip(head, scores, strict=True):
                h.score = float(sc)
            head.sort(key=lambda h: -h.score)
            hits = head + tail
            t["rerank"] = (time.perf_counter() - t5) * 1e3
        t["total"] = (time.perf_counter() - t0) * 1e3
        return SearchResult(hits[:top_k], {k: round(v, 2) for k, v in t.items()})


def to_doc_ranking(hits: Sequence[Hit]) -> list[str]:
    """Collapse a chunk ranking to a document ranking (first occurrence = best chunk)."""
    seen, out = set(), []
    for h in hits:
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append(h.doc_id)
    return out
