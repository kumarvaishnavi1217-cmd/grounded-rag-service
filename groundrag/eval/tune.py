"""Grid-search fusion and reranking weights on the FiQA *dev* split (never the test split).

The first-stage lists and cross-encoder scores are computed once per question and cached, then every
weight combination is replayed with the same functions the service uses (rrf_fuse, interpolate).
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from .. import db
from ..config import Settings
from ..models import CrossEncoderReranker, SentenceEmbedder
from ..retrieval import bm25_search, dense_search, fetch_chunks, interpolate, rrf_fuse
from .beir import load_qrels, load_queries
from .metrics import ndcg_at_k, recall_at_k

BM25_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
RERANK_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _doc_ranking(chunk_ids, doc_of):
    seen, out = set(), []
    for c in chunk_ids:
        d = doc_of[c]
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def tune_dev(data_dir: Path, settings: Settings, out: Path | None = None) -> dict:
    queries = load_queries(data_dir / "queries.jsonl")
    qrels = load_qrels(data_dir / "qrels" / "dev.tsv")
    embedder = SentenceEmbedder(settings.embed_model, settings.query_instruction, settings.device)
    reranker = CrossEncoderReranker(settings.rerank_model, settings.device)
    depth, k = settings.rerank_depth, settings.first_stage_k
    t0 = time.perf_counter()

    cache = {}
    with db.connect(settings, autocommit=True) as conn:
        for i, qid in enumerate(qrels, 1):
            q = queries[qid]
            bm25 = [c for c, _ in bm25_search(conn, q, k, settings.bm25_k1, settings.bm25_b)]
            dense = [c for c, _ in dense_search(conn, embedder.encode_query(q), k, settings.hnsw_ef_search)]
            # every chunk that can reach the rerank head under any bm25 weight in the grid
            heads = set()
            for w in BM25_WEIGHTS:
                heads.update(c for c, _ in rrf_fuse([bm25, dense], settings.rrf_k, [w, settings.dense_weight])[:depth])
            meta = fetch_chunks(conn, list(set(bm25) | set(dense)))
            head_ids = sorted(heads)
            ce = dict(zip(head_ids, reranker.score(q, [meta[c][1] for c in head_ids]), strict=True))
            cache[qid] = (bm25, dense, ce, {c: m[0] for c, m in meta.items()})
            if i % 50 == 0:
                print(f"dev features {i}/{len(qrels)}", flush=True)

    grid = []
    for w, lam in itertools.product(BM25_WEIGHTS, RERANK_WEIGHTS):
        nd, r10 = [], []
        for qid, (bm25, dense, ce, doc_of) in cache.items():
            fused = rrf_fuse([bm25, dense], settings.rrf_k, [w, settings.dense_weight])
            head, tail = fused[:depth], fused[depth:]
            blended = interpolate([s for _, s in head], [ce[c] for c, _ in head], lam)
            order = [c for (c, _), _ in sorted(zip(head, blended, strict=True), key=lambda x: -x[1])] + [c for c, _ in tail]
            ranking = _doc_ranking(order, doc_of)
            nd.append(ndcg_at_k(ranking, qrels[qid], 10))
            r10.append(recall_at_k(ranking, qrels[qid], 10))
        grid.append({"bm25_weight": w, "rerank_weight": lam, "ndcg@10": float(np.mean(nd)), "recall@10": float(np.mean(r10))})
        print(f"w_bm25={w:<4} w_rerank={lam:<4} dev nDCG@10={np.mean(nd):.4f} R@10={np.mean(r10):.4f}", flush=True)

    best = max(grid, key=lambda g: (round(g["ndcg@10"], 4), -g["rerank_weight"], -g["bm25_weight"]))
    res = {"split": "dev", "n_queries": len(qrels), "rerank_depth": depth, "rrf_k": settings.rrf_k,
           "selection": "highest dev nDCG@10 (ties -> lower weights, i.e. cheaper)", "best": best, "grid": grid,
           "seconds": round(time.perf_counter() - t0, 1)}
    if out:
        out.write_text(json.dumps(res, indent=2))
    print("best:", json.dumps(best))
    return res
