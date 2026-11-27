"""Evaluation runners: retrieval ablation, cited-answer quality, and HTTP latency."""
from __future__ import annotations

import json
import platform
import random
import time
from pathlib import Path

import httpx
import numpy as np

from .. import db
from ..config import Settings
from ..generate import LLMClient
from ..models import CrossEncoderReranker, SentenceEmbedder
from ..retrieval import HybridRetriever, to_doc_ranking
from .beir import load_qrels, load_queries
from .citations import NLIEntailment, score_answer
from .metrics import bootstrap_ci, evaluate_run, latency_summary, ndcg_at_k, recall_at_k


def _env(settings: Settings) -> dict:
    return {"machine": platform.machine(), "platform": platform.platform(), "embed_model": settings.embed_model,
            "rerank_model": settings.rerank_model, "rerank_depth": settings.rerank_depth,
            "first_stage_k": settings.first_stage_k, "rrf_k": settings.rrf_k,
            "chunk_words": settings.chunk_words, "chunk_stride": settings.chunk_stride,
            "bm25_k1": settings.bm25_k1, "bm25_b": settings.bm25_b}


def retrieval_configs(tuning: Path | None) -> list[tuple[str, str, dict]]:
    """(name, mode, settings overrides). Tuned weights are read from the dev-split tuning file."""
    untuned = {"bm25_weight": 1.0, "dense_weight": 1.0, "rerank_weight": 1.0}
    cfgs = [("BM25", "bm25", {}), ("Dense (bge-small)", "dense", {}),
            ("Hybrid RRF, equal weights", "hybrid", untuned),
            ("Hybrid RRF + cross-encoder", "hybrid_rerank", untuned)]
    if tuning and tuning.exists():
        b = json.loads(tuning.read_text())["best"]
        cfgs += [("Hybrid RRF, dev-tuned weight", "hybrid", {"bm25_weight": b["bm25_weight"]}),
                 ("Hybrid + rerank, dev-tuned (service default)", "hybrid_rerank",
                  {"bm25_weight": b["bm25_weight"], "rerank_weight": b["rerank_weight"]})]
    return cfgs


def eval_retrieval(data_dir: Path, settings: Settings, split: str = "test", out: Path | None = None,
                   tuning: Path | None = Path("results/tuning.json")) -> dict:
    queries = load_queries(data_dir / "queries.jsonl")
    qrels = load_qrels(data_dir / "qrels" / f"{split}.tsv")
    embedder = SentenceEmbedder(settings.embed_model, settings.query_instruction, settings.device)
    reranker = CrossEncoderReranker(settings.rerank_model, settings.device)
    results: dict = {"dataset": data_dir.name, "split": split, "n_queries": len(qrels), "config": _env(settings),
                     "configs": {}}
    with db.connect(settings, autocommit=True) as conn:
        for name, mode, overrides in retrieval_configs(tuning):
            retriever = HybridRetriever(settings.model_copy(update=overrides), embedder, reranker)
            run, lat, per_q = {}, [], {}
            for qid in qrels:
                res = retriever.search(conn, queries[qid], top_k=settings.first_stage_k, mode=mode)
                run[qid] = to_doc_ranking(res.hits)
                lat.append(res.timings_ms["total"])
                per_q[qid] = {"ndcg@10": ndcg_at_k(run[qid], qrels[qid], 10),
                              "recall@10": recall_at_k(run[qid], qrels[qid], 10)}
            m = evaluate_run(run, qrels)
            m["mode"], m["overrides"] = mode, overrides
            m["ndcg@10_ci95"] = bootstrap_ci([v["ndcg@10"] for v in per_q.values()])[1:]
            m["recall@10_ci95"] = bootstrap_ci([v["recall@10"] for v in per_q.values()])[1:]
            m["in_process_latency"] = latency_summary(lat)
            m["per_query"] = per_q
            results["configs"][name] = m
            print(f"{name:46s} nDCG@10={m['ndcg@10']:.4f} R@10={m['recall@10']:.4f} R@100={m['recall@100']:.4f} "
                  f"MRR@10={m['mrr@10']:.4f} p95={m['in_process_latency']['p95_ms']}ms", flush=True)
    if out:
        out.write_text(json.dumps(results, indent=2))
    return results


def eval_answers(data_dir: Path, settings: Settings, n: int = 100, split: str = "test", seed: int = 0,
                 out: Path | None = None) -> dict:
    """Generate cited answers for a fixed random sample of labelled questions and score them."""
    queries = load_queries(data_dir / "queries.jsonl")
    qrels = load_qrels(data_dir / "qrels" / f"{split}.tsv")
    qids = sorted(qrels)
    random.Random(seed).shuffle(qids)
    qids = qids[:n]
    embedder = SentenceEmbedder(settings.embed_model, settings.query_instruction, settings.device)
    retriever = HybridRetriever(settings, embedder, CrossEncoderReranker(settings.rerank_model, settings.device))
    llm = LLMClient(settings)
    records = []
    with db.connect(settings, autocommit=True) as conn:
        for i, qid in enumerate(qids, 1):
            res = retriever.search(conn, queries[qid], top_k=settings.context_k, mode="hybrid_rerank")
            passages = [h.text for h in res.hits]
            gen = llm.answer(queries[qid], passages)
            records.append({"qid": qid, "question": queries[qid], "answer": gen.answer, "abstained": gen.abstained,
                            "statements": [s.__dict__ for s in gen.statements],
                            "sources": [{"doc_id": h.doc_id, "chunk_id": h.chunk_id, "relevant": h.doc_id in qrels[qid]}
                                        for h in res.hits],
                            "passages": passages, "retrieval_ms": res.timings_ms["total"],
                            "generation_ms": gen.latency_ms, "usage": gen.usage})
            if i % 10 == 0:
                print(f"generated {i}/{len(qids)}", flush=True)
    del retriever, embedder

    nli = NLIEntailment(device=settings.device)
    from ..generate import Statement
    scores = []
    for r in records:
        if r["abstained"]:
            continue
        sts = [Statement(**s) for s in r["statements"]]
        sc = score_answer(sts, r["passages"], nli)
        r["citation_recall"], r["citation_precision"] = sc.recall, sc.precision
        # labelled precision: share of citations that point at a qrels-relevant document (a lower bound,
        # since FiQA labels only a few relevant documents per question)
        cited = [c for s in sts for c in s.citations]
        r["labelled_citation_precision"] = (sum(r["sources"][c - 1]["relevant"] for c in cited) / len(cited)) if cited else 0.0
        scores.append(r)
    answered = len(scores)
    summary = {
        "dataset": data_dir.name, "split": split, "n_questions": len(records), "sample_seed": seed,
        "llm_model": settings.llm_model, "nli_model": "cross-encoder/nli-deberta-v3-base",
        "context_k": settings.context_k, "answered": answered, "abstained": len(records) - answered,
        "citation_recall": bootstrap_ci([r["citation_recall"] for r in scores]),
        "citation_precision": bootstrap_ci([r["citation_precision"] for r in scores]),
        "labelled_citation_precision": bootstrap_ci([r["labelled_citation_precision"] for r in scores]),
        "statements_per_answer": float(np.mean([len(r["statements"]) for r in scores])) if scores else 0.0,
        "answers_with_any_citation": float(np.mean([any(s["citations"] for s in r["statements"]) for r in scores])) if scores else 0.0,
        "context_hit_rate@k": float(np.mean([any(s["relevant"] for s in r["sources"]) for r in records])),
        "generation_latency": latency_summary([r["generation_ms"] for r in records]),
        "end_to_end_latency": latency_summary([r["generation_ms"] + r["retrieval_ms"] for r in records]),
        "config": _env(settings),
    }
    for r in records:
        r.pop("passages")
    if out:
        out.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def bench_http(base_url: str, data_dir: Path, split: str = "test", n: int | None = None, top_k: int = 10,
               mode: str = "hybrid_rerank", warmup: int = 10, out: Path | None = None) -> dict:
    """Client-side latency of POST /search over the labelled questions (sequential, one client)."""
    queries = load_queries(data_dir / "queries.jsonl")
    qids = sorted(load_qrels(data_dir / "qrels" / f"{split}.tsv"))[: n or None]
    lat = []
    with httpx.Client(base_url=base_url, timeout=60) as c:
        for qid in qids[:warmup]:
            c.post("/search", json={"query": queries[qid], "top_k": top_k, "mode": mode}).raise_for_status()
        for qid in qids:
            t0 = time.perf_counter()
            c.post("/search", json={"query": queries[qid], "top_k": top_k, "mode": mode}).raise_for_status()
            lat.append((time.perf_counter() - t0) * 1e3)
    res = {"endpoint": "POST /search", "mode": mode, "top_k": top_k, "warmup": warmup,
           "latency": latency_summary(lat), "machine": platform.machine()}
    if out:
        out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res
