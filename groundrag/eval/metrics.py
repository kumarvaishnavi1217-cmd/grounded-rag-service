"""Retrieval metrics (BEIR / pytrec_eval definitions) and latency summaries."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def recall_at_k(ranking: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    rel = {d for d, g in relevant.items() if g > 0}
    if not rel:
        return 0.0
    return len(rel & set(ranking[:k])) / len(rel)


def ndcg_at_k(ranking: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """nDCG with linear gain (as trec_eval / BEIR): DCG = sum rel_i / log2(i + 1)."""
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:k]))
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr_at_k(ranking: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    for i, d in enumerate(ranking[:k]):
        if relevant.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_run(run: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, int]],
                 ks: Sequence[int] = (1, 5, 10, 100)) -> dict[str, float]:
    """Mean metrics over the queries in qrels (a query missing from run scores 0)."""
    out: dict[str, list[float]] = {}
    for qid, rel in qrels.items():
        ranking = run.get(qid, [])
        out.setdefault("ndcg@10", []).append(ndcg_at_k(ranking, rel, 10))
        out.setdefault("mrr@10", []).append(mrr_at_k(ranking, rel, 10))
        for k in ks:
            out.setdefault(f"recall@{k}", []).append(recall_at_k(ranking, rel, k))
    return {m: float(np.mean(v)) for m, v in out.items()}


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def latency_summary(ms: Sequence[float]) -> dict[str, float]:
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "p50_ms": round(float(np.percentile(a, 50)), 1),
            "p95_ms": round(float(np.percentile(a, 95)), 1), "p99_ms": round(float(np.percentile(a, 99)), 1),
            "mean_ms": round(float(a.mean()), 1)}
