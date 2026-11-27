import math

import pytest

from groundrag.eval.metrics import bootstrap_ci, evaluate_run, latency_summary, mrr_at_k, ndcg_at_k, recall_at_k
from groundrag.retrieval import rrf_fuse

REL = {"d1": 1, "d3": 1}


def test_recall_at_k():
    assert recall_at_k(["d1", "d2", "d3"], REL, 2) == 0.5
    assert recall_at_k(["d1", "d2", "d3"], REL, 3) == 1.0
    assert recall_at_k(["x"], {}, 3) == 0.0


def test_ndcg_matches_hand_calculation():
    # relevant at ranks 1 and 3: DCG = 1 + 1/log2(4); IDCG = 1 + 1/log2(3)
    expected = (1 + 1 / 2) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["d1", "d2", "d3"], REL, 10) == pytest.approx(expected)
    assert ndcg_at_k(["d1", "d3"], REL, 10) == pytest.approx(1.0)


def test_mrr():
    assert mrr_at_k(["d2", "d3"], REL, 10) == 0.5
    assert mrr_at_k(["d2"], REL, 10) == 0.0


def test_evaluate_run_scores_missing_queries_as_zero():
    m = evaluate_run({"q1": ["d1", "d3"]}, {"q1": REL, "q2": {"d9": 1}}, ks=(10,))
    assert m["recall@10"] == 0.5 and m["ndcg@10"] == pytest.approx(0.5)


def test_rrf_rewards_agreement_between_rankers():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    order = [c for c, _ in fused]
    assert order[:2] == [1, 3]            # in both lists, near the top
    assert dict(fused)[1] == pytest.approx(1 / 61 + 1 / 62)
    assert set(order) == {1, 2, 3, 4}


def test_bootstrap_ci_brackets_the_mean():
    mean, lo, hi = bootstrap_ci([0, 1] * 50)
    assert mean == 0.5 and lo < 0.5 < hi


def test_latency_summary_percentiles():
    s = latency_summary(list(range(1, 101)))
    assert s["n"] == 100 and s["p50_ms"] == 50.5 and s["p95_ms"] == pytest.approx(95.05, abs=0.1)


def test_weighted_rrf_zero_weight_reduces_to_single_ranker():
    from groundrag.retrieval import rrf_fuse
    assert [c for c, _ in rrf_fuse([[1, 2], [3, 4]], k=60, weights=[0.0, 1.0])] == [3, 4]
    assert dict(rrf_fuse([[1], [1]], k=60, weights=[0.5, 1.0]))[1] == pytest.approx(1.5 / 61)


def test_interpolate_endpoints_and_blend():
    from groundrag.retrieval import interpolate
    first, rerank = [3.0, 2.0, 1.0], [0.0, 5.0, 10.0]
    assert interpolate(first, rerank, 1.0) == [0.0, 0.5, 1.0]   # reranker only
    assert interpolate(first, rerank, 0.0) == [1.0, 0.5, 0.0]   # first stage only
    assert interpolate(first, rerank, 0.5) == [0.5, 0.5, 0.5]
    assert interpolate([1.0, 1.0], [2.0, 2.0], 0.5) == [0.0, 0.0]   # constant scores normalise to 0
