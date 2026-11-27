"""End-to-end tests against a live Postgres + pgvector (CI runs a pgvector service container).

Uses deterministic stand-ins for the neural models so the test needs no downloads.
"""
import math
import os

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from groundrag import db
from groundrag.api import create_app
from groundrag.config import Settings
from groundrag.generate import LLMClient
from groundrag.ingest import Document, ingest
from groundrag.models import HashEmbedder, OverlapReranker
from groundrag.retrieval import HybridRetriever, bm25_search, to_doc_ranking

URL = os.environ.get("RAG_TEST_DATABASE_URL", "postgresql://rag@localhost:5433/rag_test")
pytestmark = pytest.mark.db

DOCS = [
    Document("roth", "A Roth IRA is funded with after-tax money, so qualified withdrawals in retirement are tax free."),
    Document("trad", "A traditional IRA gives a tax deduction now; withdrawals in retirement are taxed as income."),
    Document("etf", "Index ETFs track a market index and usually charge lower fees than actively managed funds."),
    Document("mort", "Paying extra principal on a mortgage reduces total interest paid over the life of the loan."),
    Document("long", " ".join(["Emergency funds should cover several months of expenses."] * 60), title="Saving"),
]


@pytest.fixture(scope="module")
def settings():
    try:
        psycopg.connect(URL, connect_timeout=3).close()
    except psycopg.OperationalError:
        pytest.skip(f"no test database at {URL}")
    return Settings(database_url=URL, embed_dim=64, rerank_depth=5, first_stage_k=20, chunk_words=50, chunk_stride=40)


@pytest.fixture(scope="module")
def loaded(settings):
    with db.connect(settings) as conn:
        db.drop_schema(conn)
        db.create_schema(conn, settings.embed_dim)
        stats = ingest(conn, DOCS, HashEmbedder(64), settings)
        db.create_indexes(conn)
    return stats


def test_ingest_counts(loaded):
    assert loaded["documents"] == 5
    assert loaded["chunks"] > 5            # the long document is split into overlapping chunks


def test_bm25_sql_matches_python_reference(settings, loaded):
    """The SQL BM25 must equal a direct implementation of the Lucene BM25 formula."""
    from groundrag.text import term_frequencies
    with db.connect(settings) as conn:
        rows = conn.execute("SELECT chunk_id, text FROM chunks").fetchall()
        sql = dict(bm25_search(conn, "roth ira tax", k=50, k1=0.9, b=0.4))
    tfs = {cid: term_frequencies(t) for cid, t in rows}
    n, avg = len(tfs), sum(dl for _, dl in tfs.values()) / len(tfs)
    expected = {}
    for term in ["roth", "ira", "tax"]:
        df = sum(term in tf for tf, _ in tfs.values())
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for cid, (tf, dl) in tfs.items():
            if term in tf:
                expected[cid] = expected.get(cid, 0) + idf * tf[term] / (tf[term] + 0.9 * (1 - 0.4 + 0.4 * dl / avg))
    assert sql.keys() == expected.keys()
    for cid in expected:
        assert sql[cid] == pytest.approx(expected[cid], rel=1e-9)


def test_hybrid_modes_rank_the_relevant_document_first(settings, loaded):
    r = HybridRetriever(settings, HashEmbedder(64), OverlapReranker())
    with db.connect(settings) as conn:
        for mode in HybridRetriever.MODES:
            res = r.search(conn, "after-tax Roth IRA withdrawals", top_k=5, mode=mode)
            assert to_doc_ranking(res.hits)[0] == "roth", mode
            assert res.timings_ms["total"] > 0


def test_reingest_replaces_document(settings, loaded):
    with db.connect(settings) as conn:
        ingest(conn, [Document("etf", "Exchange traded funds can be bought through any brokerage account.")],
               HashEmbedder(64), settings)
        n_docs, n_etf = conn.execute(
            "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks WHERE doc_id='etf')").fetchone()
        orphan = conn.execute("SELECT count(*) FROM postings p LEFT JOIN chunks c USING (chunk_id) "
                              "WHERE c.chunk_id IS NULL").fetchone()[0]
    assert (n_docs, n_etf, orphan) == (5, 1, 0)


def test_api_search_and_cited_answer(settings, loaded):
    def fake_llm(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "Roth withdrawals are tax free [1]."}}]})

    llm = LLMClient(settings, httpx.Client(transport=httpx.MockTransport(fake_llm)))
    app = create_app(settings, embedder=HashEmbedder(64), reranker=OverlapReranker(), llm=llm)
    with TestClient(app) as c:
        assert c.get("/health").json()["documents"] == 5
        hits = c.post("/search", json={"query": "mortgage interest principal", "top_k": 3}).json()["hits"]
        assert hits[0]["doc_id"] == "mort"
        body = c.post("/ask", json={"question": "Are Roth IRA withdrawals taxed?"}).json()
        assert body["statements"][0]["citations"] == [1]
        assert body["sources"][0]["doc_id"] == "roth" and not body["abstained"]
        assert c.post("/search", json={"query": ""}).status_code == 422
