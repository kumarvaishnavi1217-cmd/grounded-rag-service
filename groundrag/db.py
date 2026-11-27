"""Postgres connection helpers and schema management."""
from __future__ import annotations

from importlib import resources

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from .config import Settings


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


def connect(settings: Settings, autocommit: bool = False) -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=autocommit)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    if not autocommit:
        conn.commit()
    _configure(conn)
    return conn


def make_pool(settings: Settings, min_size: int = 1, max_size: int = 4) -> ConnectionPool:
    return ConnectionPool(settings.database_url, min_size=min_size, max_size=max_size,
                          configure=_configure, open=True)


def create_schema(conn: psycopg.Connection, dim: int) -> None:
    sql = resources.files("groundrag").joinpath("schema.sql").read_text().replace("{dim}", str(int(dim)))
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def drop_schema(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS postings, term_stats, corpus_stats, chunks, documents CASCADE")
    conn.commit()


def create_indexes(conn: psycopg.Connection, hnsw: bool = True) -> None:
    """Build lookup indexes after bulk load (much faster than maintaining them during COPY)."""
    with conn.cursor() as cur:
        cur.execute("CREATE INDEX IF NOT EXISTS postings_term_idx ON postings (term) INCLUDE (chunk_id, tf, dl)")
        cur.execute("CREATE INDEX IF NOT EXISTS postings_chunk_idx ON postings (chunk_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id)")
        if hnsw:
            cur.execute("SET maintenance_work_mem = '1GB'")
            cur.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks "
                        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
        cur.execute("ANALYZE")
    conn.commit()


def refresh_stats(conn: psycopg.Connection) -> None:
    """Recompute document frequencies and corpus statistics used by BM25."""
    with conn.cursor() as cur:
        cur.execute("TRUNCATE term_stats")
        cur.execute("INSERT INTO term_stats (term, df) SELECT term, count(*) FROM postings GROUP BY term")
        cur.execute("""
            INSERT INTO corpus_stats (id, n_chunks, avg_len)
            SELECT 1, count(*), coalesce(avg(n_terms), 0) FROM chunks
            ON CONFLICT (id) DO UPDATE SET n_chunks = EXCLUDED.n_chunks, avg_len = EXCLUDED.avg_len
        """)
    conn.commit()
