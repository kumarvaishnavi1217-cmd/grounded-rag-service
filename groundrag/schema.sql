-- Grounded RAG service schema. {dim} is substituted with the embedding dimension.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id  text PRIMARY KEY,
    title   text NOT NULL DEFAULT '',
    body    text NOT NULL
);

-- Retrieval unit: overlapping word windows of a document.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   bigserial PRIMARY KEY,
    doc_id     text NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord        int  NOT NULL,
    text       text NOT NULL,
    n_terms    int  NOT NULL,
    embedding  vector({dim}),
    UNIQUE (doc_id, ord)
);

-- Inverted index for BM25, kept inside Postgres. dl is denormalised to avoid a join.
CREATE TABLE IF NOT EXISTS postings (
    term      text   NOT NULL,
    chunk_id  bigint NOT NULL,
    tf        int    NOT NULL,
    dl        int    NOT NULL
);

CREATE TABLE IF NOT EXISTS term_stats (
    term  text PRIMARY KEY,
    df    int  NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_stats (
    id        int PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    n_chunks  bigint NOT NULL,
    avg_len   double precision NOT NULL
);
