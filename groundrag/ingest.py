"""Document ingestion: chunk, embed, and load documents, chunks and BM25 postings via COPY."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from . import db
from .config import Settings
from .models import Embedder
from .text import chunk_words, term_frequencies


@dataclass(frozen=True)
class Document:
    doc_id: str
    body: str
    title: str = ""


def read_beir_corpus(path: Path) -> list[Document]:
    docs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            docs.append(Document(str(r["_id"]), r.get("text", ""), r.get("title", "") or ""))
    return docs


def _embed_cached(texts: Sequence[str], embedder: Embedder, cache_dir: Path | None, key: str) -> np.ndarray:
    """Embed in slices; with a cache dir every slice is saved, so an interrupted run resumes."""
    slice_size = 2048
    parts = []
    for start in range(0, len(texts), slice_size):
        part = texts[start:start + slice_size]
        path = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(("\x00".join(part) + key).encode()).hexdigest()[:16]
            path = cache_dir / f"emb_{digest}.npy"
            if path.exists():
                parts.append(np.load(path))
                continue
        emb = embedder.encode_passages(part, batch_size=16)
        if path is not None:
            np.save(path, emb)
        parts.append(emb)
        if len(texts) > slice_size:
            print(f"embedded {min(start + slice_size, len(texts))}/{len(texts)} chunks", flush=True)
        _free_accelerator_memory()
    return np.concatenate(parts) if parts else np.zeros((0, embedder.dim), np.float32)


def _free_accelerator_memory() -> None:
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def ingest(conn: psycopg.Connection, docs: Iterable[Document], embedder: Embedder, settings: Settings,
           cache_dir: Path | None = None, cache_key: str = "") -> dict:
    """Load documents. Existing doc_ids are replaced. Returns timing and size statistics."""
    t0 = time.perf_counter()
    docs = list(docs)
    rows: list[tuple[str, int, str]] = []  # (doc_id, ord, text)
    for d in docs:
        full = f"{d.title}\n{d.body}".strip() if d.title else d.body
        for c in chunk_words(full, settings.chunk_words, settings.chunk_stride):
            rows.append((d.doc_id, c.ord, c.text))
    t_chunk = time.perf_counter()

    emb = _embed_cached([r[2] for r in rows], embedder, cache_dir, cache_key)
    t_embed = time.perf_counter()

    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(42)")
        ids = [d.doc_id for d in docs]
        cur.execute("DELETE FROM postings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ANY(%s))", (ids,))
        cur.execute("DELETE FROM documents WHERE doc_id = ANY(%s)", (ids,))
        cur.execute("SELECT coalesce(max(chunk_id), 0) FROM chunks")
        next_id = cur.fetchone()[0] + 1

        with cur.copy("COPY documents (doc_id, title, body) FROM STDIN") as cp:
            for d in docs:
                cp.write_row((d.doc_id, d.title, d.body))

        n_postings = 0
        with cur.copy("COPY chunks (chunk_id, doc_id, ord, text, n_terms, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int8", "text", "int4", "text", "int4", "vector"])
            postings = []
            for i, (doc_id, ord_, text) in enumerate(rows):
                tf, dl = term_frequencies(text)
                cid = next_id + i
                cp.write_row((cid, doc_id, ord_, text, dl, emb[i]))
                postings.append((cid, tf, dl))
        with cur.copy("COPY postings (term, chunk_id, tf, dl) FROM STDIN") as cp:
            for cid, tf, dl in postings:
                for term, n in tf.items():
                    cp.write_row((term, cid, n, dl))
                    n_postings += 1
        cur.execute("SELECT setval(pg_get_serial_sequence('chunks', 'chunk_id'), greatest(%s, 1))",
                    (next_id + len(rows) - 1,))
    conn.commit()
    db.refresh_stats(conn)
    t_load = time.perf_counter()
    return {"documents": len(docs), "chunks": len(rows), "postings": n_postings,
            "seconds_chunk": round(t_chunk - t0, 1), "seconds_embed": round(t_embed - t_chunk, 1),
            "seconds_load": round(t_load - t_embed, 1)}
