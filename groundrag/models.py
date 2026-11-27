"""Embedding and reranking models (sentence-transformers), loaded lazily."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Embedder(Protocol):
    dim: int

    def encode_passages(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray: ...
    def encode_query(self, text: str) -> np.ndarray: ...


class SentenceEmbedder:
    """Bi-encoder with an optional query instruction (BGE style); L2-normalised output."""

    def __init__(self, name: str, query_instruction: str = "", device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name, device=pick_device(device))
        self.model.max_seq_length = 512
        self.query_instruction = query_instruction
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_passages(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=len(texts) > 5000).astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_instruction + text], normalize_embeddings=True,
                                 convert_to_numpy=True)[0].astype(np.float32)


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder for tests and CI (no model download)."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        from zlib import crc32

        from .text import analyze
        v = np.zeros(self.dim, dtype=np.float32)
        for t in analyze(text):
            v[crc32(t.encode()) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_passages(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, name: str, device: str | None = None):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name, device=pick_device(device), max_length=512)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return self.model.predict([(query, p) for p in passages], batch_size=32,
                                  show_progress_bar=False).tolist()


class OverlapReranker:
    """Term-overlap reranker for tests and CI."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        from .text import analyze
        q = set(analyze(query))
        return [len(q & set(analyze(p))) / (len(q) or 1) for p in passages]
