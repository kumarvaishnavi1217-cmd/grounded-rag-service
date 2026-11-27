"""Tokenisation for BM25 and word-window chunking.

The analyser mirrors Lucene's English analyser closely enough for BM25 numbers to be
comparable with published Anserini/BEIR baselines: lowercase, split on non-alphanumerics,
drop Lucene's English stopwords, Porter2 (Snowball) stemming.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import snowballstemmer

# Lucene EnglishAnalyzer.ENGLISH_STOP_WORDS_SET
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "
    "then there these they this to was will with".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = snowballstemmer.stemmer("english")


def analyze(text: str) -> list[str]:
    """Lowercase, tokenise, remove stopwords and stem."""
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
    return _stemmer.stemWords(tokens)


def term_frequencies(text: str) -> tuple[Counter[str], int]:
    """Return (term -> tf, document length in analysed terms)."""
    terms = analyze(text)
    return Counter(terms), len(terms)


@dataclass(frozen=True)
class Chunk:
    ord: int
    text: str


def chunk_words(text: str, size: int = 200, stride: int = 160) -> list[Chunk]:
    """Split text into overlapping word windows (size words, advancing by stride).

    Short texts give a single chunk. The final window is aligned to the end of the text so
    the tail is never a tiny fragment.
    """
    if stride <= 0 or stride > size:
        raise ValueError("need 0 < stride <= size")
    words = text.split()
    if len(words) <= size:
        return [Chunk(0, " ".join(words))] if words else []
    starts = list(range(0, len(words) - size + 1, stride))
    if starts[-1] + size < len(words):
        starts.append(len(words) - size)
    return [Chunk(i, " ".join(words[s:s + size])) for i, s in enumerate(starts)]
