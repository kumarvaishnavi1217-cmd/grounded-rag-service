"""Cited answer generation against any OpenAI-compatible chat endpoint."""
from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import httpx

from .config import Settings

ABSTAIN = "I cannot answer this from the provided sources."

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources provided.\n"
    "Rules:\n"
    "- Write 2 to 4 sentences of plain prose.\n"
    "- Put the citation at the END of each sentence, before the full stop, e.g. "
    "\"Index funds usually charge lower fees than actively managed funds [2].\" "
    "Use [1][3] when a sentence needs two sources.\n"
    "- Every sentence must restate something a source says, staying close to the source's wording. "
    "Do not add examples, names, numbers or conclusions that are not written in the cited source.\n"
    "- Only cite a source that actually states the information. Do not use outside knowledge.\n"
    "- If the sources do not contain the answer, reply exactly: " + ABSTAIN
)

_CITE = re.compile(r"\[(\d+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[\[A-Z0-9\"'(])|\n+")


# One worked example (not from the evaluation data) showing the citation format.
_EXAMPLE_SOURCES = [
    "Most index funds charge expense ratios below 0.2%, while actively managed funds often charge 0.5% to 1%.",
    "Your employer may match 401(k) contributions up to a percentage of your salary.",
    "Over decades, a difference of half a percent in annual fees compounds into a large gap in final savings.",
]
_EXAMPLE_QUESTION = "Why do people recommend index funds over actively managed funds?"
_EXAMPLE_ANSWER = (
    "Index funds usually charge much lower fees, often below 0.2% a year compared with 0.5% to 1% for active funds [1]. "
    "Because fees compound, even a half-percent difference grows into a large gap in savings over decades [3]."
)


def _user_turn(question: str, passages: Sequence[str]) -> str:
    sources = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return f"Sources:\n{sources}\n\nQuestion: {question}\nAnswer:"


def build_prompt(question: str, passages: Sequence[str]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_turn(_EXAMPLE_QUESTION, _EXAMPLE_SOURCES)},
        {"role": "assistant", "content": _EXAMPLE_ANSWER},
        {"role": "user", "content": _user_turn(question, passages)},
    ]


@dataclass
class Statement:
    text: str            # sentence with citation markers removed
    citations: list[int]  # 1-based source numbers, in order, de-duplicated, valid only


def parse_citations(answer: str, n_sources: int) -> list[Statement]:
    """Split an answer into sentences and attach the [n] citations found in each.

    Markers that point outside 1..n_sources are dropped (they cannot be grounded). Markers inside a
    sentence (leading or trailing) belong to it; a segment that is only markers belongs to the sentence
    before it.
    """
    statements: list[Statement] = []
    for raw in _SENT.split(answer.strip()):
        raw = raw.strip()
        if not raw:
            continue
        cites: list[int] = []
        for m in _CITE.findall(raw):
            n = int(m)
            if 1 <= n <= n_sources and n not in cites:
                cites.append(n)
        text = re.sub(r"\s+", " ", _CITE.sub("", raw)).strip()
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        if not re.search(r"[A-Za-z0-9]", text):
            if statements and cites:
                statements[-1].citations += [c for c in cites if c not in statements[-1].citations]
            continue
        statements.append(Statement(text, cites))
    return statements


def is_abstention(answer: str) -> bool:
    return "cannot answer this from the provided sources" in answer.lower()


@dataclass
class Generation:
    answer: str
    statements: list[Statement]
    abstained: bool
    latency_ms: float
    usage: dict = field(default_factory=dict)


class LLMClient:
    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.s = settings
        self.client = client or httpx.Client(timeout=settings.llm_timeout_s)

    def answer(self, question: str, passages: Sequence[str]) -> Generation:
        t0 = time.perf_counter()
        r = self.client.post(
            f"{self.s.llm_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.s.llm_api_key}"},
            json={"model": self.s.llm_model, "messages": build_prompt(question, passages),
                  "temperature": 0.0, "max_tokens": self.s.llm_max_tokens, "seed": 0},
        )
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"]["content"].strip()
        latency = (time.perf_counter() - t0) * 1e3
        abstained = is_abstention(text)
        return Generation(text, [] if abstained else parse_citations(text, len(passages)), abstained,
                          round(latency, 1), body.get("usage", {}))
