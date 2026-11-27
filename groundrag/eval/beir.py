"""Loading BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels/<split>.tsv)."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def load_queries(path: Path) -> dict[str, str]:
    with open(path) as f:
        return {str(r["_id"]): r["text"] for r in map(json.loads, f)}


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path) as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    return qrels
