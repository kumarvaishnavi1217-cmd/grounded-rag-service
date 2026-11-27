"""Command line: groundrag <init|ingest-beir|eval-retrieval|eval-answers|bench-http|serve>."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import db
from .config import get_settings


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="groundrag")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create the schema")
    i = sub.add_parser("ingest-beir", help="load a BEIR corpus.jsonl")
    i.add_argument("data_dir", type=Path)
    i.add_argument("--reset", action="store_true", help="drop all tables first")
    r = sub.add_parser("eval-retrieval")
    r.add_argument("data_dir", type=Path)
    r.add_argument("--split", default="test")
    r.add_argument("--out", type=Path, default=Path("results/retrieval.json"))
    tn = sub.add_parser("tune-dev", help="grid-search fusion/rerank weights on the dev split")
    tn.add_argument("data_dir", type=Path)
    tn.add_argument("--out", type=Path, default=Path("results/tuning.json"))
    a = sub.add_parser("eval-answers")
    a.add_argument("data_dir", type=Path)
    a.add_argument("-n", type=int, default=100)
    a.add_argument("--out", type=Path, default=Path("results/answers.json"))
    b = sub.add_parser("bench-http")
    b.add_argument("data_dir", type=Path)
    b.add_argument("--url", default="http://127.0.0.1:8000")
    b.add_argument("--mode", default="hybrid_rerank", choices=["bm25", "dense", "hybrid", "hybrid_rerank"])
    b.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    settings = get_settings()

    if args.cmd == "init":
        with db.connect(settings) as conn:
            db.create_schema(conn, settings.embed_dim)
    elif args.cmd == "ingest-beir":
        from .ingest import ingest, read_beir_corpus
        from .models import SentenceEmbedder
        with db.connect(settings) as conn:
            if args.reset:
                db.drop_schema(conn)
            db.create_schema(conn, settings.embed_dim)
            docs = read_beir_corpus(args.data_dir / "corpus.jsonl")
            emb = SentenceEmbedder(settings.embed_model, settings.query_instruction, settings.device)
            stats = ingest(conn, docs, emb, settings, cache_dir=Path("data/cache"),
                           cache_key=f"{settings.embed_model}|{settings.chunk_words}|{settings.chunk_stride}")
            db.create_indexes(conn)
        print(json.dumps(stats, indent=2))
    elif args.cmd == "eval-retrieval":
        from .eval.run import eval_retrieval
        eval_retrieval(args.data_dir, settings, args.split, args.out)
    elif args.cmd == "tune-dev":
        from .eval.tune import tune_dev
        tune_dev(args.data_dir, settings, args.out)
    elif args.cmd == "eval-answers":
        from .eval.run import eval_answers
        eval_answers(args.data_dir, settings, args.n, out=args.out)
    elif args.cmd == "bench-http":
        from .eval.run import bench_http
        bench_http(args.url, args.data_dir, mode=args.mode, out=args.out or Path(f"results/latency_{args.mode}.json"))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("groundrag.api:app_factory", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
