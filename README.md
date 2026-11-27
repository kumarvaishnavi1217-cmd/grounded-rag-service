# Grounded RAG Service

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A question-answering service that answers **only from retrieved sources and cites them sentence by sentence**. Retrieval runs entirely in **PostgreSQL**: BM25 over an inverted-index table, plus **pgvector** HNSW for dense search. The two are fused with reciprocal rank fusion and re-scored by a cross-encoder. An **evaluation harness** measures retrieval quality, citation quality and latency on a public labelled benchmark, and every number below comes from it.

**Stack:** Python · FastAPI · PostgreSQL 17 + pgvector 0.8 · sentence-transformers · llama.cpp (any OpenAI-compatible LLM) · pytest · GitHub Actions · Docker

## Results

The benchmark is **FiQA-2018** (BEIR): 57,638 financial forum answers and **648 labelled test questions**. Weights were selected on the separate 500-question dev split, and the test split was scored once. Brackets are 95% bootstrap CIs. The hardware is an Apple M1 laptop with 8 GB RAM, with retrieval models on the **CPU**. Full method: [docs/EVALUATION.md](docs/EVALUATION.md).

### Retrieval (648 test questions)

| Pipeline | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Latency p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| BM25 (SQL) | 0.233 [0.209, 0.258] | 0.290 [0.259, 0.319] | 0.506 | 0.290 | 16 / 34 |
| Dense, bge-small + HNSW | 0.395 [0.367, 0.424] | 0.451 [0.420, 0.483] | 0.669 | 0.480 | 17 / 20 |
| Hybrid RRF, equal weights | 0.357 [0.330, 0.384] | 0.435 [0.404, 0.465] | 0.665 | 0.429 | 39 / 63 |
| Hybrid RRF + cross-encoder, untuned | 0.370 [0.342, 0.398] | 0.442 [0.411, 0.473] | 0.665 | 0.440 | 872 / 1527 |
| Hybrid RRF, dev-tuned BM25 weight | 0.398 [0.371, 0.426] | 0.460 [0.429, 0.490] | 0.669 | 0.480 | 43 / 71 |
| **Hybrid + rerank, dev-tuned (default)** | **0.404** [0.377, 0.433] | **0.470** [0.438, 0.500] | 0.669 | 0.484 | 962 / 1630 |

These latencies are in-process. HTTP latencies are under [Serving latency](#serving-latency).

**What the numbers say**

- **The implementation checks out against published baselines.** SQL BM25 scores nDCG@10 0.233, against 0.236 for Anserini in the BEIR paper. Dense scores 0.395, against 0.403 for bge-small on MTEB. A test also checks the SQL BM25 against a direct implementation of the formula to within 1e-9.
- **Naive hybrid search hurt.** Equal-weight fusion with BM25 scored 3.8 points of nDCG *below* dense alone, and the off-the-shelf MS MARCO cross-encoder didn't recover the loss. On FiQA, BM25 is much weaker than the dense model, and a fusion that treats them equally drags the ranking down.
- **Tuning on the dev split fixed it.** With a grid search over the fusion weight and the reranker blend on the 500 dev questions, the dev-tuned pipeline beats the untuned hybrid by **+4.8 nDCG points** (p < 0.001, paired bootstrap). It beats dense alone on **recall@10 by +1.9 points** (95% CI [+0.5, +3.3], p = 0.007), and on nDCG@10 by +0.9 points, which isn't significant (p = 0.11). See [results/significance.txt](results/significance.txt).
- **On CPU, the reranker isn't worth its cost.** Over the tuned hybrid, the cross-encoder adds +0.6 nDCG points, which isn't significant (p = 0.17), and costs about 1.2 s at p95 over HTTP. For CPU deployments, `mode=hybrid` gives 0.398 nDCG@10 at a 79 ms p95. The reranker stays the default because it measured best, and it is cheap on a GPU.

### Cited answers (100 test questions)

The 100 questions are a fixed random sample (seed 0) of the test split. The pipeline retrieves the top 5 chunks with the default pipeline, and **Qwen2.5-3B-Instruct** (4-bit, `llama-server`, temperature 0) writes the answer. Citations are scored with the ALCE method, using an NLI model as the judge.

| Metric | Value |
|---|---:|
| Questions answered / abstained | 99 / 1 |
| Statements per answer | 3.2 |
| Answers that cite at least one source | 91% |
| **Citation recall**: statement entailed by its cited passages | **26.9%** [20.5, 33.3] |
| **Citation precision**: citations that are needed and supportive | **27.0%** [20.5, 33.3] |
| Labelled citation precision: citations pointing at a qrels-relevant document (lower bound) | 31.7% [24.3, 39.6] |
| Generation latency p50 / p95, 3B model on M1 GPU | 11.0 s / 15.9 s |

- **The prompt was developed on dev questions only.** The first prompt left most sentences uncited. Adding a one-shot example and a "stay close to the source wording" rule raised citation recall on 30 dev questions from 17.5% to 24.2%, and on test from 20.9% (first prompt, kept in `results/answers_prompt_v1.json`) to 26.9%.
- **The bottleneck is the model, not the retriever.** In the records I inspected by hand, unsupported statements typically added a name, an example or a conclusion that the cited passage doesn't contain. Where the model paraphrased closely, the judge accepted the statement. The harness makes that measurable. Pointing `RAG_LLM_BASE_URL` at a larger model is a one-line change, and the same command re-scores it.


### Serving latency

This measures `POST /search` over HTTP (uvicorn, top 10), from one sequential client sending all 648 test questions after 10 warm-up requests. Retrieval models run on the CPU of the M1 laptop.

| Mode | p50 | p95 | p99 | nDCG@10 |
|---|---:|---:|---:|---:|
| `hybrid` (dev-tuned fusion, no reranker) | 41 ms | **79 ms** | 121 ms | 0.398 |
| `hybrid_rerank` (default) | 847 ms | **1,233 ms** | 2,004 ms | 0.404 |

Raw output: [results/latency_hybrid.json](results/latency_hybrid.json) and [results/latency_hybrid_rerank.json](results/latency_hybrid_rerank.json).


## How it works

```mermaid
flowchart LR
  Q[question] --> T[analyse: lowercase, stopwords, Porter2] --> B["BM25 in SQL<br/>(inverted index table)"]
  Q --> E["embed query<br/>bge-small-en-v1.5"] --> V["pgvector HNSW<br/>cosine, ef_search 200"]
  B -- top 100 --> F["weighted RRF<br/>w_bm25 = 0.1, k = 60"]
  V -- top 100 --> F
  F -- top 30 --> R["cross-encoder rerank<br/>blend 0.5 with fused score"]
  R -- top 5 --> L["LLM (OpenAI-compatible)<br/>answer + [n] citations"]
  L --> P["parse statements + citations<br/>(abstain if unsupported)"]
```

| Part | Implementation |
|---|---|
| Storage | `documents`, `chunks` (200-word windows, stride 160, `vector(384)`), and `postings(term, chunk_id, tf, dl)` with `term_stats(df)` and `corpus_stats`. Bulk load uses `COPY` (binary for vectors). Re-ingesting a document replaces its chunks and postings atomically. |
| BM25 | Lucene BM25 (k1 = 0.9, b = 0.4) as one SQL query over an index-only scan. All maths is `float8`: moving off `numeric` cut p95 from 411 ms to 34 ms. |
| Dense | `BAAI/bge-small-en-v1.5` with a query instruction, normalised. HNSW index (m = 16, ef_construction = 64). |
| Fusion and rerank | Weighted reciprocal rank fusion, then `cross-encoder/ms-marco-MiniLM-L-6-v2` on the top 30. Reranker and fused scores are min-max blended. Weights come from `groundrag tune-dev`. |
| Generation | Any OpenAI-compatible endpoint (tested with llama.cpp `llama-server` and Qwen2.5-3B-Instruct). A system prompt plus a one-shot example asks for a citation on every sentence and a fixed abstention sentence when the sources don't answer the question. |
| API | `POST /search` (`bm25`, `dense`, `hybrid` or `hybrid_rerank` mode, per-stage timings), `POST /ask` (answer, statements with citations, numbered sources), `POST /documents` (ingest), `GET /health`. |

## Quickstart

```bash
# 1. Postgres + pgvector, and the API
docker compose up -d                      # API on http://localhost:8000/docs

# or locally
pip install -e ".[models,dev]"
export RAG_DATABASE_URL=postgresql://rag@localhost:5432/rag

# 2. a local LLM (any OpenAI-compatible server works; set RAG_LLM_BASE_URL / RAG_LLM_MODEL)
llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --alias qwen2.5-3b-instruct -c 4096 --port 8080

# 3. reproduce the benchmark
groundrag ingest-beir data/raw/fiqa       # BEIR-format folder: corpus.jsonl, queries.jsonl, qrels/
groundrag tune-dev data/raw/fiqa          # -> results/tuning.json   (dev split only)
groundrag eval-retrieval data/raw/fiqa    # -> results/retrieval.json (test split)
groundrag eval-answers data/raw/fiqa -n 100
groundrag serve & groundrag bench-http data/raw/fiqa
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Should I pay off my mortgage early or invest?"}' | jq '.answer, .statements, .sources[].doc_id'
```

## Tests and CI

There are 32 tests. Unit tests cover the analyser, chunking, metrics (checked against hand calculations), weighted RRF, score blending, citation parsing and ALCE scoring. Integration tests run against a **live Postgres + pgvector**: ingest, SQL BM25 against the reference formula, all four retrieval modes, re-ingest without orphaned postings, and the API end to end with a mocked LLM.

GitHub Actions runs ruff and pytest against a `pgvector/pgvector:0.8.1-pg17` service container. The job fails if the database tests are skipped, and a second job builds the Docker image.

## Limitations

- **Hardware.** All latencies were measured on one 8 GB M1 laptop with CPU inference for retrieval. A GPU would mostly shrink the cross-encoder and LLM times.
- **Citation judge.** Citation scores use a 184M-parameter NLI model, which is weaker than ALCE's T5-11B judge. Treat them as conservative estimates.
- **Judgements are sparse.** FiQA judgements cover only about 2.6 documents per question, so label-based metrics understate quality whenever an unlabelled forum answer is also correct.
- **Prompt development.** The prompt and weights were developed on dev questions only. The first test run with the earlier prompt is kept in `results/answers_prompt_v1.json` for transparency.

## References

- Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets & Benchmarks 2021.
- Maia et al. *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering (FiQA).* 2018.
- Cormack, Clarke, Büttcher. *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods.* SIGIR 2009.
- Gao, Yen, Yu, Chen. *Enabling Large Language Models to Generate Text with Citations (ALCE).* EMNLP 2023.
- Xiao et al. *C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE).* 2023.

## License

MIT. The FiQA corpus is not redistributed. Download it with the BEIR tools. `results/answers*.json` include the 100 sampled question texts and the generated answers, so they can be inspected.
