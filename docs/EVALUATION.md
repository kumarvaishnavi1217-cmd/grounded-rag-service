# Evaluation methodology

All numbers in the README come from the commands below, run on the hardware stated with each result. Raw per-query outputs are in `results/`.

## Data

**FiQA-2018** (financial opinion QA) in BEIR format (Thakur et al., NeurIPS 2021 Datasets & Benchmarks):

| | |
|---|---|
| Corpus | 57,638 forum answers (StackExchange *Personal Finance & Money*) |
| Labelled test questions | 648, with 1,706 human relevance judgements (on average 2.6 relevant documents per question) |
| SHA-256 `corpus.jsonl` | `a5e31bffdcbab9dbe0ff849faa170a6e71b60587ff3a99a4272584183e64d729` |
| SHA-256 `qrels/test.tsv` | `6adc2a640dcdd22bb8b3858f89107adef2a7c3db20a63550dfa7a0f71e379e44` |

Nothing is tuned on the test split. The fixed hyper-parameters are standard defaults: BM25 k1 = 0.9 and b = 0.4 (Anserini), RRF k = 60 (Cormack et al., 2009), and rerank depth 30. Two weights are selected on the **500-question dev split** (`qrels/dev.tsv`, which has no overlap with the test questions) by grid search: the BM25 weight in the fusion, from {0, 0.1, 0.25, 0.5, 0.75, 1}, and the reranker blend, from {0, 0.25, 0.5, 0.75, 1}. The best dev nDCG@10 (0.425) came from w_bm25 = 0.1 and blend = 0.5 (`results/tuning.json`). The test split was then scored once, alongside the untuned baselines.

## 1. Retrieval: `groundrag eval-retrieval data/raw/fiqa`

Every one of the 648 test questions runs through four pipelines over the same index:

| Mode | What it does |
|---|---|
| `bm25` | BM25 computed in SQL over an inverted index table in Postgres, using Lucene's English analyser (stopwords plus Porter2 stemming). |
| `dense` | `BAAI/bge-small-en-v1.5` embeddings with pgvector HNSW (cosine; m = 16, ef_construction = 64, ef_search = 200). |
| `hybrid` | Reciprocal rank fusion of the top 100 from each. |
| `hybrid_rerank` | The fused head (top 30) is re-scored by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`. |

Documents are split into overlapping 200-word windows (stride 160). A chunk ranking is collapsed to a document ranking by keeping each document's best chunk, and the metrics are computed at document level against the qrels:

- **recall@k** is the share of a question's relevant documents found in the top k. **nDCG@10** and **MRR@10** use the BEIR / `trec_eval` definitions (`groundrag/eval/metrics.py`, unit-tested against hand calculations).
- 95% CIs come from a percentile bootstrap over questions (2,000 resamples).

**Sanity check against published numbers.** The BM25 and dense rows can be compared with published FiQA results: BM25 nDCG@10 0.236 (BEIR paper, Anserini) and bge-small-en-v1.5 0.403 (MTEB). If the numbers here land close to those, the BM25 SQL and the pgvector setup are behaving as expected. `tests/test_integration_db.py` also checks that the SQL BM25 equals a direct Python implementation of the formula to within 1e-9.

## 2. Cited answers: `groundrag eval-answers data/raw/fiqa -n 100`

The harness takes a fixed random sample of 100 test questions (seed 0). For each one:
1. It retrieves the top 5 chunks with `hybrid_rerank`.
2. A local LLM (Qwen2.5-3B-Instruct, Q4_K_M GGUF, served by `llama-server`, temperature 0) is told to answer **only** from the numbered sources, to cite `[n]` after every sentence, and to abstain with a fixed sentence if the sources don't contain the answer.
3. The prompt is a system prompt plus one worked example (not from FiQA). It was iterated on 30 *dev* questions only: v1 to v2 raised dev citation recall from 17.5% to 24.2%. The earlier v1 test run is kept in `results/answers_prompt_v1.json`.
4. The answer is split into statements. Each statement gets its citations, and markers pointing outside 1..5 are dropped.

**Citation recall and precision** follow ALCE (Gao et al., *Enabling LLMs to Generate Text with Citations*, EMNLP 2023), with the NLI model `cross-encoder/nli-deberta-v3-base` as the judge:
- *Citation recall*: the share of statements entailed by the concatenation of their cited passages. A statement with no citation counts as unsupported.
- *Citation precision*: the share of citations that are not irrelevant. A citation is irrelevant if it doesn't entail the statement on its own **and** the remaining citations still do. Every citation of an unsupported statement counts as imprecise.
- Both are computed per answer and macro-averaged over the answered questions. Abstentions are reported separately.

As a stricter, label-based check, *labelled citation precision* is the share of citations that point at a document marked relevant in the FiQA qrels. This is a lower bound, because FiQA labels only about 2.6 relevant documents per question and many unlabelled forum answers are also on topic.

**NLI judge limits.** A 184M-parameter NLI model is a weaker judge than the T5-11B TRUE model used in ALCE. Inputs longer than 512 tokens are truncated, which can only make a supported statement look unsupported. Treat the absolute values as conservative estimates, and the comparisons as the more useful signal.

## 3. Latency: `groundrag bench-http data/raw/fiqa`

The API runs under `uvicorn` against the local Postgres. One sequential client sends `POST /search` (top 10) for all 648 test questions after 10 warm-up requests, in both `hybrid` and `hybrid_rerank` modes. The latency is measured client-side and includes HTTP, query embedding, both first-stage searches, fusion, chunk fetch and reranking. The hardware is reported with the results: an Apple M1 laptop with 8 GB of RAM with the retrieval models on the CPU (the LLM runs on the M1 GPU through llama.cpp Metal). Generation latency is reported separately because it depends on the LLM backend.
