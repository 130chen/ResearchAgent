# RAG Retrieval Benchmark

This benchmark evaluates the local RAG retrieval chain, not a language model.

It compares several query strategies on a semantic communication dataset:

- `baseline`: original planned search queries
- `step_back`: original query + step-back abstraction + lexical keywords
- `hyde`: original query + lexical keywords + hypothetical document
- `hybrid_3`: original query + step-back + HyDE
- `hybrid_full`: full Query Rewrite strategy used by the application

The benchmark runs the same chain the application uses — BGE-M3 embeddings,
Qdrant vector search, BM25 sparse retrieval, RRF fusion and the BGE reranker —
so it needs Qdrant on `QDRANT_HOST:QDRANT_PORT` and the BGE-M3 / BGE-reranker
weights in `EMBEDDING_MODEL_DIR` / `RERANKER_MODEL_DIR`.

Run:

```bash
docker compose up -d qdrant
python experiments/rag_retrieval/evaluate.py
```

The benchmark indexes its corpus into a dedicated collection
(`rag_benchmark_eval` by default, override with `--collection` or
`RAG_BENCHMARK_COLLECTION`) and drops it afterwards, so live knowledge-base data
in `knowledge_chunks` is never read or modified. Pointing `--collection` at the
live collection is refused.

Outputs:

```text
experiments/rag_retrieval/reports/rag-retrieval-report.md
experiments/rag_retrieval/reports/metrics.json
```

If `metrics.json` already exists in the output directory, the run writes to
`reports/run-<timestamp>/` instead of overwriting it. Pass `--force` to
overwrite in place, or `--keep-collection` to inspect the benchmark collection
after the run.
