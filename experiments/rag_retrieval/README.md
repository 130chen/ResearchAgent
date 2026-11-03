# RAG Retrieval Benchmark

This benchmark evaluates the local RAG retrieval chain, not a language model.

It compares several query strategies on a semantic communication dataset:

- `baseline`: original planned search queries
- `step_back`: original query + step-back abstraction + lexical keywords
- `hyde`: original query + lexical keywords + hypothetical document
- `hybrid_3`: original query + step-back + HyDE
- `hybrid_full`: full Query Rewrite strategy used by the application

Run:

```bash
python experiments/rag_retrieval/evaluate.py
```

Outputs:

```text
experiments/rag_retrieval/reports/rag-retrieval-report.md
experiments/rag_retrieval/reports/metrics.json
```

The default script uses the in-memory stub vector store so it can run quickly without Qdrant or BGE model downloads.
