# RAG Retrieval Benchmark Report

- Data: `experiments\rag_retrieval\data\semantic_communication.jsonl`
- Cases: `15`
- Paraphrases: `6`
- Metrics: Hit@1, Hit@5, MRR@5, Coverage@5, Top-1 distractor drift rate.

## Strategy Summary

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | Drift rate |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 80.0% | 93.3% | 100.0% | 0.869 | 96.7% | 13.3% |
| step_back | 86.7% | 100.0% | 100.0% | 0.922 | 100.0% | 6.7% |
| hyde | 93.3% | 100.0% | 100.0% | 0.967 | 100.0% | 6.7% |
| hybrid_3 | 93.3% | 100.0% | 100.0% | 0.967 | 100.0% | 6.7% |
| hybrid_full | 93.3% | 100.0% | 100.0% | 0.967 | 100.0% | 6.7% |

## Paraphrase Robustness

| Strategy | Hit@1 | Hit@5 | MRR@5 | Coverage@5 | Drift rate |
|---|---:|---:|---:|---:|---:|
| baseline | 83.3% | 100.0% | 0.917 | 58.3% | 0.0% |
| hybrid_full | 100.0% | 100.0% | 1.000 | 100.0% | 0.0% |
