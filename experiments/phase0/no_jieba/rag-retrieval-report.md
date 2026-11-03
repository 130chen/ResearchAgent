# RAG Retrieval Benchmark Report

- Data: `experiments\rag_retrieval\data\semantic_communication.jsonl`
- Cases: `15`
- Paraphrases: `6`
- Metrics: Hit@1, Hit@5, MRR@5, Coverage@5, Top-1 distractor drift rate.

## Strategy Summary

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | Drift rate |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 73.3% | 80.0% | 80.0% | 0.767 | 73.3% | 6.7% |
| step_back | 66.7% | 80.0% | 86.7% | 0.750 | 76.7% | 6.7% |
| hyde | 80.0% | 86.7% | 93.3% | 0.850 | 80.0% | 6.7% |
| hybrid_3 | 80.0% | 86.7% | 93.3% | 0.850 | 80.0% | 6.7% |
| hybrid_full | 80.0% | 86.7% | 93.3% | 0.850 | 80.0% | 6.7% |

## Paraphrase Robustness

| Strategy | Hit@1 | Hit@5 | MRR@5 | Coverage@5 | Drift rate |
|---|---:|---:|---:|---:|---:|
| baseline | 33.3% | 33.3% | 0.333 | 25.0% | 0.0% |
| hybrid_full | 100.0% | 100.0% | 1.000 | 58.3% | 0.0% |
