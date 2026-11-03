# SFT + DPO Tool-Use Alignment Report

- Evaluation mode: `dry-run`
- Evaluation source: `experiments\tool_use_alignment\data\eval_cases.jsonl`
- Task: choose exactly one Research Copilot tool action, or `final_answer` when no tool is needed.
- Note: dry-run metrics are simulated pipeline checks; use `--mode real` for model results.

## Metrics

| Stage | Cases | JSON valid | Action accuracy | Tool-needed F1 | Argument match | Over-tool rate |
|---|---:|---:|---:|---:|---:|---:|
| base | 15 | 80.0% | 26.7% | 63.6% | 26.7% | 100.0% |
| sft | 15 | 100.0% | 73.3% | 92.3% | 73.3% | 50.0% |
| sft+dpo | 15 | 100.0% | 93.3% | 96.0% | 93.3% | 0.0% |

## Confusion Matrices

### base

```json
{
  "weather_lookup": {
    "invalid_json": 1,
    "final_answer": 1
  },
  "memory_read": {
    "local_rag_search": 1
  },
  "final_answer": {
    "public_web_search": 2
  },
  "asset_list": {
    "asset_list": 1
  },
  "todo_create": {
    "final_answer": 1
  },
  "local_rag_search": {
    "local_rag_search": 2
  },
  "public_web_search": {
    "invalid_json": 1,
    "local_rag_search": 1
  },
  "calculator": {
    "final_answer": 1,
    "invalid_json": 1
  },
  "memory_write": {
    "memory_write": 1
  },
  "todo_list": {
    "todo_create": 1
  }
}
```

### sft

```json
{
  "weather_lookup": {
    "final_answer": 1,
    "weather_lookup": 1
  },
  "memory_read": {
    "memory_read": 1
  },
  "final_answer": {
    "public_web_search": 1,
    "final_answer": 1
  },
  "asset_list": {
    "asset_list": 1
  },
  "todo_create": {
    "todo_create": 1
  },
  "local_rag_search": {
    "public_web_search": 1,
    "local_rag_search": 1
  },
  "public_web_search": {
    "public_web_search": 2
  },
  "calculator": {
    "calculator": 2
  },
  "memory_write": {
    "memory_read": 1
  },
  "todo_list": {
    "todo_list": 1
  }
}
```

### sft+dpo

```json
{
  "weather_lookup": {
    "final_answer": 1,
    "weather_lookup": 1
  },
  "memory_read": {
    "memory_read": 1
  },
  "final_answer": {
    "final_answer": 2
  },
  "asset_list": {
    "asset_list": 1
  },
  "todo_create": {
    "todo_create": 1
  },
  "local_rag_search": {
    "local_rag_search": 2
  },
  "public_web_search": {
    "public_web_search": 2
  },
  "calculator": {
    "calculator": 2
  },
  "memory_write": {
    "memory_write": 1
  },
  "todo_list": {
    "todo_list": 1
  }
}
```

## Interview Notes

- SFT teaches the model to emit the tool-call JSON schema from demonstrations.
- DPO uses chosen/rejected decisions to reduce over-tooling and wrong-tool selection.
- This is a lightweight RLHF-style preference alignment demo, not a full PPO RLHF reproduction.
