# System Architecture

## Overview

The current system uses a single FastAPI service to host both the frontend
workspace and the backend runtime. Every user turn runs through one
Plan-Act-Observe agent loop, and local knowledge retrieval is exposed to the
agent as the `local_rag_search` tool. Project state is persisted in MySQL (or
SQLite in local mode).

```mermaid
flowchart LR
    UI[Browser Workspace] --> API[FastAPI Runtime API]
    API --> AG[Agent Loop]
    AG --> LLM[LLM Planner / Decision / Synthesis]
    AG --> TOOLS[Tool Registry]
    TOOLS --> RAG[local_rag_search]
    TOOLS --> WEB[weather_lookup / public_web_search]
    TOOLS --> MEMTOOL[memory_read / memory_write]
    TOOLS --> TASK[todo_* / asset_list / calculator]
    RAG --> RET[Query Rewrite + Hybrid Retrieval]
    AG --> MEM[Memory Consolidation]
    API --> DB[(MySQL / SQLite)]
    API --> REDIS[(Redis)]
    API --> MINIO[(MinIO)]
    API --> QDRANT[(Qdrant)]
    CFG[DeepSeek Config<br/>Local Embedding Config] --> API
```

## Backend Layers

- `backend/app/main.py`: HTTP routes, lifespan startup, static frontend mount
- `research_agent/agent/`: plan generation and the text-JSON / native tool loops
- `research_agent/runtime/`: typed tool contracts, registry, provider adapter and bootstrap
- `research_agent/tools/`: one `Tool` subclass per capability, with a Pydantic input model
- `research_agent/skills/`: capability grouping metadata that references tool names
- `research_agent/rag/`: query rewrite, hybrid retrieval, ingestion and vector stores
- `research_agent/actions/`: project, asset, TODO, memory and research actions
- `research_agent/memory/`: layered memory consolidation and semantic memory
- `research_agent/context/`: SQLAlchemy models and Pydantic request/response schemas
- `backend/app/static/`: browser workspace UI

## Runtime Flow

```mermaid
sequenceDiagram
    participant U as User
    participant W as Workspace
    participant R as Runtime API
    participant A as Agent Loop
    participant T as Tools
    participant D as Database

    U->>W: Ask a question
    W->>R: POST /projects/{id}/sessions/{id}/run/stream
    R->>R: Build project / session / memory context
    R->>A: Start Plan-Act-Observe loop
    loop Until final answer or AGENT_MAX_STEPS
        A->>A: Decide next action
        alt Tool call needed
            A->>T: Execute selected tool
            T->>R: RAG retrieval / live lookup / memory / TODO
            T-->>A: Observation + evidence
        else Enough information
            A->>A: Produce final answer
        end
    end
    A-->>R: Plan trace + evidence + answer
    R->>R: Consolidate memory and assess answer quality
    R->>D: Persist run + memory
    R-->>W: Stream plan / trace / answer / complete
```

## Notes

- `/run` and `/run/stream` are aliases of `/agent/run` and `/agent/run/stream`.
  All four endpoints execute the same agent loop.
- `local_rag_search` is a normal agent tool: it retrieves and labels local
  evidence, but the agent decides when to call it and how to synthesize the
  final answer.
- Every tool is defined once in Python: `Tool` subclass + Pydantic input model
  in `research_agent/tools/<name>/tool.py`. `runtime.bootstrap.build_tool_registry`
  registers all nine tools, and both the text-JSON and native loops execute
  through that registry. There are no `tool.json` manifests and no handler
  lookup by import path.
- `EXECUTION_MODE` no longer exists. The previous Plan-ReAct-MCP and
  Plan-and-Solve entry paths are no longer reachable from the API.
- The current frontend is backend-served to keep the deployment simple and reliable.
- The local Docker Compose profile mounts `/var/run/docker.sock` so the runtime can launch the GitHub MCP server container; this is a high-privilege development setting.
