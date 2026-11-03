# researchAgent2 Integration Notes

researchAgent2 is now organized around a dedicated `research_agent` package.
The old nanobot runtime package has been removed.

## Architecture

- `research_agent/actions` contains action-facing entry points for projects,
  assets, TODOs, and research runs.
- `research_agent/agent` contains agent runtime entry points.
- `research_agent/config` contains runtime settings.
- `research_agent/context` contains database setup, ORM models, and API schemas.
- `research_agent/document` contains document upload and parsing logic.
- `research_agent/mcp` contains the MCP client.
- `research_agent/memory` contains working/episodic/semantic memory logic.
- `research_agent/retrievers` contains live/public tool routing.
- `research_agent/vector_store` contains Qdrant and vector retrieval logic.
- `backend/app/main.py` contains FastAPI routes and static workspace serving.
- `backend/app/_bootstrap.py` contains local backend defaults.

## Backend Boundary

The backend does not duplicate research functionality. It imports from
`research_agent` and exposes those capabilities through HTTP routes.

Changes to research behavior, retrieval, memory, models, MCP, and tool execution
belong under `research_agent`.

## Entrypoints

```powershell
cd E:\pycharm\ai-agent项目\researchAgent2
.\start_qdrant.ps1

cd E:\pycharm\ai-agent项目\researchAgent2\backend
python run.py
```
