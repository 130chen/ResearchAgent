# researchAgent2

researchAgent2 is a modular research-agent backend. It keeps the research
features from Research Copilot, but reorganizes the code into a package layout
closer to a real agent system:

```text
frontend/
  index.html
  app.js
  styles.css

backend/
  api/                 # FastAPI delivery layer
    main.py
    bootstrap.py
  research_agent/      # the agent engine, sibling to api/
    actions/
    agent/
    config/
    context/
    mcp/
    memory/
    rag/
    retrievers/
    runtime/
    skills/
    tools/
  run.py               # process entrypoint (reads BACKEND_HOST / BACKEND_PORT)

tests/
  backend/           # tests for the FastAPI layer
  research_agent/    # tests for the agent engine, mirrors backend/research_agent/
  experiments/

scripts/
  dev/               # local smoke tests, setup helpers
  mcp/               # MCP SDK exploration scripts
  db/                # database bootstrap scripts
```

## Responsibilities

- `research_agent/` contains the actual research-agent functionality.
- `backend/api/main.py` contains only FastAPI routes and workspace serving.
- `backend/api/bootstrap.py` sets local backend defaults such as MySQL,
  Qdrant, and proxy cleanup.

## Run

Start Qdrant first:

```powershell
.\start_qdrant.ps1
```

Start the backend:

```powershell
cd backend
python run.py
```

Open:

```text
http://127.0.0.1:8001/
```

To bind a different host/port, set `BACKEND_HOST` / `BACKEND_PORT` in `.env`
(only `python run.py` and the installed `researchAgent2` command honour them;
`start_backend.ps1` and the Dockerfile pass the port on the command line).

## Configuration

Runtime settings are read from environment variables and from `.env` files.
Copy the tracked example and edit it:

```powershell
Copy-Item .env.example .env
```

The `.env` file is gitignored. Supported locations, in precedence order:

1. Real environment variables (always win).
2. `./.env` (the current working directory, normally `backend/.env`).
3. `backend/.env`.
4. Project-root `.env`.

A minimal `.env` for the LLM:

```text
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
LLM_API_BASE=https://api.deepseek.com
LLM_API_KEY=sk-your-key
```

The backend must be restarted after changing `.env`. Do not add inline
comments after values (e.g. `KEY=value  # note`).

## MySQL

Local defaults:

```text
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_DATABASE=agent_studio
MYSQL_USER=root
MYSQL_PASSWORD=15211206
```

Initialize tables:

```powershell
cd E:\pycharm\ai-agent项目\researchAgent2\backend
python scripts\init_mysql.py
```
