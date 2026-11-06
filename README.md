# researchAgent2

researchAgent2 is a modular research-agent backend. It keeps the research
features from Research Copilot, but reorganizes the code into a package layout
closer to a real agent system:

```text
research_agent/
  actions/
  agent/
  config/
  context/
  document/
  mcp/
  memory/
  retrievers/
  vector_store/
  cli.py
  prompts.py

backend/
  app/
    main.py
    _bootstrap.py
    static/
```

## Responsibilities

- `research_agent/` contains the actual research-agent functionality.
- `backend/app/main.py` contains only FastAPI routes and workspace serving.
- `backend/app/_bootstrap.py` sets local backend defaults such as MySQL,
  Qdrant, and proxy cleanup.

## Run

Start Qdrant first:

```powershell
cd E:\pycharm\ai-agent项目\researchAgent2
.\start_qdrant.ps1
```

Start the backend:

```powershell
cd E:\pycharm\ai-agent项目\researchAgent2\backend
python run.py
```

Open:

```text
http://127.0.0.1:8001/
```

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
