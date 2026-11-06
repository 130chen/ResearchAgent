# DB Scripts

Initialize the MySQL database and create tables (run from the repo root):

```powershell
.\.venv\Scripts\python.exe scripts\db\init_mysql.py
```

The script creates:

- database: `agent_studio`
- user: `root`
- password: `15211206`
- SQLAlchemy tables required by `research_agent.context.db_models`
