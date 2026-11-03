# Backend Scripts

Initialize the MySQL database and create tables:

```powershell
cd E:\pycharm\ai-agent项目\researchAgent2\backend
python scripts\init_mysql.py
```

The script creates:

- database: `agent_studio`
- user: `root`
- password: `15211206`
- SQLAlchemy tables required by `app.db_models`

