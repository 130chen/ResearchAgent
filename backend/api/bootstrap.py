from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_project_env() -> None:
    """Load `.env` files before applying defaults.

    The loader is imported by file path on purpose: importing it through the
    `backend.research_agent` package would execute `backend/research_agent/config/__init__.py`,
    which builds the `Settings` object before the defaults below are applied.
    """
    loader_path = PROJECT_ROOT / "backend" / "research_agent" / "config" / "env_loader.py"
    if not loader_path.is_file():
        return
    spec = importlib.util.spec_from_file_location("_research_agent_env_loader", loader_path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_env_files()


_load_project_env()


def apply_backend_defaults() -> None:
    os.environ.setdefault("MYSQL_HOST", "127.0.0.1")
    os.environ.setdefault("MYSQL_PORT", "3306")
    os.environ.setdefault("MYSQL_DATABASE", "agent_studio")
    os.environ.setdefault("MYSQL_USER", "root")
    os.environ.setdefault("MYSQL_PASSWORD", "15211206")
    os.environ.setdefault("QDRANT_HOST", "127.0.0.1")
    os.environ.setdefault("QDRANT_PORT", "6333")
    os.environ.setdefault("VECTOR_STORE_PROVIDER", "qdrant")
    os.environ.setdefault("APP_NAME", "researchAgent2-backend")

    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(proxy_var, None)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")


apply_backend_defaults()

