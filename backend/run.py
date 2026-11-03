from __future__ import annotations

import os

import uvicorn


if __name__ == "__main__":
    os.environ.setdefault("MYSQL_USER", "root")
    os.environ.setdefault("MYSQL_PASSWORD", "15211206")
    os.environ.setdefault("MYSQL_DATABASE", "agent_studio")
    os.environ.setdefault("QDRANT_HOST", "127.0.0.1")
    os.environ.setdefault("QDRANT_PORT", "6333")
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(proxy_var, None)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8001)

