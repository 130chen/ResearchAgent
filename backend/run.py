from __future__ import annotations

import uvicorn

from app import _bootstrap  # noqa: F401  loads .env files and backend defaults


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8001)

