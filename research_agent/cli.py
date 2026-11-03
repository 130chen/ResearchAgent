"""Command-line entrypoint for the researchAgent2 backend."""

from __future__ import annotations


def main() -> None:
    import uvicorn

    from backend.app import _bootstrap as _bootstrap
    from research_agent.config import settings

    uvicorn.run(
        "backend.app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
