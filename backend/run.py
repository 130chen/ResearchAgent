from __future__ import annotations

try:
    from api import bootstrap as _bootstrap  # noqa: F401  loads .env files and backend defaults
except ModuleNotFoundError:
    from backend.api import bootstrap as _bootstrap  # noqa: F401


def main() -> None:
    import uvicorn

    from backend.research_agent.config import settings

    uvicorn.run(
        "backend.api.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
