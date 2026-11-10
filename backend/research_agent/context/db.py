from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from backend.research_agent.config import settings


class Base(DeclarativeBase):
    pass


def _sqlite_path(url: str) -> Path | None:
    if url.startswith("sqlite+aiosqlite:///"):
        return Path(url.replace("sqlite+aiosqlite:///", "", 1)).resolve()
    return Path(url.replace("sqlite:///", "", 1)).resolve() if url.startswith("sqlite:///") else None


def _async_database_url(url: str) -> str:
    """Map a sync SQLAlchemy URL onto its async driver."""

    if url.startswith("sqlite+aiosqlite://"):
        return url
    if url.startswith("sqlite://"):
        return "sqlite+aiosqlite://" + url[len("sqlite://") :]
    if url.startswith("mysql+asyncmy://"):
        return url
    if url.startswith("mysql+"):
        return "mysql+asyncmy://" + url.split("://", 1)[1]
    if url.startswith("mysql://"):
        return "mysql+asyncmy://" + url[len("mysql://") :]
    return url


database_url = settings.resolved_database_url
sqlite_path = _sqlite_path(database_url)
if sqlite_path:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

async_database_url = _async_database_url(database_url)

engine = create_async_engine(async_database_url, pool_pre_ping=True)
AsyncSessionLocal = async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


async def get_db() -> AsyncIterator[AsyncSession]:
    async with AsyncSessionLocal() as db:
        yield db


async def init_db() -> None:
    #让 SQLAlchemy 知道有哪些数据表需要被创建
    from backend.research_agent.context import db_models  # noqa: F401

    #创建所有数据表
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        if async_database_url.startswith("mysql"):
            await connection.execute(text("ALTER TABLE assets MODIFY COLUMN content LONGTEXT NOT NULL"))
