from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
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


# Columns added to an already-deployed ``research_runs`` table by the execution
# trace / time-travel feature.  ``create_all`` never alters an existing table, so
# the same statements live here (applied on startup) and in
# ``scripts/db/migrate_agent_trace.py`` (the explicit migration entry point).
RESEARCH_RUN_LINEAGE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("parent_run_id", "VARCHAR(40) NULL", "VARCHAR(40)"),
    ("forked_from_event_id", "VARCHAR(40) NULL", "VARCHAR(40)"),
    ("origin", "VARCHAR(16) NOT NULL DEFAULT 'user'", "VARCHAR(16) NOT NULL DEFAULT 'user'"),
    ("fork_instruction", "TEXT NOT NULL", "TEXT NOT NULL DEFAULT ''"),
)


def _table_columns(connection: Connection, table_name: str) -> set[str]:
    inspector = inspect(connection)
    if table_name not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(table_name)}


def upgrade_research_run_table(connection: Connection) -> list[str]:
    """Add the branch-lineage columns to an existing ``research_runs`` table.

    Idempotent: returns the columns it actually added.  MySQL gets the
    explicit ``NULL``/default form; SQLite needs a default for the NOT NULL
    columns it is asked to add to a non-empty table.
    """

    existing = _table_columns(connection, "research_runs")
    added: list[str] = []
    is_mysql = connection.dialect.name in {"mysql", "mariadb"}

    for name, mysql_type, sqlite_type in RESEARCH_RUN_LINEAGE_COLUMNS:
        if name in existing:
            continue
        column_type = mysql_type if is_mysql else sqlite_type
        connection.execute(text(f"ALTER TABLE research_runs ADD COLUMN {name} {column_type}"))
        added.append(name)

    # Backfill lineage defaults for rows written before the columns existed.
    if "origin" in added:
        connection.execute(text("UPDATE research_runs SET origin = 'user' WHERE origin IS NULL"))
    if "fork_instruction" in added:
        connection.execute(
            text("UPDATE research_runs SET fork_instruction = '' WHERE fork_instruction IS NULL")
        )
    return added


async def init_db() -> None:
    #让 SQLAlchemy 知道有哪些数据表需要被创建
    from backend.research_agent.context import db_models  # noqa: F401

    #创建所有数据表
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        if async_database_url.startswith("mysql"):
            await connection.execute(text("ALTER TABLE assets MODIFY COLUMN content LONGTEXT NOT NULL"))
        # Existing databases get the new lineage columns; new tables above are
        # already created by ``create_all``.
        await connection.run_sync(upgrade_research_run_table)
