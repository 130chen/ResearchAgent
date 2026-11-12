"""Migrate an existing database for the Agent Execution Trace / time-travel feature.

What it does (idempotent, safe to re-run):

1. ``create_all`` — creates ``agent_events``, ``agent_checkpoints`` on an older
   database and leaves untouched tables alone.
2. ``upgrade_research_run_table`` — adds the branch-lineage columns
   (``parent_run_id``, ``forked_from_event_id``, ``origin``,
   ``fork_instruction``) to an already-deployed ``research_runs`` table and
   backfills their defaults for pre-existing rows.

The application runs the same two steps on startup (``init_db``); this script
exists so the schema can be migrated deliberately, before deploying, and so the
applied columns can be inspected.

Connection settings come from the environment only — ``DATABASE_URL`` first,
otherwise the usual ``MYSQL_*`` variables.  No credentials are written to the
database, the trace, or this file's output.

Usage (from the repo root):

    .\\.venv\\Scripts\\python.exe scripts\\db\\migrate_agent_trace.py
    .\\.venv\\Scripts\\python.exe scripts\\db\\migrate_agent_trace.py --check
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Secrets never appear in output; only the DSN with its credentials masked is
# ever printed.
def mask_dsn(url: str) -> str:
    head, sep, tail = url.partition("://")
    if not sep:
        return url
    credentials, _, host = tail.partition("@")
    if not host:
        return url
    user = credentials.split(":", 1)[0]
    return f"{head}://{user}:***@{host}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Migrate the database for the agent trace / replay / fork feature."
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL", ""),
        help="SQLAlchemy URL. Defaults to $DATABASE_URL, else built from $MYSQL_*.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only report which columns/tables are missing; change nothing.",
    )
    return parser.parse_args()


async def migrate(*, check: bool) -> int:
    from backend.api import bootstrap as _bootstrap  # noqa: F401  loads .env + defaults
    from sqlalchemy import inspect

    from backend.research_agent.context.db import (
        RESEARCH_RUN_LINEAGE_COLUMNS,
        async_database_url,
        Base,
        engine,
        upgrade_research_run_table,
    )
    from backend.research_agent.context import db_models  # noqa: F401  registers tables

    trace_tables = {"agent_events", "agent_checkpoints"}

    print(f"database: {mask_dsn(async_database_url)}")

    if check:
        async with engine.connect() as connection:
            existing_tables = await connection.run_sync(
                lambda conn: set(inspect(conn).get_table_names())
            )
            existing_columns = await connection.run_sync(
                lambda conn: (
                    {column["name"] for column in inspect(conn).get_columns("research_runs")}
                    if "research_runs" in inspect(conn).get_table_names()
                    else set()
                )
            )
        await engine.dispose()

        missing_tables = sorted(trace_tables - existing_tables)
        missing_columns = [
            name for name, _mysql, _sqlite in RESEARCH_RUN_LINEAGE_COLUMNS
            if name not in existing_columns
        ]
        print(f"missing tables: {missing_tables or 'none'}")
        print(f"missing research_runs columns: {missing_columns or 'none'}")
        return 0 if not missing_tables and not missing_columns else 1

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        added = await connection.run_sync(upgrade_research_run_table)
    await engine.dispose()

    print("missing tables created (if any)")
    print(f"research_runs columns added: {added or 'none'}")
    return 0


def main() -> int:
    args = parse_args()
    if args.database_url:
        # Must be set before `db.py` is imported, because it reads settings once.
        os.environ["DATABASE_URL"] = args.database_url
    return asyncio.run(migrate(check=args.check))


if __name__ == "__main__":
    raise SystemExit(main())
