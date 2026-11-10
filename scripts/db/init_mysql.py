from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

import pymysql


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize MySQL for researchAgent2 backend.")
    parser.add_argument("--host", default=os.getenv("MYSQL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MYSQL_PORT", "3306")))
    parser.add_argument("--root-user", default=os.getenv("MYSQL_ROOT_USER", "root"))
    parser.add_argument("--root-password", default=os.getenv("MYSQL_ROOT_PASSWORD", "15211206"))
    parser.add_argument("--database", default=os.getenv("MYSQL_DATABASE", "agent_studio"))
    parser.add_argument("--user", default=os.getenv("MYSQL_USER", "root"))
    parser.add_argument("--password", default=os.getenv("MYSQL_PASSWORD", "15211206"))
    return parser.parse_args()


def quote_identifier(value: str) -> str:
    return "`" + value.replace("`", "``") + "`"


def main() -> int:
    args = parse_args()
    try:
        conn = pymysql.connect(
            host=args.host,
            port=args.port,
            user=args.root_user,
            password=args.root_password,
            charset="utf8mb4",
            autocommit=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to connect as MySQL admin: {exc}", file=sys.stderr)
        return 1

    database = quote_identifier(args.database)
    with conn.cursor() as cursor:
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS {database} "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        if args.user != args.root_user:
            for host in ("localhost", "127.0.0.1", "%"):
                cursor.execute(
                    f"CREATE USER IF NOT EXISTS %s@%s IDENTIFIED BY %s",
                    (args.user, host, args.password),
                )
                cursor.execute(f"GRANT ALL PRIVILEGES ON {database}.* TO %s@%s", (args.user, host))
            cursor.execute("FLUSH PRIVILEGES")
    conn.close()

    os.environ["MYSQL_HOST"] = args.host
    os.environ["MYSQL_PORT"] = str(args.port)
    os.environ["MYSQL_DATABASE"] = args.database
    os.environ["MYSQL_USER"] = args.user
    os.environ["MYSQL_PASSWORD"] = args.password

    from backend.api import bootstrap as _bootstrap
    from backend.research_agent.context.db import init_db

    asyncio.run(init_db())
    print(f"MySQL database '{args.database}' and tables are ready for user '{args.user}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

