"""
Create the broker's tool catalogue table: python -m mcp_broker.init_db

Runs scripts/init_db.sql, which changes nothing when the table already exists.
"""

from __future__ import annotations

import os

import psycopg

from mcp_broker.db import PROJECT_ROOT


def main() -> None:
    sql = (PROJECT_ROOT / "scripts" / "init_db.sql").read_text(encoding="utf-8")
    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10) as conn:
        conn.execute(sql)
    print("Tool catalogue table is ready.")


if __name__ == "__main__":
    main()
