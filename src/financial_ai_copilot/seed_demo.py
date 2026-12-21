"""Load the four synthetic demo records of ``synthetic_data.py`` into PostgreSQL.

    uv run --no-sync --env-file .env python -m financial_ai_copilot.seed_demo

An explicit, idempotent action (insert or update, unchanged rows untouched) in one transaction.
It never runs on its own when the graph starts, and it never deletes anything.
"""

import sys

import psycopg

from financial_ai_copilot.postgres_repository import (
    DatabaseConfigError,
    conninfo_from_env,
    upsert_assignments,
)
from financial_ai_copilot.synthetic_data import demo_assignments


def seed(conn: psycopg.Connection) -> dict[str, int]:
    with conn.transaction():
        return upsert_assignments(conn, demo_assignments())


def main() -> int:
    try:
        with psycopg.connect(conninfo_from_env()) as conn:
            counts = seed(conn)
            assigned = conn.execute(
                "SELECT application_id, assigned_analyst_id FROM applications "
                "WHERE application_id = ANY(%s) ORDER BY application_id",
                ([record.application_id for record, _ in demo_assignments()],),
            ).fetchall()
    except DatabaseConfigError as exc:
        print(f"Configuración incompleta: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:
        print(f"No se pudo cargar los expedientes ({type(exc).__name__}).", file=sys.stderr)
        return 1
    print(
        f"Carga sintética: {counts['inserted']} insertados, {counts['updated']} actualizados, "
        f"{counts['unchanged']} sin cambios."
    )
    for application_id, analyst_id in assigned:
        print(f"  {application_id} -> {analyst_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
