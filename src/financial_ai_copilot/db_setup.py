"""Create the ``applications`` table from the versioned, idempotent ``schema.sql``.

    uv run --no-sync --env-file .env python -m financial_ai_copilot.db_setup

It only creates what is missing: it never drops, truncates or deletes anything.
"""

import sys
from importlib import resources

import psycopg

from financial_ai_copilot.postgres_repository import DatabaseConfigError, conninfo_from_env

SCHEMA_RESOURCE = "schema.sql"


def schema_sql() -> str:
    return resources.files("financial_ai_copilot").joinpath(SCHEMA_RESOURCE).read_text("utf-8")


def apply_schema(conn: psycopg.Connection) -> None:
    """Run the schema script in one transaction (a script without parameters)."""
    with conn.transaction():
        conn.execute(schema_sql())


def main() -> int:
    try:
        conninfo = conninfo_from_env()
        with psycopg.connect(conninfo) as conn:
            apply_schema(conn)
            columns = [
                row[0]
                for row in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() AND table_name = %s "
                    "ORDER BY ordinal_position",
                    ("applications",),
                )
            ]
            rows = conn.execute("SELECT count(*) FROM applications").fetchone()[0]
            version = conn.info.server_version
    except DatabaseConfigError as exc:
        print(f"Configuración incompleta: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:
        print(f"No se pudo aplicar el esquema ({type(exc).__name__}).", file=sys.stderr)
        return 1
    print(f"PostgreSQL {version // 10000}.{version % 10000}: esquema aplicado.")
    print(f"Tabla applications: columnas {columns}; filas actuales: {rows}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
