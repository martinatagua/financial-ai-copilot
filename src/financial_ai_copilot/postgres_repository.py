"""PostgreSQL storage of synthetic application records and their analyst assignments.

``PostgresApplicationRepository`` fulfils the same contract as ``InMemoryApplicationRepository``
(``ApplicationRepository``): ``get_assigned`` returns the record only when it exists and is
assigned to the given analyst, and ``None`` otherwise, so missing and unassigned records stay
indistinguishable. Authorization is not re-implemented elsewhere: the tools call this method.

Infrastructure failures raise ``RepositoryUnavailableError`` and corrupt stored data raises
``RepositoryDataError``. Neither is ever turned into ``None`` (which would read as
``NOT_FOUND_OR_DENIED``) and there is no fallback to another store. Error messages carry only the
exception class name: no SQL, connection settings or credentials.

Every query is parameterised. Connection settings come from the environment of the server
process; the graph and the simulated model never see them.
"""

import json
import os
from collections.abc import Callable, Iterable, Mapping
from decimal import Decimal
from functools import partial
from typing import Any

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb, set_json_loads
from pydantic import ValidationError

from financial_ai_copilot.domain.models import ApplicationRecord

REQUIRED_ENV_VARS = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
)
CONNECT_TIMEOUT_SECONDS = 5

SELECT_ASSIGNED_SQL = (
    "SELECT record_data FROM applications "
    "WHERE application_id = %(application_id)s AND assigned_analyst_id = %(analyst_id)s"
)

UPSERT_SQL = """
INSERT INTO applications AS current (application_id, assigned_analyst_id, record_data)
VALUES (%(application_id)s, %(analyst_id)s, %(record_data)s)
ON CONFLICT (application_id) DO UPDATE
SET assigned_analyst_id = EXCLUDED.assigned_analyst_id,
    record_data = EXCLUDED.record_data,
    updated_at = now()
WHERE current.assigned_analyst_id IS DISTINCT FROM EXCLUDED.assigned_analyst_id
   OR current.record_data IS DISTINCT FROM EXCLUDED.record_data
RETURNING (xmax = 0) AS inserted
"""

# JSON numbers, if any were ever stored, are read as Decimal, never as float.
_decimal_json_loads = partial(json.loads, parse_float=Decimal)


class DatabaseConfigError(RuntimeError):
    """Connection settings are missing. Names the variables, never their values."""


class ApplicationRepositoryError(RuntimeError):
    """Base of the repository failures. Never means 'not found'."""


class RepositoryUnavailableError(ApplicationRepositoryError):
    """PostgreSQL could not be reached or the query failed."""


class RepositoryDataError(ApplicationRepositoryError):
    """A stored record does not validate as ``ApplicationRecord``."""


def conninfo_from_env(environ: Mapping[str, str] | None = None) -> str:
    """libpq connection string built from ``POSTGRES_*`` variables (see ``.env.example``)."""
    env = os.environ if environ is None else environ
    missing = [name for name in REQUIRED_ENV_VARS if not env.get(name, "").strip()]
    if missing:
        raise DatabaseConfigError(
            f"missing database settings: {', '.join(missing)} (see .env.example)"
        )
    return make_conninfo(
        host=env["POSTGRES_HOST"],
        port=env["POSTGRES_PORT"],
        dbname=env["POSTGRES_DB"],
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
        application_name="financial-ai-copilot",
    )


def configure_connection(conn: Any) -> None:
    set_json_loads(_decimal_json_loads, conn)


def _unavailable(exc: BaseException) -> RepositoryUnavailableError:
    return RepositoryUnavailableError(f"application repository unavailable ({type(exc).__name__})")


class PostgresApplicationRepository:
    """Read side used by the tools. One short read-only transaction per lookup."""

    def __init__(self, conninfo: str, *, connect: Callable[..., Any] = psycopg.connect) -> None:
        self._conninfo = conninfo
        self._connect = connect

    def get_assigned(self, application_id: str, analyst_id: str) -> ApplicationRecord | None:
        """The record only if it exists and is assigned to ``analyst_id``; otherwise ``None``."""
        params = {"application_id": application_id, "analyst_id": analyst_id}
        try:
            with self._connect(self._conninfo) as conn:
                configure_connection(conn)
                conn.read_only = True
                row = conn.execute(SELECT_ASSIGNED_SQL, params).fetchone()
        except psycopg.Error as exc:
            raise _unavailable(exc) from None
        if row is None:
            return None
        try:
            return ApplicationRecord.model_validate(row[0])
        except ValidationError:
            raise RepositoryDataError("stored application record failed validation") from None


def upsert_assignments(
    conn: Any, assignments: Iterable[tuple[ApplicationRecord, str]]
) -> dict[str, int]:
    """Insert or update records with their analyst, inside the caller's transaction.

    Unchanged rows are not touched (``updated_at`` is kept), so repeated loads are idempotent.
    Every record is checked before anything is written.
    """
    rows = []
    for record, analyst_id in assignments:
        if not isinstance(record, ApplicationRecord):
            raise TypeError("only validated ApplicationRecord instances can be stored")
        if not isinstance(analyst_id, str) or not analyst_id.strip():
            raise ValueError(f"{record.application_id}: assigned analyst_id must be non-empty")
        payload = record.model_dump(mode="json")
        if ApplicationRecord.model_validate(payload) != record:
            raise ValueError(f"{record.application_id}: record does not survive serialisation")
        rows.append(
            {
                "application_id": record.application_id,
                "analyst_id": analyst_id,
                "record_data": Jsonb(payload),
            }
        )
    if len({row["application_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate application_id in the load")

    counts = {"inserted": 0, "updated": 0, "unchanged": 0}
    for row in rows:
        result = conn.execute(UPSERT_SQL, row).fetchone()
        if result is None:
            counts["unchanged"] += 1
        elif result[0]:
            counts["inserted"] += 1
        else:
            counts["updated"] += 1
    return counts
