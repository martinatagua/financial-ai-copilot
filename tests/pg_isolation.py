"""Isolation guard for the PostgreSQL integration tests.

The integration modules write to the database they are given (schema, demo rows, reserved test
rows). They must never write to the project's working database, so they accept only an explicit,
separate ``TEST_DATABASE_URL`` and never fall back to the ``POSTGRES_*`` settings of ``.env``.

Before the first write, ``verify_isolated_server`` checks the identity of the server: it must be
an independent cluster started with ``cluster_name=fac_isolated_test`` and a database whose name
contains ``test``. Any doubt is an explicit failure, never a skip and never a fallback.
"""

import os
from collections.abc import Mapping

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo

TEST_URL_VARIABLE = "TEST_DATABASE_URL"
SENTINEL_CLUSTER_NAME = "fac_isolated_test"
WORKING_PORT = "55432"  # the project's working database (compose.yaml default)
_LOCAL_HOSTS = {"", "localhost", "127.0.0.1", "::1"}
_WORKING_VARIABLES = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
)


class IsolationError(RuntimeError):
    """The target database is not provably the isolated test database."""


def _setting(parts: Mapping[str, str], key: str, default: str = "") -> str:
    return str(parts.get(key) or default)


def check_target(conninfo: str, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Static checks of the connection settings, before connecting. Returns the parsed settings."""
    env = os.environ if environ is None else environ
    try:
        parts = {k: str(v) for k, v in conninfo_to_dict(conninfo).items()}
    except psycopg.ProgrammingError as exc:
        raise IsolationError("TEST_DATABASE_URL is not a valid connection string") from exc
    name, host, port = _setting(parts, "dbname"), _setting(parts, "host"), _setting(parts, "port")
    if not name or "test" not in name.lower():
        raise IsolationError("the test database name must contain 'test'")
    if name == env.get("POSTGRES_DB"):
        raise IsolationError("the test database has the name of the working database")
    working_port = env.get("POSTGRES_PORT") or WORKING_PORT
    on_working_host = host in _LOCAL_HOSTS or host == env.get("POSTGRES_HOST")
    if on_working_host and (port or "5432") in {working_port, WORKING_PORT}:
        raise IsolationError("the test database is on the working database's host and port")
    if conninfo in {env.get("DATABASE_URL"), env.get("POSTGRES_URL")}:
        raise IsolationError("the working database URL cannot be used as the test URL")
    return parts


def verify_isolated_server(conninfo: str, environ: Mapping[str, str] | None = None) -> None:
    """Identity of the server, checked with read-only statements before anything is written."""
    parts = check_target(conninfo, environ)
    try:
        with psycopg.connect(conninfo, connect_timeout=5) as conn:
            cluster = conn.execute("SHOW cluster_name").fetchone()[0]
            database = conn.execute("SELECT current_database()").fetchone()[0]
    except psycopg.Error as exc:
        raise IsolationError(f"the test database is unreachable ({type(exc).__name__})") from exc
    if cluster != SENTINEL_CLUSTER_NAME:
        raise IsolationError("the server is not the isolated test cluster (wrong cluster_name)")
    if database != parts["dbname"]:
        raise IsolationError("connected to a different database than the one requested")


def isolated_environment(conninfo: str) -> dict[str, str]:
    """``POSTGRES_*`` settings equal to the test database, for the code under test that reads
    them (the demos and commands). Nothing is taken from the process environment."""
    parts = conninfo_to_dict(make_conninfo(conninfo))
    return {
        "POSTGRES_HOST": str(parts.get("host", "127.0.0.1")),
        "POSTGRES_PORT": str(parts.get("port", "5432")),
        "POSTGRES_DB": str(parts["dbname"]),
        "POSTGRES_USER": str(parts["user"]),
        "POSTGRES_PASSWORD": str(parts.get("password", "")),
    }


def clear_working_settings(monkeypatch, conninfo: str) -> None:
    """Replaces the process-level ``POSTGRES_*`` settings by the test database's for the test."""
    for name in _WORKING_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in isolated_environment(conninfo).items():
        monkeypatch.setenv(name, value)


# --- synthetic regulatory registers -----------------------------------------------------------

SYNTHETIC_SOURCE_PREFIX = "SRC-SYN-"
SYNTHETIC_PROVISION_PREFIX = "PRV-SYN-"


def assert_synthetic_snapshot(snapshot) -> None:
    """Only synthetic identifiers may be loaded into the test database."""
    if not all(s.source_id.startswith(SYNTHETIC_SOURCE_PREFIX) for s in snapshot.sources):
        raise IsolationError("a non-synthetic source is in the test registers")
    if not all(c.provision_id.startswith(SYNTHETIC_PROVISION_PREFIX) for c in snapshot.chunks):
        raise IsolationError("a non-synthetic provision is in the test registers")
