"""Helpers of the PostgreSQL regulatory integration tests (ISOLATED test database only).

Nothing here connects anywhere by itself: every function takes the connection string of the
isolated test database (``TEST_DATABASE_URL``, verified by ``pg_isolation.verify_isolated_server``
in each module's fixture). Only the SYNTHETIC corpus is ever loaded: ``ingest_snapshot`` refuses a
snapshot with a foreign identifier.

Function names do not start with ``test_`` so that importing them never creates a test.
"""

import dataclasses
import os
from pathlib import Path

import psycopg

from financial_ai_copilot.agent import build_agent_graph
from financial_ai_copilot.ingest_regulatory import ingest
from financial_ai_copilot.regulatory_registry import RegisterSnapshot, load_registers
from financial_ai_copilot.regulatory_retrieval import PostgresRegulatoryRetriever
from financial_ai_copilot.synthetic_data import build_demo_repository
from financial_ai_copilot.tools import CreditTools
from pg_isolation import TEST_URL_VARIABLE, assert_synthetic_snapshot
from synthetic_support import variant_registers

TEMPORAL_ID = "PRV-SYN-TMP-01"


def database_url() -> str | None:
    """The isolated database's connection string, or ``None`` (the module then skips)."""
    return os.environ.get(TEST_URL_VARIABLE) or None


def canonical_snapshot() -> RegisterSnapshot:
    return load_registers()


def variant_snapshot(tmp_path: Path, edits: dict[str, dict[str, str]]) -> RegisterSnapshot:
    """The canonical registers with some provision fields edited, loaded through the real
    contract (so an edit that breaks the contract raises ``RegisterContractError``)."""
    source_copy, provision_copy = variant_registers(tmp_path, provision_edits=edits)
    return load_registers(source_copy, provision_copy)


def without_provisions(snapshot: RegisterSnapshot, *provision_ids: str) -> RegisterSnapshot:
    return dataclasses.replace(
        snapshot, chunks=tuple(c for c in snapshot.chunks if c.provision_id not in provision_ids)
    )


def wipe_regulatory(conninfo: str) -> None:
    """Empties ``chunks`` and ``documents`` of the isolated database (never ``applications``)."""
    with psycopg.connect(conninfo) as conn, conn.transaction():
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM documents")


def ingest_snapshot(conninfo: str, snapshot: RegisterSnapshot) -> dict:
    assert_synthetic_snapshot(snapshot)
    with psycopg.connect(conninfo) as conn:
        return ingest(conn, snapshot)


def reset_to(conninfo: str, snapshot: RegisterSnapshot) -> dict:
    """Wipe the regulatory tables and load ``snapshot`` (a known state for the next test)."""
    wipe_regulatory(conninfo)
    return ingest_snapshot(conninfo, snapshot)


def table_fingerprint(conninfo: str) -> dict[str, str]:
    """An MD5 of the full text of every row of both tables, in a stable order."""
    queries = {
        "chunks": "SELECT md5(coalesce(string_agg(t::text, '|' ORDER BY t.provision_id), '')) "
        "FROM chunks AS t",
        "documents": "SELECT md5(coalesce(string_agg(t::text, '|' ORDER BY t.source_id), '')) "
        "FROM documents AS t",
    }
    with psycopg.connect(conninfo) as conn:
        return {name: conn.execute(sql).fetchone()[0] for name, sql in queries.items()}


def row_versions(conninfo: str) -> dict[str, tuple[str, object]]:
    """``provision_id -> (xmin, updated_at)``: any write to a row changes its tuple version."""
    with psycopg.connect(conninfo) as conn:
        rows = conn.execute(
            "SELECT provision_id, xmin::text, updated_at FROM chunks ORDER BY provision_id"
        ).fetchall()
    return {pid: (xmin, updated) for pid, xmin, updated in rows}


def counts(conninfo: str) -> dict[str, int]:
    with psycopg.connect(conninfo) as conn:
        documents, chunks, eligible = conn.execute(
            "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks), "
            "(SELECT count(*) FROM chunks WHERE grounding_eligible)"
        ).fetchone()
    return {"documents": documents, "chunks": chunks, "eligible": eligible}


def eligible_ids(conninfo: str) -> set[str]:
    with psycopg.connect(conninfo) as conn:
        return {
            row[0]
            for row in conn.execute("SELECT provision_id FROM chunks WHERE grounding_eligible")
        }


class SpyRetriever(PostgresRegulatoryRetriever):
    """The real PostgreSQL retriever that records which of its two entry points was used."""

    def __init__(self, conninfo: str) -> None:
        super().__init__(conninfo)
        self.searches: list[str] = []
        self.lookups: list[str] = []

    def search(self, query):
        self.searches.append(query)
        return super().search(query)

    def get_by_provision_id(self, provision_id):
        self.lookups.append(provision_id)
        return super().get_by_provision_id(provision_id)


def graph_over(retriever, **kwargs):
    """The real graph with the real retriever; the application tools use the in-memory demo
    repository (the regulatory routes never call a tool)."""
    return build_agent_graph(CreditTools(build_demo_repository()), retriever=retriever, **kwargs)
