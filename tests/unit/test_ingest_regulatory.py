"""Ingestion of the synthetic registers, verified with test doubles (NO database is used).

``FakeConnection`` records every statement and answers the ingestion's queries from an in-memory
model of the two tables. It proves the logic of ``ingest`` and ``main`` (order, parameters,
idempotence, rollback, error handling). It does NOT prove the SQL itself, the schema constraints or
the transaction semantics of PostgreSQL: those are covered by the isolated-database integration
module ``tests/integration/test_postgres_regulatory_ingest.py`` (skipped without
``TEST_DATABASE_URL``).
"""

from contextlib import contextmanager

import psycopg
import pytest
from psycopg.types.json import Jsonb

from financial_ai_copilot import db_setup
from financial_ai_copilot import ingest_regulatory as ing
from financial_ai_copilot.grounding_policy import GroundingRegistryError
from financial_ai_copilot.postgres_repository import DatabaseConfigError
from financial_ai_copilot.regulatory_registry import (
    NOT_IN_CURRENT_REGISTER,
    RegisterContractError,
    load_registers,
)
from synthetic_support import REAL_WORLD

SNAPSHOT = load_registers()
SECRET = "do-not-leak-this-value"


class FakeCursor:
    def __init__(self, row=None, rowcount=0, rows=()):
        self._row, self.rowcount, self._rows = row, rowcount, rows

    def fetchone(self):
        return self._row

    def __iter__(self):
        return iter(self._rows)


class FakeConnection:
    """In-memory stand-in for a psycopg connection used by ``ingest`` and ``main``."""

    def __init__(self, stored_documents=None, stored_chunks=None, stale=(0, 0)):
        self.documents = dict(stored_documents or {})  # source_id -> content_sha256
        self.chunks = dict(stored_chunks or {})  # provision_id -> (content_sha256, eligible)
        self.stale = stale
        self.statements: list[tuple[str, object]] = []
        self.rolled_back = False
        self.committed = False
        self.eligible_override = None

    # context manager of ``psycopg.connect(...)``
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @contextmanager
    def transaction(self):
        """Nested transactions are savepoints: only the outermost one commits or rolls back."""
        self._depth = getattr(self, "_depth", 0) + 1
        try:
            yield self
        except BaseException:
            self.rolled_back = True
            raise
        else:
            if self._depth == 1:
                self.committed = True
        finally:
            self._depth -= 1

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        if sql == ing.UPSERT_DOCUMENT_SQL:
            return self._upsert(self.documents, params["source_id"], params["content_sha256"])
        if sql == ing.UPSERT_CHUNK_SQL:
            return self._upsert(
                self.chunks,
                params["provision_id"],
                (params["content_sha256"], params["grounding_eligible"]),
            )
        if sql == ing.MARK_STALE_CHUNKS_SQL:
            return FakeCursor(rowcount=self.stale[0])
        if sql == ing.MARK_STALE_DOCUMENTS_SQL:
            return FakeCursor(rowcount=self.stale[1])
        if sql.startswith("SELECT provision_id FROM chunks WHERE grounding_eligible"):
            ids = self.eligible_override
            if ids is None:
                ids = sorted(pid for pid, (_, eligible) in self.chunks.items() if eligible)
            return FakeCursor(rows=[(i,) for i in ids])
        if sql.startswith("SELECT (SELECT count(*) FROM documents)"):
            eligible = sum(1 for _, e in self.chunks.values() if e)
            return FakeCursor(row=(len(self.documents), len(self.chunks), eligible, 0))
        return FakeCursor()  # the schema script

    @staticmethod
    def _upsert(table, key, value):
        if key in table and table[key] == value:
            return FakeCursor(row=None)  # unchanged: the WHERE clause matches nothing
        inserted = key not in table
        table[key] = value
        return FakeCursor(row=(inserted,))


# ------------------------------------------------------------------ ingest()
def test_the_first_ingest_inserts_every_source_and_provision_in_one_transaction():
    conn = FakeConnection()
    result = ing.ingest(conn, SNAPSHOT)
    assert result["documents"] == {"inserted": 5, "updated": 0, "unchanged": 0}
    assert result["chunks"] == {"inserted": 23, "updated": 0, "unchanged": 0}
    assert result["stored_eligible"] == 14
    assert conn.committed and not conn.rolled_back


def test_the_schema_is_applied_before_any_write_and_documents_precede_chunks():
    conn = FakeConnection()
    ing.ingest(conn, SNAPSHOT)
    kinds = []
    for sql, _ in conn.statements:
        kind = (
            "document"
            if sql == ing.UPSERT_DOCUMENT_SQL
            else "chunk"
            if sql == ing.UPSERT_CHUNK_SQL
            else "schema"
            if sql == db_setup.schema_sql()
            else "other"
        )
        if not kinds or kinds[-1] != kind:
            kinds.append(kind)
    assert kinds[:3] == ["schema", "document", "chunk"]


def test_a_second_ingest_is_idempotent_and_inserts_no_duplicates():
    conn = FakeConnection()
    ing.ingest(conn, SNAPSHOT)
    again = ing.ingest(conn, SNAPSHOT)
    assert again["documents"] == {"inserted": 0, "updated": 0, "unchanged": 5}
    assert again["chunks"] == {"inserted": 0, "updated": 0, "unchanged": 23}
    assert len(conn.documents) == 5 and len(conn.chunks) == 23


def test_a_changed_row_is_updated_not_duplicated():
    conn = FakeConnection()
    ing.ingest(conn, SNAPSHOT)
    conn.chunks["PRV-SYN-E01"] = ("stale-hash", True)
    result = ing.ingest(conn, SNAPSHOT)
    assert result["chunks"] == {"inserted": 0, "updated": 1, "unchanged": 22}


def test_every_statement_is_parameterised_and_no_value_is_interpolated():
    conn = FakeConnection()
    ing.ingest(conn, SNAPSHOT)
    constants = {
        ing.UPSERT_DOCUMENT_SQL,
        ing.UPSERT_CHUNK_SQL,
        ing.MARK_STALE_CHUNKS_SQL,
        ing.MARK_STALE_DOCUMENTS_SQL,
        db_setup.schema_sql(),
    }
    for sql, params in conn.statements:
        if sql in constants:
            continue
        assert params is None and sql.startswith("SELECT provision_id FROM chunks"), sql
    joined = " ".join(sql for sql, _ in conn.statements if sql not in constants)
    assert "SRC-SYN" not in joined and "PRV-SYN" not in joined


def test_the_parameters_carry_only_synthetic_identifiers_and_invalid_urls():
    conn = FakeConnection()
    ing.ingest(conn, SNAPSHOT)
    docs = [p for sql, p in conn.statements if sql == ing.UPSERT_DOCUMENT_SQL]
    chunks = [p for sql, p in conn.statements if sql == ing.UPSERT_CHUNK_SQL]
    assert [d["source_id"] for d in docs] == sorted(
        {d["source_id"] for d in docs},
        key=lambda s: [x.source_id for x in SNAPSHOT.sources].index(s),
    )
    assert all(d["source_id"].startswith("SRC-SYN-") for d in docs)
    assert all(c["provision_id"].startswith("PRV-SYN-") for c in chunks)
    assert all(c["chunk_id"] == f"CHK-{c['provision_id']}" for c in chunks)
    assert all(c["content_type"] == "registry_summary" for c in chunks)
    assert len({c["provision_id"] for c in chunks}) == len(chunks) == 23
    urls = [d["url_primary"] for d in docs] + [c["evidence_url"] for c in chunks]
    assert all(u is None or u.startswith("https://example.invalid/") for u in urls)
    assert isinstance(docs[0]["register_row"], Jsonb) and isinstance(
        chunks[0]["register_row"], Jsonb
    )
    assert all(len(c["content_sha256"]) == 64 for c in chunks)


def test_eligibility_stored_matches_the_registry_decision_per_provision():
    conn = FakeConnection()
    ing.ingest(conn, SNAPSHOT)
    stored = {pid for pid, (_, eligible) in conn.chunks.items() if eligible}
    assert stored == {c.provision_id for c in SNAPSHOT.chunks if c.grounding_eligible}
    assert "PRV-SYN-X01" not in stored and "PRV-SYN-TMP-03" not in stored


def test_rows_absent_from_the_register_are_marked_not_deleted():
    conn = FakeConnection(stale=(2, 1))
    result = ing.ingest(conn, SNAPSHOT)
    assert (result["stale_chunks_marked"], result["stale_documents_marked"]) == (2, 1)
    marks = [p for sql, p in conn.statements if sql == ing.MARK_STALE_CHUNKS_SQL]
    assert marks[0]["reason"] == NOT_IN_CURRENT_REGISTER
    assert set(marks[0]["provision_ids"]) == {c.provision_id for c in SNAPSHOT.chunks}
    assert not any("DELETE" in sql.upper() for sql, _ in conn.statements)


def test_an_eligibility_mismatch_rolls_the_whole_transaction_back():
    conn = FakeConnection()
    conn.eligible_override = ["PRV-SYN-E01"]  # the database disagrees with the registers
    with pytest.raises(RuntimeError, match="rolled back"):
        ing.ingest(conn, SNAPSHOT)
    assert conn.rolled_back and not conn.committed


def test_a_failure_while_writing_rolls_back():
    conn = FakeConnection()
    original = conn.execute

    def failing(sql, params=None):
        if sql == ing.UPSERT_CHUNK_SQL:
            raise psycopg.OperationalError(SECRET)
        return original(sql, params)

    conn.execute = failing
    with pytest.raises(psycopg.OperationalError):
        ing.ingest(conn, SNAPSHOT)
    assert conn.rolled_back


# ------------------------------------------------------------------ main()
@pytest.fixture
def no_connect(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("main must not connect to a database in this test")

    monkeypatch.setattr(ing.psycopg, "connect", refuse)


def test_main_stops_before_connecting_when_a_register_breaks_the_contract(
    monkeypatch, capsys, no_connect
):
    def broken():
        raise RegisterContractError("provision register: invalid provision_id")

    monkeypatch.setattr(ing, "load_registers", broken)
    assert ing.main() == 1
    err = capsys.readouterr().err
    assert "No se escribió nada" in err and "invalid provision_id" in err


def test_main_stops_before_connecting_when_the_suitability_register_is_unusable(
    monkeypatch, capsys, no_connect
):
    def missing():
        raise GroundingRegistryError("grounding register not readable (FileNotFoundError)")

    monkeypatch.setattr(ing, "default_classification", missing)
    assert ing.main() == 1
    assert "No se escribió nada" in capsys.readouterr().err


def test_main_rejects_an_inconsistent_suitability_register(monkeypatch, capsys, no_connect):
    from financial_ai_copilot.grounding_policy import default_classification

    classification = dict(default_classification())
    classification["PRV-SYN-E99"] = classification["PRV-SYN-E01"]
    monkeypatch.setattr(ing, "default_classification", lambda: classification)
    assert ing.main() == 1
    assert "not in the provision register" in capsys.readouterr().err


def test_main_reports_incomplete_database_configuration(monkeypatch, capsys, no_connect):
    def incomplete():
        raise DatabaseConfigError("POSTGRES_PASSWORD is not set")

    monkeypatch.setattr(ing, "conninfo_from_env", incomplete)
    assert ing.main() == 1
    assert "Configuración incompleta" in capsys.readouterr().err


def test_main_does_not_reveal_connection_details_when_the_database_fails(monkeypatch, capsys):
    monkeypatch.setattr(ing, "conninfo_from_env", lambda: f"host=h password={SECRET}")

    def failing(conninfo):
        raise psycopg.OperationalError(f"could not connect: {conninfo}")

    monkeypatch.setattr(ing.psycopg, "connect", failing)
    assert ing.main() == 2
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert "OperationalError" in captured.err


def test_main_ingests_the_synthetic_corpus_and_prints_a_synthetic_report(monkeypatch, capsys):
    conn = FakeConnection()
    seen = {}

    def connect(conninfo):
        seen["conninfo"] = conninfo
        return conn

    monkeypatch.setattr(ing, "conninfo_from_env", lambda: f"password={SECRET}")
    monkeypatch.setattr(ing.psycopg, "connect", connect)
    assert ing.main() == 0
    out = capsys.readouterr().out
    assert "SINTÉTICO" in out
    assert "documents: 5 insertadas" in out and "chunks: 23 insertadas" in out
    assert "14 habilitadas" in out and "14 elegibles" in out
    assert SECRET not in out
    assert "docs/regulatory/" not in out and not REAL_WORLD.search(out)
