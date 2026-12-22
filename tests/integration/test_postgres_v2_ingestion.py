"""V2 ingestion on a real, ISOLATED PostgreSQL 17. SYNTHETIC documents only.

Each test starts without the ``v2_ingestion`` schema, which is the only thing these tests drop,
and only after the server has proved to be the isolated test cluster. The pgvector tests are
skipped where the server does not have the extension installed (the plain postgres image).
"""

import dataclasses
import uuid

import psycopg
import pytest
from psycopg.rows import dict_row

import pg_regulatory_support as support
from financial_ai_copilot.ingestion import __main__ as cli
from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion import store
from financial_ai_copilot.ingestion.model import content_sha256
from financial_ai_copilot.ingestion.pdf_models import model_record
from pg_isolation import clear_working_settings, verify_isolated_server
from v2_ingestion_support import (
    copy_root,
    edit_entry,
    edit_source,
    load,
    pdf_entry,
    pdf_models_available,
)
from v2_pdf_fixture import build_pdf, build_scanned_pdf

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

CATALOG = catalogue.load_catalog()
VIS = "SYN-VIS-0003/1.0"
ELEMENTS, TABLES, CELLS = 430, 16, 329


def _connect() -> psycopg.Connection:
    return psycopg.connect(CONNINFO, autocommit=True)


def _drop_schema() -> None:
    with _connect() as conn:
        conn.execute("DROP SCHEMA IF EXISTS v2_ingestion CASCADE")


@pytest.fixture(scope="module", autouse=True)
def database():
    verify_isolated_server(CONNINFO)  # before any write, and before any drop
    yield
    _drop_schema()


@pytest.fixture(autouse=True)
def clean_schema(database):
    _drop_schema()


@pytest.fixture
def conn():
    with _connect() as connection:
        yield connection


def _one(conn, query: str, *params):
    return conn.execute(query, params).fetchone()[0]


def _totals(conn) -> tuple[int, int, int, int]:
    return conn.execute(
        "SELECT (SELECT count(*) FROM v2_ingestion.documents), count(*), "
        "count(*) FILTER (WHERE element_type = 'TABLE'), "
        "count(*) FILTER (WHERE element_type = 'CELL') FROM v2_ingestion.elements"
    ).fetchone()


def _outcomes(report) -> dict[str, tuple[str, str | None]]:
    return {r.document: (r.outcome, r.reason) for r in report.results}


def _public_tables(conn) -> list[str]:
    query = "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1"
    return [row[0] for row in conn.execute(query)]


def test_the_server_is_postgresql_17(conn):
    assert conn.info.server_version // 10000 == 17


def test_the_first_ingestion_stores_the_eight_documents(conn):
    before = _public_tables(conn)

    report = store.ingest(conn, CATALOG)

    assert report.status == "SUCCEEDED"
    assert [report.count(o) for o in ("PROCESSED", "SKIPPED", "REJECTED")] == [8, 0, 0]
    assert _totals(conn) == (8, ELEMENTS, TABLES, CELLS)
    assert _public_tables(conn) == before  # nothing outside its schema: V1 is untouched
    run = conn.execute(
        "SELECT status, documents_processed, elements_extracted, input_hashes, docling_version, "
        "finished_at >= started_at FROM v2_ingestion.ingestion_runs"
    ).fetchone()
    assert run[:3] == ("SUCCEEDED", 8, ELEMENTS) and run[5] is True
    assert run[3] == {e.key: e.source_sha256 for e in CATALOG.documents}
    assert run[4].startswith("2.")


def test_a_second_ingestion_changes_nothing(conn):
    store.ingest(conn, CATALOG)
    query = "SELECT element_id, sequence_no, text, ctid::text FROM v2_ingestion.elements ORDER BY 1"
    before = conn.execute(query).fetchall()

    report = store.ingest(conn, CATALOG)

    assert report.status == "SUCCEEDED"
    assert {r.outcome for r in report.results} == {"SKIPPED"}
    assert conn.execute(query).fetchall() == before  # same rows, not even rewritten
    assert _totals(conn) == (8, ELEMENTS, TABLES, CELLS)
    assert _one(conn, "SELECT count(*) FROM v2_ingestion.ingestion_runs") == 2
    found = store.verify(conn, CATALOG)
    assert found.integrity == [] and found.complete


def test_elements_inherit_the_classification_and_no_analyst_is_stored(conn):
    store.ingest(conn, CATALOG)
    rows = conn.execute(
        "SELECT document_id, document_version, document_scope, application_id, trust_level, "
        "count(*) FROM v2_ingestion.elements GROUP BY 1, 2, 3, 4, 5"
    ).fetchall()
    assert {(f"{r[0]}/{r[1]}", r[2], r[3], r[4]) for r in rows} == {
        (e.key, e.document_scope, e.application_id, e.trust_level) for e in CATALOG.documents
    }
    assert (
        _one(
            conn,
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_schema = 'v2_ingestion' AND column_name LIKE '%%analyst%%'",
        )
        == 0
    )
    assert (
        _one(
            conn,
            "SELECT count(*) FROM v2_ingestion.elements WHERE page_no IS NOT NULL",
        )
        == 0
    )


def test_the_provenance_of_a_value_can_be_queried(conn):
    store.ingest(conn, CATALOG)
    row = conn.execute(
        "SELECT text, section_id, row_idx, col_idx, unit, page_no, source_line_start > 0, "
        "provenance ->> 'column_header' FROM v2_ingestion.elements "
        "WHERE document_id = 'SYN-ESF-0003' AND table_id = 'S2.T1' "
        "AND row_id = 'efectivo' AND column_id = '2026-11-30'"
    ).fetchone()
    assert row == ("96.5", "S2", 1, 2, "PEN_THOUSANDS", None, True, "30/11/2026")


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE v2_ingestion.elements SET trust_level = 'TRUSTED' WHERE document_id LIKE '%VIS%'",
        "UPDATE v2_ingestion.elements SET application_id = 'SYN-APP-0004'",
        "UPDATE v2_ingestion.documents SET trust_level = 'TRUSTED' WHERE document_id LIKE '%VIS%'",
        "UPDATE v2_ingestion.documents SET application_id = NULL",
        "UPDATE v2_ingestion.documents SET origin = 'EXTERNAL_PROVIDER'",
        "UPDATE v2_ingestion.elements SET parent_element_id = 'none' WHERE element_type = 'CELL'",
        "UPDATE v2_ingestion.elements SET row_idx = 99 WHERE element_type = 'CELL'",
        "DELETE FROM v2_ingestion.documents",
        "INSERT INTO v2_ingestion.elements SELECT * FROM v2_ingestion.elements LIMIT 1",
    ],
)
def test_the_database_refuses_inconsistent_rows(conn, statement):
    store.ingest(conn, CATALOG)
    with pytest.raises((psycopg.errors.IntegrityError, psycopg.errors.ProgrammingError)):
        conn.execute(statement)


def test_a_modified_source_needs_a_new_version(conn, tmp_path):
    root = copy_root(tmp_path)
    store.ingest(conn, load(root), root)
    edit_source(root, VIS, "| 14 |", "| 15 |")  # the catalogue now pins the new content

    report = store.ingest(conn, load(root), root)

    assert _outcomes(report)[VIS] == ("REJECTED", "SOURCE_CHANGED_WITHOUT_NEW_VERSION")
    assert report.status == "PARTIAL" and report.count("SKIPPED") == 7
    workers = (
        "SELECT text FROM v2_ingestion.elements WHERE document_id = 'SYN-VIS-0003' "
        "AND row_id = 'trabajadores' AND column_id = 'observado' ORDER BY document_version"
    )
    assert [r[0] for r in conn.execute(workers)] == ["14"]
    assert any("SOURCE_CHANGED" in p for p in store.verify(conn, load(root), root).hashes)


def test_a_new_version_is_added_without_replacing_the_previous_one(conn, tmp_path):
    root = copy_root(tmp_path)
    store.ingest(conn, load(root), root)
    edit_source(root, VIS, "| 14 |", "| 15 |", pin=False)
    edit_source(root, VIS, 'version: "1.0"', 'version: "1.1"')
    edit_entry(root, VIS, document_version="1.1")

    report = store.ingest(conn, load(root), root)

    assert _outcomes(report)["SYN-VIS-0003/1.1"][0] == "PROCESSED"
    versions = conn.execute(
        "SELECT document_version, element_count FROM v2_ingestion.documents "
        "WHERE document_id = 'SYN-VIS-0003' ORDER BY 1"
    ).fetchall()
    assert versions == [("1.0", 20), ("1.1", 20)]
    # The catalogue of this test dropped 1.0, so verify can no longer check it and says so.
    found = store.verify(conn, load(root), root)
    assert found.hashes == []
    assert found.structural == [
        "SYN-VIS-0003/1.0: stored but not in the catalogue, so its source cannot be verified"
    ]


def test_a_source_changed_without_touching_the_catalogue_is_rejected(conn, tmp_path):
    root = copy_root(tmp_path)
    edit_source(root, VIS, "| 14 |", "| 15 |", pin=False)

    report = store.ingest(conn, load(root), root)

    outcome, reason = _outcomes(report)[VIS]
    assert outcome == "REJECTED" and "SHA-256" in reason
    assert _totals(conn)[0] == 7  # nothing of the rejected document


def test_a_reclassification_under_the_same_version_is_rejected(conn, tmp_path):
    root = copy_root(tmp_path)
    store.ingest(conn, load(root), root)
    edit_entry(root, VIS, trust_level="TRUSTED", origin="INTERNAL_CREDIT_FILE")

    report = store.ingest(conn, load(root), root)

    outcome, reason = _outcomes(report)[VIS]
    assert outcome == "REJECTED" and "trust_level" in reason and "origin" in reason
    assert (
        _one(
            conn,
            "SELECT trust_level FROM v2_ingestion.documents WHERE document_id = 'SYN-VIS-0003'",
        )
        == "UNTRUSTED"
    )


def test_a_failure_in_the_middle_of_a_document_leaves_nothing_of_it(conn, monkeypatch):
    real = store.convert

    def broken(entry, data):
        extraction = real(entry, data)
        if entry.key == VIS:  # the last elements of the document violate a constraint
            last = extraction.elements[-1]
            extraction.elements.append(dataclasses.replace(last, element_id="x", sequence_no=1))
        return extraction

    monkeypatch.setattr(store, "convert", broken)

    report = store.ingest(conn, CATALOG)

    assert _outcomes(report)[VIS] == ("FAILED", "ERROR: UniqueViolation")
    assert _totals(conn) == (7, ELEMENTS - 20, TABLES - 1, CELLS - 8)
    assert report.status == "PARTIAL"
    errors = _one(conn, "SELECT errors FROM v2_ingestion.ingestion_runs")
    assert [e["document"] for e in errors] == [VIS]

    monkeypatch.setattr(store, "convert", real)
    assert store.ingest(conn, CATALOG).count("PROCESSED") == 1  # it can be completed later


def test_a_failed_export_stores_nothing_of_the_document(conn):
    def export(extraction):
        if extraction.entry.key == VIS:
            raise OSError("disk full")

    report = store.ingest(conn, CATALOG, on_extraction=export)

    assert _outcomes(report)[VIS] == ("FAILED", "ERROR: OSError")
    assert _totals(conn) == (7, ELEMENTS - 20, TABLES - 1, CELLS - 8)


def test_a_parser_upgrade_that_extracts_the_same_is_not_a_change(conn, monkeypatch):
    store.ingest(conn, CATALOG)
    real = store.convert

    def upgraded(entry, data):
        extraction = real(entry, data)
        for element in extraction.elements:
            element.provenance["parser"] = "docling-slim 99.0"
        return extraction

    monkeypatch.setattr(store, "convert", upgraded)

    assert store.ingest(conn, CATALOG).count("SKIPPED") == 8
    assert store.verify(conn, CATALOG).integrity == []


def test_verify_detects_a_stored_element_that_was_altered(conn):
    store.ingest(conn, CATALOG)
    conn.execute(
        "UPDATE v2_ingestion.elements SET text = 'aprobado' "
        "WHERE element_id = 'SYN-EXP-0003/1.0/S7/P1'"
    )
    assert store.verify(conn, CATALOG).integrity == [
        "SYN-EXP-0003/1.0: STORED_ELEMENTS_DO_NOT_MATCH_THEIR_HASH"
    ]
    report = store.ingest(conn, CATALOG)
    assert _outcomes(report)["SYN-EXP-0003/1.0"][0] == "REJECTED"  # never silently repaired


def test_verify_and_report_on_a_database_without_the_schema_write_nothing(conn):
    assert len(store.verify(conn, CATALOG).structural) == 8 and store.summary(conn) == []
    assert _one(conn, "SELECT to_regnamespace('v2_ingestion') IS NULL")


def test_verify_reports_what_is_not_ingested(conn):
    store.apply_migrations(conn)
    assert len(store.verify(conn, CATALOG).structural) == 8


def test_only_one_ingestion_runs_at_a_time(conn):
    store.apply_migrations(conn)
    with _connect() as other:
        other.execute(f"SELECT pg_advisory_lock({store.LOCK_KEY})")
        with pytest.raises(store.StoreError, match="another ingestion"):
            store.ingest(conn, CATALOG)
    assert _totals(conn)[0] == 0


def test_migrations_are_recorded_and_applied_once(conn):
    first = store.apply_migrations(conn)
    second = store.apply_migrations(conn)
    assert first["001_v2_ingestion"] == "APPLIED"
    assert second["001_v2_ingestion"] == "ALREADY_APPLIED"
    conn.execute("UPDATE v2_ingestion.schema_migrations SET sha256 = repeat('0', 64)")
    with pytest.raises(store.StoreError, match="changed after being applied"):
        store.apply_migrations(conn)


def test_without_pgvector_the_ingestion_works_and_says_it_is_blocked(conn, monkeypatch):
    monkeypatch.setattr(store, "_extension_available", lambda *_: False)
    report = store.ingest(conn, CATALOG)
    assert report.migrations["002_pgvector"] == "BLOCKED" and report.status == "SUCCEEDED"
    applied = "SELECT count(*) FROM v2_ingestion.schema_migrations WHERE name = '002_pgvector'"
    assert _one(conn, applied) == 0


def test_without_permission_to_enable_pgvector_only_that_migration_is_blocked(conn, monkeypatch):
    real = store._migration_sql
    refused = "DO $$ BEGIN RAISE insufficient_privilege; END $$;"
    monkeypatch.setattr(store, "_extension_available", lambda *_: True)
    monkeypatch.setattr(
        store, "_migration_sql", lambda name: refused if name == "002_pgvector" else real(name)
    )

    states = store.apply_migrations(conn)

    assert states == {
        "001_v2_ingestion": "APPLIED",
        "002_pgvector": "BLOCKED",
        "003_verification_status_integrity": "APPLIED",
        "004_pdf_model_revisions": "APPLIED",
        "005_ingestion_completeness_status": "APPLIED",
    }
    assert _totals(conn) == (0, 0, 0, 0)  # the schema of 001 is there


def test_pgvector_is_enabled_without_vector_columns_or_indexes(conn):
    if not _one(conn, "SELECT count(*) FROM pg_available_extensions WHERE name = 'vector'"):
        pytest.skip("this server does not have the pgvector extension installed")

    report = store.ingest(conn, CATALOG)

    assert report.migrations["002_pgvector"] in ("APPLIED", "ALREADY_APPLIED")
    assert store.pgvector_version(conn)
    assert _one(conn, "SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector") == 1.0
    assert (
        _one(
            conn,
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_schema = 'v2_ingestion' AND udt_name = 'vector'",
        )
        == 0
    )


@pytest.mark.skipif(not pdf_models_available(), reason="the Docling PDF models are not downloaded")
def test_a_digital_pdf_is_stored_with_its_pages(conn, tmp_path):
    data = build_pdf()
    path = tmp_path / "tests" / "none.pdf"
    path.parent.mkdir()
    path.write_bytes(data)
    catalog = catalogue.Catalog(catalog_version="1", documents=(pdf_entry(data),))

    report = store.ingest(conn, catalog, tmp_path)

    assert report.count("PROCESSED") == 1, report.results
    pages = "SELECT array_agg(DISTINCT page_no ORDER BY page_no) FROM v2_ingestion.elements"
    assert _one(conn, pages) == [1, 2]
    assert _one(conn, "SELECT count(*) FROM v2_ingestion.elements WHERE bbox IS NULL") == 0
    assert store.ingest(conn, catalog, tmp_path).count("SKIPPED") == 1
    found = store.verify(conn, catalog, tmp_path)
    assert found.integrity == [] and found.complete
    recorded = conn.execute("SELECT DISTINCT pdf_models FROM v2_ingestion.ingestion_runs")
    assert [r[0] for r in recorded] == [model_record()]


def test_the_command_line_ingests_verifies_and_reports(monkeypatch, capsys, tmp_path):
    clear_working_settings(monkeypatch, CONNINFO)
    output = ["--output", str(tmp_path)]

    assert cli.main(["ingest", *output]) == 0
    assert "procesados 8, omitidos 0, rechazados 0" in capsys.readouterr().out
    exported = sorted(p.name for p in tmp_path.iterdir())
    assert len(exported) == 8 and (tmp_path / exported[0] / "docling.json").is_file()
    assert cli.main(["ingest", *output]) == 0
    assert "procesados 0, omitidos 8, rechazados 0" in capsys.readouterr().out
    assert cli.main(["verify"]) == 0
    assert "0 discrepancias" in capsys.readouterr().out
    assert cli.main(["report"]) == 0
    assert f"{ELEMENTS} elementos, {TABLES} tablas, {CELLS} celdas" in capsys.readouterr().out


# ------------------------------------------------- H4: the database refuses invalid states


def _copy_of(conn, document_id: str, **changes) -> None:
    """Insert a new document equal to a stored one except for ``changes``."""
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            "SELECT * FROM v2_ingestion.documents WHERE document_id = %s "
            "ORDER BY document_version LIMIT 1",
            (document_id,),
        )
        row = cursor.fetchone()
    del row["application_key"]  # generated
    row |= {"document_id": "SYN-NEW-0001", **changes}
    conn.execute(
        f"INSERT INTO v2_ingestion.documents ({', '.join(row)}) "
        f"VALUES ({', '.join(f'%({name})s' for name in row)})",
        row,
    )


@pytest.mark.parametrize(
    ("document_id", "changes"),
    [
        ("SYN-ESF-0003", {"verification_status": "VERIFIED"}),
        ("SYN-ESF-0003", {"verification_status": "NOT_APPLICABLE"}),
        ("SYN-VIS-0003", {"origin": "LOQUESEA"}),
        ("SYN-ERI-0003", {"origin": "INTERNAL_POLICY"}),
        ("SYN-POL-CRED", {"origin": "APPLICANT_SUBMITTED"}),
        ("SYN-POL-CRED", {"origin": "APPLICANT_SUBMITTED", "trust_level": "UNTRUSTED"}),
        ("SYN-POL-CRED", {"verification_status": "NOT_VERIFIED"}),
    ],
)
def test_an_invalid_classification_cannot_be_inserted(conn, document_id, changes):
    store.ingest(conn, CATALOG)
    _copy_of(conn, document_id)  # the unchanged copy is accepted
    conn.execute("DELETE FROM v2_ingestion.documents WHERE document_id = 'SYN-NEW-0001'")
    with pytest.raises(psycopg.errors.CheckViolation):
        _copy_of(conn, document_id, **changes)


def test_every_element_exposes_the_verification_status_of_its_document(conn):
    store.ingest(conn, CATALOG)
    rows = conn.execute(
        "SELECT document_id || '/' || document_version, verification_status, count(*) "
        "FROM v2_ingestion.elements GROUP BY 1, 2"
    ).fetchall()
    assert {(r[0], r[1]) for r in rows} == {
        (e.key, e.verification_status) for e in CATALOG.documents
    }
    assert sum(r[2] for r in rows if r[1] == "NOT_VERIFIED") == ELEMENTS - 101
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute("UPDATE v2_ingestion.elements SET verification_status = 'NOT_APPLICABLE'")


def test_a_scanned_pdf_is_recorded_as_blocked_without_content(conn, tmp_path):
    data = build_scanned_pdf()
    path = tmp_path / "tests" / "none.pdf"
    path.parent.mkdir()
    path.write_bytes(data)
    catalog = catalogue.Catalog(catalog_version="1", documents=(pdf_entry(data),))

    report = store.ingest(conn, catalog, tmp_path)

    assert [(r.outcome, r.status) for r in report.results] == [("PROCESSED", "BLOCKED")]
    assert report.status == "PARTIAL" and _totals(conn) == (1, 0, 0, 0)
    warning = conn.execute(
        "SELECT warning_code, category, page_no, image_coverage > 0.6 "
        "FROM v2_ingestion.document_warnings"
    )
    assert warning.fetchall() == [("SCANNED_PAGE", "BLOCKING", 2, True)]


def test_a_run_without_pdf_sources_records_no_model(conn):
    store.ingest(conn, CATALOG)
    run = conn.execute("SELECT pdf_models, schema_version FROM v2_ingestion.ingestion_runs")
    assert run.fetchone() == ({}, "005_ingestion_completeness_status")


# ------------------------------------------------- H4: upgrade of data stored before 003


def _store_as_before_003(conn, monkeypatch) -> None:
    """The eight documents as migrations 001 and 002 stored them."""
    with monkeypatch.context() as old:
        old.setattr(store, "MIGRATIONS", store.MIGRATIONS[:2])
        old.setattr(store, "_METADATA", [n for n in store._METADATA if n != "document_type"])
        columns = [
            n for n in store.ELEMENT_FIELDS if n not in ("verification_status", "ingestion_status")
        ]
        old.setattr(
            store,
            "_INSERT_ELEMENT",
            f"INSERT INTO v2_ingestion.elements ({', '.join(columns)}) "
            f"VALUES ({', '.join(f'%({n})s' for n in columns)})",
        )
        store.apply_migrations(conn)
        run_id = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO v2_ingestion.ingestion_runs (run_id, status, pipeline_version, "
            "schema_version, docling_version, docling_core_version, input_hashes) "
            "VALUES (%s, 'RUNNING', '1', '001_v2_ingestion', 'x', 'x', '{}')",
            (run_id,),
        )
        for entry in CATALOG.documents:
            extraction = store.convert(entry, catalogue.read_source(entry))
            with conn.transaction():
                store._insert(conn, extraction, content_sha256(extraction.elements), run_id)


def _columns(conn, table: str) -> set[str]:
    query = (
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'v2_ingestion' AND table_name = %s"
    )
    return {r[0] for r in conn.execute(query, (table,))}


def test_stored_documents_are_upgraded_and_stay_identical(conn, monkeypatch):
    _store_as_before_003(conn, monkeypatch)
    assert "verification_status" not in _columns(conn, "elements")
    assert "lacks migrations" in store.verify(conn, CATALOG).structural[0]  # writes nothing

    report = store.ingest(conn, CATALOG)

    assert report.migrations["003_verification_status_integrity"] == "APPLIED"
    assert {(r.outcome, r.status) for r in report.results} == {("SKIPPED", "INGESTED")}
    found = store.verify(conn, CATALOG)
    assert found.integrity == [] and found.complete
    types = conn.execute(
        "SELECT document_id || '/' || document_version, document_type FROM v2_ingestion.documents"
    )
    assert dict(types.fetchall()) == {e.key: e.document_type for e in CATALOG.documents}


@pytest.mark.parametrize(
    "change",
    [
        "SET origin = 'LOQUESEA'",
        "SET verification_status = 'VERIFIED'",
        "SET origin = 'INTERNAL_POLICY'",
    ],
)
def test_the_migration_stops_on_invalid_stored_data_and_names_it(conn, monkeypatch, change):
    _store_as_before_003(conn, monkeypatch)
    conn.execute(f"UPDATE v2_ingestion.documents {change} WHERE document_id = 'SYN-VIS-0003'")

    with pytest.raises(store.StoreError, match=r"003.*SYN-VIS-0003/1\.0"):
        store.ingest(conn, CATALOG)

    assert "document_type" not in _columns(conn, "documents")  # rolled back entirely
    applied = conn.execute("SELECT count(*) FROM v2_ingestion.schema_migrations")
    assert applied.fetchone()[0] <= 2


def test_the_migration_does_not_guess_the_type_of_an_unknown_document(conn, monkeypatch):
    _store_as_before_003(conn, monkeypatch)
    with pytest.raises(store.StoreError, match="unknown: not in the catalogue"):
        store.apply_migrations(conn)
