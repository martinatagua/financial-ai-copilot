"""Completeness states and warnings on a real, ISOLATED PostgreSQL 17. SYNTHETIC documents only.

Documents that need review are made from Markdown links and blocked ones from a scanned page, so
that most of these tests need no Docling model.
"""

import dataclasses
import json
import uuid

import psycopg
import pytest

import pg_regulatory_support as support
from financial_ai_copilot.ingestion import __main__ as cli
from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion import store
from financial_ai_copilot.ingestion.model import Builder, content_sha256
from financial_ai_copilot.ingestion.review import ReviewWarning
from pg_isolation import clear_working_settings, verify_isolated_server
from v2_ingestion_support import markdown_entry, pdf_entry, pdf_models_available
from v2_pdf_fixture import (
    CHART_AMOUNTS,
    build_chart_pdf,
    build_scanned_pdf,
    build_scanned_table_pdf,
    build_small_image_pdf,
    image_on_page,
)

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

needs_models = pytest.mark.skipif(
    not pdf_models_available(), reason="the Docling PDF models are not downloaded"
)

CLEAN = b"# Informe\n\nTexto completo sin elementos pendientes.\n"
LINKED = b"# Informe\n\nVer el [anexo de deudas](https://example.invalid/anexo) adjunto.\n"
OK, REVIEW, BLOCK = "SYN-OK-0001/1.0", "SYN-REV-0001/1.0", "SYN-BLK-0001/1.0"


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


def _catalog(root, **documents: bytes) -> catalogue.Catalog:
    """Write the sources and their catalogue under ``root``. The name gives the identifier."""
    (root / "tests").mkdir(exist_ok=True)
    entries = []
    for name, data in documents.items():
        pdf = data.startswith(b"%PDF")
        path = f"tests/{name}.{'pdf' if pdf else 'md'}"
        (root / path).write_bytes(data)
        make = pdf_entry if pdf else markdown_entry
        entries.append(make(data, document_id=f"SYN-{name.upper()}-0001", source_path=path))
    catalog = catalogue.Catalog(catalog_version="1", documents=tuple(entries))
    (root / "catalog.json").write_text(catalog.model_dump_json(), encoding="utf-8")
    return catalog


def _mixed(root) -> catalogue.Catalog:
    return _catalog(root, ok=CLEAN, rev=LINKED, blk=build_scanned_pdf())


def _states(conn) -> dict[str, str]:
    query = (
        "SELECT document_id || '/' || document_version, ingestion_status "
        "FROM v2_ingestion.documents"
    )
    return dict(conn.execute(query).fetchall())


def _warning_rows(conn) -> list[tuple]:
    return conn.execute(
        "SELECT warning_id, document_id, document_version, warning_code, category, reason, "
        "page_no, element_id, image_coverage, details, created_at, resolution_status "
        "FROM v2_ingestion.document_warnings ORDER BY warning_id"
    ).fetchall()


def _count(conn, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM v2_ingestion.{table}").fetchone()[0]


def _last_run(conn) -> tuple:
    return conn.execute(
        "SELECT status, documents_needs_review, documents_blocked, documents_rejected, "
        "documents_failed FROM v2_ingestion.ingestion_runs ORDER BY started_at DESC LIMIT 1"
    ).fetchone()


# ------------------------------------------------------------------- states, warnings, runs


def test_a_mixed_batch_keeps_each_state_and_the_run_is_partial(conn, tmp_path):
    report = store.ingest(conn, _mixed(tmp_path), tmp_path)

    assert _states(conn) == {OK: "INGESTED", REVIEW: "NEEDS_REVIEW", BLOCK: "BLOCKED"}
    assert report.status == "PARTIAL" and _last_run(conn) == ("PARTIAL", 1, 1, 0, 0)
    elements = conn.execute(
        "SELECT DISTINCT document_id, ingestion_status FROM v2_ingestion.elements ORDER BY 1"
    ).fetchall()
    assert elements == [("SYN-OK-0001", "INGESTED"), ("SYN-REV-0001", "NEEDS_REVIEW")]
    rows = {r[1]: r for r in _warning_rows(conn)}
    assert set(rows) == {"SYN-REV-0001", "SYN-BLK-0001"}
    assert rows["SYN-REV-0001"][3:5] == ("UNSTORED_LINK", "COMPLETENESS")
    assert rows["SYN-BLK-0001"][3:5] == ("SCANNED_PAGE", "BLOCKING")
    assert rows["SYN-BLK-0001"][6] == 2 and float(rows["SYN-BLK-0001"][8]) > 0.6
    assert all(r[10] and r[11] == "PENDING" for r in rows.values())


def test_review_without_blocked_documents_completes_with_warnings(conn, tmp_path):
    report = store.ingest(conn, _catalog(tmp_path, ok=CLEAN, rev=LINKED), tmp_path)

    assert report.status == "COMPLETED_WITH_WARNINGS"
    assert _last_run(conn) == ("COMPLETED_WITH_WARNINGS", 1, 0, 0, 0)


def test_the_warnings_persist_and_are_read_by_another_connection(tmp_path):
    with _connect() as first:
        store.ingest(first, _mixed(tmp_path), tmp_path)
    with _connect() as second:
        stored = store.pending_warnings(second)
        states = _states(second)

    assert states[REVIEW] == "NEEDS_REVIEW"
    assert [(document, w.code) for document, w in stored] == [
        (BLOCK, "SCANNED_PAGE"),
        (REVIEW, "UNSTORED_LINK"),
    ]


def test_a_second_ingestion_keeps_states_and_warnings_without_duplicates(conn, tmp_path):
    catalog = _mixed(tmp_path)
    store.ingest(conn, catalog, tmp_path)
    warnings = _warning_rows(conn)
    totals = (_count(conn, "documents"), _count(conn, "elements"))

    report = store.ingest(conn, catalog, tmp_path)

    assert [(r.document, r.outcome, r.status) for r in report.results] == [
        (OK, "SKIPPED", "INGESTED"),
        (REVIEW, "SKIPPED", "NEEDS_REVIEW"),
        (BLOCK, "SKIPPED", "BLOCKED"),
    ]
    # A skipped document still communicates what is pending.
    assert [w.code for r in report.results for w in r.warnings] == [
        "UNSTORED_LINK",
        "SCANNED_PAGE",
    ]
    assert report.status == "PARTIAL" and _last_run(conn) == ("PARTIAL", 1, 1, 0, 0)
    assert _warning_rows(conn) == warnings  # same ids and dates: neither lost nor repeated
    assert (_count(conn, "documents"), _count(conn, "elements")) == totals


def test_a_second_ingestion_of_documents_in_review_is_never_succeeded(conn, tmp_path):
    catalog = _catalog(tmp_path, rev=LINKED)
    store.ingest(conn, catalog, tmp_path)

    report = store.ingest(conn, catalog, tmp_path)

    assert report.count("SKIPPED") == 1 and report.status == "COMPLETED_WITH_WARNINGS"
    assert _count(conn, "document_warnings") == 1


@pytest.mark.parametrize("data", [LINKED, build_scanned_pdf()], ids=["review", "blocked"])
def test_a_changed_source_needs_a_new_version_in_any_state(conn, tmp_path, data):
    catalog = _catalog(tmp_path, rev=data)
    store.ingest(conn, catalog, tmp_path)
    before = (_states(conn), _warning_rows(conn))

    report = store.ingest(conn, _catalog(tmp_path, rev=CLEAN), tmp_path)

    (result,) = report.results
    assert (result.outcome, result.reason) == ("REJECTED", "SOURCE_CHANGED_WITHOUT_NEW_VERSION")
    assert report.status == "PARTIAL" and (_states(conn), _warning_rows(conn)) == before


def test_a_failed_export_leaves_no_document_element_or_warning(conn, tmp_path):
    def export(extraction):
        raise OSError("disk full")

    report = store.ingest(conn, _catalog(tmp_path, rev=LINKED), tmp_path, on_extraction=export)

    assert [(r.outcome, r.status) for r in report.results] == [("FAILED", None)]
    for table in ("documents", "elements", "document_warnings"):
        assert _count(conn, table) == 0
    assert report.status == "FAILED" and _last_run(conn) == ("FAILED", 0, 0, 0, 1)


def test_a_technical_error_is_not_a_blocked_document(conn, tmp_path, monkeypatch):
    real = store.convert

    def broken(entry, data):
        if entry.key == REVIEW:
            raise RuntimeError("boom")
        return real(entry, data)

    monkeypatch.setattr(store, "convert", broken)

    report = store.ingest(conn, _catalog(tmp_path, ok=CLEAN, rev=LINKED), tmp_path)

    assert [(r.outcome, r.status) for r in report.results] == [
        ("PROCESSED", "INGESTED"),
        ("FAILED", None),
    ]
    assert _states(conn) == {OK: "INGESTED"} and report.status == "PARTIAL"
    assert _count(conn, "document_warnings") == 0


def test_an_interrupted_run_is_closed_as_failed(conn, tmp_path, monkeypatch):
    def interrupted(entry, data):
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "convert", interrupted)

    with pytest.raises(KeyboardInterrupt):
        store.ingest(conn, _catalog(tmp_path, ok=CLEAN), tmp_path)

    assert _last_run(conn)[0] == "FAILED" and _count(conn, "documents") == 0


def _with_warning(real, *, change_text: bool):
    def convert(entry, data):
        extraction = real(entry, data)
        if change_text:
            extraction.elements[-1].text += " cambiado"
        warning = ReviewWarning("UNREAD_IMAGE", "IMAGE", "an image was not read", 1, 0.02)
        for element in extraction.elements:
            element.ingestion_status = "NEEDS_REVIEW"
        return dataclasses.replace(extraction, warnings=[warning], status="NEEDS_REVIEW")

    return convert


@pytest.mark.parametrize(
    ("change_text", "outcome", "codes"),
    [
        (False, "SKIPPED", ["UNREAD_IMAGE"]),
        (True, "REJECTED", ["UNREAD_IMAGE", "EXTRACTION_CHANGED"]),
    ],
)
def test_new_evidence_of_loss_downgrades_an_ingested_document(
    conn, tmp_path, monkeypatch, change_text, outcome, codes
):
    catalog = _catalog(tmp_path, ok=CLEAN)
    real = store.convert
    store.ingest(conn, catalog, tmp_path)
    monkeypatch.setattr(store, "convert", _with_warning(real, change_text=change_text))

    report = store.ingest(conn, catalog, tmp_path)

    (result,) = report.results
    assert (result.outcome, result.status) == (outcome, "NEEDS_REVIEW")
    assert [w.code for w in result.warnings] == codes
    text = "SELECT text FROM v2_ingestion.elements ORDER BY sequence_no DESC LIMIT 1"
    assert conn.execute(text).fetchone()[0].endswith("pendientes.")  # content never overwritten
    elements = "SELECT DISTINCT ingestion_status FROM v2_ingestion.elements"
    assert conn.execute(elements).fetchall() == [("NEEDS_REVIEW",)]
    monkeypatch.setattr(store, "convert", real)
    again = store.ingest(conn, catalog, tmp_path)  # and nothing loosens it back
    assert again.results[0].status == "NEEDS_REVIEW"
    assert _states(conn) == {OK: "NEEDS_REVIEW"}


def test_a_warning_that_cannot_be_recorded_rolls_back_everything(conn, tmp_path, monkeypatch):
    catalog = _catalog(tmp_path, ok=CLEAN)
    real = store.convert

    def unknown_code(entry, data):
        extraction = _with_warning(real, change_text=False)(entry, data)
        extraction.warnings.append(ReviewWarning("NOT_A_CODE", "IMAGE", "x"))
        return extraction

    monkeypatch.setattr(store, "convert", unknown_code)
    first = store.ingest(conn, catalog, tmp_path)  # a new document
    assert first.results[0].reason == "ERROR: CheckViolation"
    assert (_count(conn, "documents"), _count(conn, "document_warnings")) == (0, 0)

    monkeypatch.setattr(store, "convert", real)
    store.ingest(conn, catalog, tmp_path)
    monkeypatch.setattr(store, "convert", unknown_code)
    store.ingest(conn, catalog, tmp_path)  # a downgrade: the valid warning goes back too
    assert _states(conn) == {OK: "INGESTED"} and _count(conn, "document_warnings") == 0


def test_a_failed_export_of_a_stored_document_still_reports_its_state(conn, tmp_path):
    catalog = _catalog(tmp_path, rev=LINKED)
    store.ingest(conn, catalog, tmp_path)

    def export(extraction):
        raise OSError("disk full")

    report = store.ingest(conn, catalog, tmp_path, on_extraction=export)

    (result,) = report.results
    assert (result.outcome, result.status) == ("FAILED", "NEEDS_REVIEW")
    assert [w.code for w in result.warnings] == ["UNSTORED_LINK"]
    assert _states(conn) == {REVIEW: "NEEDS_REVIEW"} and report.status != "SUCCEEDED"


# ------------------------------------------------------------- report, verify and exports


def _run(capsys, root, *command: str) -> tuple[int, str]:
    code = cli.main([*command, "--catalog", str(root / "catalog.json"), "--root", str(root)])
    return code, capsys.readouterr().out


def test_report_and_verify_show_what_is_pending(conn, monkeypatch, capsys, tmp_path):
    clear_working_settings(monkeypatch, CONNINFO)
    store.ingest(conn, _mixed(tmp_path), tmp_path)

    code, output = _run(capsys, tmp_path, "report")
    assert code == 0
    assert "Estados: INGESTED 1, NEEDS_REVIEW 1, BLOCKED 1" in output
    assert "{'SCANNED_PAGE': 1, 'UNSTORED_LINK': 1}" in output
    assert "PARTIAL" in output and f"{REVIEW}: NEEDS_REVIEW" in output

    code, output = _run(capsys, tmp_path, "verify")
    assert code == 4  # nothing is corrupt, and that does not make it complete
    assert "1. Integridad estructural: 0" in output
    assert "2. Integridad de fuentes y hashes: 0" in output
    assert "3. Completitud de la extracción: 2" in output
    assert "4. Advertencias pendientes: 2" in output
    assert "0 discrepancias de integridad; extracción INCOMPLETA" in output

    found = store.verify(conn, _catalog(tmp_path, ok=CLEAN), tmp_path)
    assert len(found.structural) == 2 and len(found.completeness) == 2  # not catalogued either


@pytest.mark.parametrize("command", ["validate", "convert"])
def test_the_offline_commands_show_the_stored_state_on_request(
    conn, monkeypatch, capsys, tmp_path, command
):
    clear_working_settings(monkeypatch, CONNINFO)
    store.ingest(conn, _mixed(tmp_path), tmp_path)

    _, output = _run(capsys, tmp_path, command, "--persisted")

    assert "guardado=NEEDS_REVIEW (1 avisos)" in output
    assert "guardado=BLOCKED (1 avisos)" in output


def test_the_json_export_carries_states_and_warnings(monkeypatch, capsys, tmp_path):
    clear_working_settings(monkeypatch, CONNINFO)
    _mixed(tmp_path)
    output = tmp_path / "derived"

    code, _ = _run(capsys, tmp_path, "ingest", "--output", str(output))
    assert code == 4
    code, _ = _run(capsys, tmp_path, "ingest", "--output", str(output))  # exports after SKIPPED
    assert code == 4

    def record(name):
        return json.loads((output / name / "document.json").read_text(encoding="utf-8"))

    def elements(name):
        lines = (output / name / "elements.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    review, block = record("SYN-REV-0001_v1.0"), record("SYN-BLK-0001_v1.0")
    assert review["ingestion_status"] == "NEEDS_REVIEW"
    assert [w["code"] for w in review["warnings"]] == ["UNSTORED_LINK"]
    assert {e["ingestion_status"] for e in elements("SYN-REV-0001_v1.0")} == {"NEEDS_REVIEW"}
    assert block["ingestion_status"] == "BLOCKED" and block["warnings"][0]["page_no"] == 2
    assert elements("SYN-BLK-0001_v1.0") == []
    assert not (output / "SYN-BLK-0001_v1.0" / "docling.json").exists()
    assert record("SYN-OK-0001_v1.0")["warnings"] == []


# ------------------------------------------------------- what the database itself refuses


def _element_of_the_blocked_document(status: str) -> str:
    """An element that agrees with the blocked document in everything it inherits."""
    return (
        "INSERT INTO v2_ingestion.elements (element_id, document_id, document_version, "
        "source_sha256, application_id, document_scope, trust_level, verification_status, "
        "element_type, sequence_no, section_path, text, provenance, ingestion_status) "
        "SELECT 'x', document_id, document_version, source_sha256, application_id, "
        "document_scope, trust_level, verification_status, 'PARAGRAPH', 1, '{}', 'x', '{}', "
        f"'{status}' FROM v2_ingestion.documents WHERE document_id = 'SYN-BLK-0001'"
    )


@pytest.mark.parametrize(
    "statement",
    [
        # Nothing loosens a state, and BLOCKED is never reached from stored content.
        "UPDATE v2_ingestion.documents SET ingestion_status = 'INGESTED' "
        "WHERE document_id = 'SYN-REV-0001'",
        "UPDATE v2_ingestion.documents SET ingestion_status = 'NEEDS_REVIEW' "
        "WHERE document_id = 'SYN-BLK-0001'",
        "UPDATE v2_ingestion.documents SET ingestion_status = 'BLOCKED', element_count = 0, "
        "table_count = 0, cell_count = 0 WHERE document_id = 'SYN-OK-0001'",
        # A downgrade needs its warning.
        "UPDATE v2_ingestion.documents SET ingestion_status = 'NEEDS_REVIEW' "
        "WHERE document_id = 'SYN-OK-0001'",
        # An INGESTED document cannot have warnings.
        "INSERT INTO v2_ingestion.document_warnings (document_id, document_version, "
        "warning_code, object_type, reason) VALUES ('SYN-OK-0001', '1.0', 'UNREAD_IMAGE', "
        "'IMAGE', 'x')",
        "UPDATE v2_ingestion.document_warnings SET resolution_status = 'RESOLVED'",
        "DELETE FROM v2_ingestion.document_warnings",
        # An element cannot disagree with its document, and a blocked one holds none.
        "UPDATE v2_ingestion.elements SET ingestion_status = 'INGESTED' "
        "WHERE document_id = 'SYN-REV-0001'",
        _element_of_the_blocked_document("BLOCKED"),
        _element_of_the_blocked_document("INGESTED"),
        _element_of_the_blocked_document("NEEDS_REVIEW"),
        "UPDATE v2_ingestion.elements SET element_type = 'FIGURE' "
        "WHERE document_id = 'SYN-OK-0001'",
        "UPDATE v2_ingestion.elements SET element_type = 'TABLE', table_id = 't', n_rows = 0, "
        "n_cols = 0 WHERE document_id = 'SYN-OK-0001'",
        # A run cannot claim more than its documents show, nor change once finished.
        "UPDATE v2_ingestion.ingestion_runs SET status = 'SUCCEEDED'",
        "UPDATE v2_ingestion.ingestion_runs SET status = 'RUNNING', finished_at = NULL",
    ],
)
def test_the_database_refuses_an_invalid_transition(conn, tmp_path, statement):
    store.ingest(conn, _mixed(tmp_path), tmp_path)
    before = (_states(conn), _warning_rows(conn), _last_run(conn))

    with pytest.raises(psycopg.errors.IntegrityError):
        conn.execute(statement)

    assert (_states(conn), _warning_rows(conn), _last_run(conn)) == before


@pytest.mark.parametrize(
    "status", ["SUCCEEDED", "COMPLETED_WITH_WARNINGS", "COMPLETED_WITH_REJECTIONS"]
)
def test_a_run_cannot_end_in_a_state_its_documents_deny(conn, tmp_path, status):
    catalog = _mixed(tmp_path)
    store.ingest(conn, catalog, tmp_path)
    run_id = str(uuid.uuid4())
    hashes = json.dumps({e.key: e.source_sha256 for e in catalog.documents})
    insert = (
        "INSERT INTO v2_ingestion.ingestion_runs (run_id, status, pipeline_version, "
        "schema_version, docling_version, docling_core_version, input_hashes, finished_at) "
        "VALUES (%s, %s, '2', 'x', 'x', 'x', %s, %s)"
    )
    with pytest.raises(psycopg.errors.CheckViolation):  # a run starts as RUNNING
        conn.execute(insert, (run_id, "SUCCEEDED", hashes, "2026-01-01"))
    conn.execute(insert, (run_id, "RUNNING", hashes, None))
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "UPDATE v2_ingestion.ingestion_runs SET status = %s, finished_at = now() "
            "WHERE run_id = %s",
            (status, run_id),
        )


# ------------------------------------------------------------------------- real PDFs


@needs_models
@pytest.mark.parametrize(
    ("data", "codes"),
    [
        (build_small_image_pdf(image_on_page(400, 100, 49, 39.6)), ["UNREAD_IMAGE"]),
        (build_small_image_pdf(image_on_page(500, 740, 36, 27)), ["UNREAD_IMAGE"]),
        (build_scanned_table_pdf(0.03), ["UNREAD_IMAGE", "EMPTY_TABLE"]),
        (build_scanned_table_pdf(0.05), ["UNREAD_IMAGE", "EMPTY_TABLE"]),
        (build_scanned_table_pdf(0.09), ["UNREAD_IMAGE", "EMPTY_TABLE"]),
        (build_chart_pdf(), ["GRAPHIC_CONTENT"]),
    ],
    ids=["image_0_4", "logo", "table_3", "table_5", "table_9", "chart"],
)
def test_a_pdf_with_unread_content_is_stored_for_review(conn, tmp_path, data, codes):
    catalog = _catalog(tmp_path, pdf=data)

    report = store.ingest(conn, catalog, tmp_path)

    assert report.status == "COMPLETED_WITH_WARNINGS"
    assert _states(conn) == {"SYN-PDF-0001/1.0": "NEEDS_REVIEW"}
    rows = _warning_rows(conn)
    assert [r[3] for r in rows] == codes and {r[6] for r in rows} == {1}
    for row in rows:
        if row[3] == "UNREAD_IMAGE":
            assert 0 < float(row[8]) < 0.1 and row[7] is None
        else:  # tables and graphics point at their element
            assert row[7] and row[9]["surface_share"] > 0
    elements = "SELECT DISTINCT ingestion_status FROM v2_ingestion.elements"
    assert conn.execute(elements).fetchall() == [("NEEDS_REVIEW",)]
    assert store.ingest(conn, catalog, tmp_path).count("SKIPPED") == 1
    assert _warning_rows(conn) == rows
    found = store.verify(conn, catalog, tmp_path)
    assert found.integrity == [] and not found.complete


@needs_models
def test_the_amounts_of_a_chart_are_stored_with_their_figure(conn, tmp_path):
    store.ingest(conn, _catalog(tmp_path, pdf=build_chart_pdf()), tmp_path)
    rows = conn.execute(
        "SELECT c.text FROM v2_ingestion.elements c JOIN v2_ingestion.elements f "
        "ON f.element_id = c.parent_element_id WHERE f.element_type = 'FIGURE' "
        "AND c.page_no = 1 AND c.bbox IS NOT NULL"
    )
    assert set(CHART_AMOUNTS) <= {r[0] for r in rows}


# -------------------------------------------- upgrade of data stored with migrations 001-004


def _store_as_before_005(conn, monkeypatch, root) -> None:
    """Documents as pipeline 1 stored them: all INGESTED, warnings only in the run record."""
    canonical = catalogue.load_catalog()
    table = b"%PDF-1.4 synthetic: a table without content"
    linked = _catalog(root, warned=CLEAN, empty=table)
    warned, empty = linked.documents
    builder = Builder(empty)
    builder.heading(2, "S1. Balance", page_no=1)
    builder.add(f"{builder.prefix()}/S1.D1", "TABLE", "", table_id="S1.D1", n_rows=0, n_cols=0)
    with monkeypatch.context() as old:
        old.setattr(store, "MIGRATIONS", store.MIGRATIONS[:4])
        columns = [n for n in store.ELEMENT_FIELDS if n != "ingestion_status"]
        old.setattr(
            store,
            "_INSERT_ELEMENT",
            f"INSERT INTO v2_ingestion.elements ({', '.join(columns)}) "
            f"VALUES ({', '.join(f'%({n})s' for n in columns)})",
        )
        store.apply_migrations(conn)
        run_id = str(uuid.uuid4())
        documents = [*canonical.documents, warned, empty]
        conn.execute(
            "INSERT INTO v2_ingestion.ingestion_runs (run_id, status, pipeline_version, "
            "schema_version, docling_version, docling_core_version, input_hashes) "
            "VALUES (%s, 'RUNNING', '1', '004_pdf_model_revisions', 'x', 'x', %s)",
            (run_id, json.dumps({e.key: e.source_sha256 for e in documents})),
        )
        for entry in canonical.documents:
            extraction = store.convert(entry, catalogue.read_source(entry))
            with conn.transaction():
                store._insert(conn, extraction, content_sha256(extraction.elements), run_id)
        extraction = store.convert(warned, CLEAN)
        with conn.transaction():
            store._insert(conn, extraction, content_sha256(extraction.elements), run_id)
            stored = dataclasses.replace(extraction, entry=empty, elements=builder.elements)
            store._insert(conn, stored, content_sha256(builder.elements), run_id)
        message = "page 1: images covering 3.0% of the page were not read"
        results = [{"document": warned.key, "outcome": "PROCESSED", "warnings": [message]}]
        conn.execute(
            "UPDATE v2_ingestion.ingestion_runs SET status = 'SUCCEEDED', finished_at = now(), "
            "results = %s WHERE run_id = %s",
            (json.dumps(results), run_id),
        )


def test_the_upgrade_reclassifies_only_on_evidence(conn, monkeypatch, tmp_path):
    _store_as_before_005(conn, monkeypatch, tmp_path)
    query = "SELECT element_id, text, ctid IS NOT NULL FROM v2_ingestion.elements ORDER BY 1"
    before = conn.execute(query).fetchall()

    states = store.apply_migrations(conn)

    assert states["005_ingestion_completeness_status"] == "APPLIED"
    canonical = {e.key for e in catalogue.load_catalog().documents}
    stored = _states(conn)
    assert {stored.pop(key) for key in canonical} == {"INGESTED"}
    assert stored == {"SYN-WARNED-0001/1.0": "NEEDS_REVIEW", "SYN-EMPTY-0001/1.0": "NEEDS_REVIEW"}
    assert conn.execute(query).fetchall() == before  # no content is touched
    rows = {r[1]: r for r in _warning_rows(conn)}
    assert rows["SYN-WARNED-0001"][3] == "LEGACY_WARNING" and rows["SYN-WARNED-0001"][6] == 1
    assert float(rows["SYN-WARNED-0001"][8]) == 0.03
    assert rows["SYN-EMPTY-0001"][3] == "EMPTY_TABLE" and rows["SYN-EMPTY-0001"][7]
    mismatched = (
        "SELECT count(*) FROM v2_ingestion.elements e JOIN v2_ingestion.documents d USING "
        "(document_id, document_version) WHERE e.ingestion_status <> d.ingestion_status"
    )
    assert conn.execute(mismatched).fetchone()[0] == 0

    report = store.ingest(conn, catalogue.load_catalog())  # the eight are still the same
    assert {(r.outcome, r.status) for r in report.results} == {("SKIPPED", "INGESTED")}
    assert report.status == "SUCCEEDED"
