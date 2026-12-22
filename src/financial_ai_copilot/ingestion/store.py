"""PostgreSQL persistence: migrations, idempotent ingestion and verification.

Each document version is written in one transaction, with its elements and warnings, and its
content is immutable afterwards: the same input is skipped, and any difference under the same
version is rejected, never overwritten. The only later change of a stored document is from
INGESTED to NEEDS_REVIEW, with new warnings, when a run finds signs of loss.
"""

import json
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from importlib import resources
from importlib.metadata import version
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from financial_ai_copilot.ingestion import PIPELINE_VERSION
from financial_ai_copilot.ingestion.catalog import (
    ROOT,
    Catalog,
    CatalogEntry,
    CatalogError,
    read_source,
    sha256_bytes,
)
from financial_ai_copilot.ingestion.conversion import (
    PARSER_NAME,
    Extraction,
    blocked,
    convert,
    parser_version,
)
from financial_ai_copilot.ingestion.markdown_source import MarkdownSourceError
from financial_ai_copilot.ingestion.model import (
    ELEMENT_FIELDS,
    Element,
    ExtractionError,
    UnsupportedContentError,
    content_sha256,
)
from financial_ai_copilot.ingestion.pdf_models import model_record
from financial_ai_copilot.ingestion.review import IMAGE_CODES, ReviewWarning

SCHEMA = "v2_ingestion"
MIGRATIONS = (  # (name, extension it needs); applied in this order, recorded once
    ("001_v2_ingestion", None),
    ("002_pgvector", "vector"),
    ("003_verification_status_integrity", None),
    ("004_pdf_model_revisions", None),
    ("005_ingestion_completeness_status", None),
)
LOCK_KEY = 0x5632_0001  # one ingestion at a time

_METADATA = (
    "source_path",
    "source_format",
    "document_type",
    "document_scope",
    "application_id",
    "trust_level",
    "origin",
    "verification_status",
    "published_at",
    "effective_from",
    "effective_to",
)
_JSON_FIELDS = ("bbox", "provenance")
# The content itself cannot be processed: recorded as BLOCKED, unlike a failed conversion.
_BLOCKING_ERRORS = (UnsupportedContentError, MarkdownSourceError, UnicodeDecodeError)
_INSERT_ELEMENT = (
    f"INSERT INTO {SCHEMA}.elements ({', '.join(ELEMENT_FIELDS)}) "
    f"VALUES ({', '.join(f'%({name})s' for name in ELEMENT_FIELDS)})"
)
_SELECT_ELEMENTS = (
    f"SELECT {', '.join(ELEMENT_FIELDS)} FROM {SCHEMA}.elements "
    "WHERE document_id = %s AND document_version = %s ORDER BY sequence_no"
)


class StoreError(RuntimeError):
    """The database cannot be used for ingestion."""


@dataclass
class Result:
    document: str
    outcome: str  # PROCESSED | SKIPPED | REJECTED (the input) | FAILED (technical)
    reason: str | None = None
    elements: int = 0
    warnings: list[ReviewWarning] = field(default_factory=list)  # as stored
    status: str | None = None  # state of the stored document; None if there is none


@dataclass
class Report:
    run_id: str
    status: str
    migrations: dict[str, str]
    results: list[Result] = field(default_factory=list)

    def count(self, outcome: str) -> int:
        return sum(r.outcome == outcome for r in self.results)

    def count_status(self, status: str) -> int:
        return sum(r.status == status for r in self.results)


def run_status(results: list[Result]) -> str:
    """Final status of a run that went through its whole catalogue."""
    if results and all(r.outcome == "FAILED" for r in results):
        return "FAILED"
    if any(r.outcome in ("REJECTED", "FAILED") or r.status == "BLOCKED" for r in results):
        return "PARTIAL"
    if any(r.status == "NEEDS_REVIEW" for r in results):
        return "COMPLETED_WITH_WARNINGS"
    return "SUCCEEDED"


@dataclass
class Verification:
    """What ``verify`` found. Intact storage says nothing about completeness."""

    structural: list[str] = field(default_factory=list)  # missing, extra or inconsistent records
    hashes: list[str] = field(default_factory=list)  # sources or content that do not match
    completeness: list[str] = field(default_factory=list)  # documents that are not complete
    warnings: list[str] = field(default_factory=list)  # stored and pending

    @property
    def integrity(self) -> list[str]:
        return self.structural + self.hashes

    @property
    def complete(self) -> bool:
        return not (self.completeness or self.warnings)


def _migration_sql(name: str) -> str:
    package = resources.files("financial_ai_copilot.ingestion")
    return package.joinpath("migrations", f"{name}.sql").read_text("utf-8")


def apply_migrations(conn: psycopg.Connection, catalog: Catalog | None = None) -> dict[str, str]:
    """Apply what is missing: APPLIED, ALREADY_APPLIED or BLOCKED.

    BLOCKED only concerns an extension that is not installed or that the role may not enable.
    ``catalog`` gives migration 003 the type of the documents stored before it.
    """
    typed = {
        e.key: {"document_type": e.document_type, "source_sha256": e.source_sha256}
        for e in (catalog.documents if catalog else ())
    }
    states: dict[str, str] = {}
    with conn.transaction():
        conn.execute(f"SELECT pg_advisory_xact_lock({LOCK_KEY})")
        conn.execute("SELECT set_config('v2_ingestion.catalog', %s, true)", (json.dumps(typed),))
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS {SCHEMA}.schema_migrations ("
            "name text PRIMARY KEY, sha256 text NOT NULL, "
            "applied_at timestamptz NOT NULL DEFAULT now())"
        )
        applied = dict(conn.execute(f"SELECT name, sha256 FROM {SCHEMA}.schema_migrations"))
        for name, extension in MIGRATIONS:
            sql = _migration_sql(name)
            digest = sha256_bytes(sql.encode("utf-8"))
            if name in applied:
                if applied[name] != digest:
                    raise StoreError(f"migration {name} changed after being applied")
                states[name] = "ALREADY_APPLIED"
                continue
            if extension and not _extension_available(conn, extension):
                states[name] = "BLOCKED"
                continue
            try:
                with conn.transaction():  # a savepoint: the earlier migrations survive
                    conn.execute(sql)
            except psycopg.errors.CheckViolation as exc:  # existing data: name the documents
                raise StoreError(f"migration {name}: {exc.diag.message_primary}") from exc
            except psycopg.errors.InsufficientPrivilege:
                if not extension:
                    raise
                states[name] = "BLOCKED"
                continue
            conn.execute(
                f"INSERT INTO {SCHEMA}.schema_migrations (name, sha256) VALUES (%s, %s)",
                (name, digest),
            )
            states[name] = "APPLIED"
    return states


def _extension_available(conn: psycopg.Connection, name: str) -> bool:
    query = "SELECT count(*) FROM pg_available_extensions WHERE name = %s"
    return conn.execute(query, (name,)).fetchone()[0] == 1


def pgvector_version(conn: psycopg.Connection) -> str | None:
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    return row[0] if row else None


def _has_schema(conn: psycopg.Connection) -> bool:
    query = f"SELECT to_regclass('{SCHEMA}.documents') IS NOT NULL"
    return conn.execute(query).fetchone()[0]


def _pending(conn: psycopg.Connection) -> list[str]:
    """Required migrations that an existing schema still lacks."""
    applied = {r[0] for r in conn.execute(f"SELECT name FROM {SCHEMA}.schema_migrations")}
    return [name for name, extension in MIGRATIONS if not extension and name not in applied]


def stored_elements(conn: psycopg.Connection, entry: CatalogEntry) -> list[Element]:
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(_SELECT_ELEMENTS, (entry.document_id, entry.document_version))
        return [Element(**row) for row in cursor]


def _stored_document(conn: psycopg.Connection, entry: CatalogEntry) -> dict[str, Any] | None:
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            f"SELECT * FROM {SCHEMA}.documents "
            "WHERE document_id = %s AND document_version = %s FOR UPDATE",
            (entry.document_id, entry.document_version),
        )
        return cursor.fetchone()


def _difference(
    conn: psycopg.Connection, entry: CatalogEntry, stored: dict[str, Any], digest: str
) -> str | None:
    """Why a stored version cannot be considered the same input. None if it is."""
    if stored["source_sha256"] != entry.source_sha256:
        return "SOURCE_CHANGED_WITHOUT_NEW_VERSION"
    changed = [name for name in _METADATA if stored[name] != getattr(entry, name)]
    if changed:
        return f"CATALOG_METADATA_CHANGED_WITHOUT_NEW_VERSION: {', '.join(changed)}"
    if content_sha256(stored_elements(conn, entry)) != stored["content_sha256"]:
        return "STORED_ELEMENTS_DO_NOT_MATCH_THEIR_HASH"
    if stored["content_sha256"] != digest:
        return "EXTRACTION_DIFFERS_FOR_THE_SAME_SOURCE"
    return None


_SELECT_WARNINGS = (
    "SELECT document_id || '/' || document_version, warning_code, object_type, reason, page_no, "
    "COALESCE(image_coverage, (details ->> 'surface_share')::numeric)::float8, element_id "
    f"FROM {SCHEMA}.document_warnings WHERE resolution_status = 'PENDING'"
)


def pending_warnings(
    conn: psycopg.Connection, entry: CatalogEntry | None = None
) -> list[tuple[str, ReviewWarning]]:
    """(document/version, warning) of one document or of all, in the order they were recorded."""
    if not _has_schema(conn):
        return []
    query, params = _SELECT_WARNINGS, ()
    if entry:
        query += " AND document_id = %s AND document_version = %s"
        params = (entry.document_id, entry.document_version)
    rows = conn.execute(query + " ORDER BY document_id, document_version, warning_id", params)
    return [(row[0], ReviewWarning(*row[1:])) for row in rows]


def _insert_warnings(
    conn: psycopg.Connection,
    entry: CatalogEntry,
    warnings: list[ReviewWarning],
    run_id: str,
    stored_ids: set[str],
) -> None:
    """Add warnings. One that is already stored is left as it was."""
    for warning in warnings:
        details: dict[str, Any] = {}
        coverage = warning.surface_share if warning.code in IMAGE_CODES else None
        if coverage is None and warning.surface_share is not None:
            details["surface_share"] = warning.surface_share
        element_id = warning.element_id
        if element_id and element_id not in stored_ids:  # found by a later, different conversion
            details["new_element_id"], element_id = element_id, None
        conn.execute(
            f"INSERT INTO {SCHEMA}.document_warnings (document_id, document_version, "
            "warning_code, object_type, reason, page_no, element_id, image_coverage, details, "
            "run_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (
                entry.document_id,
                entry.document_version,
                warning.code,
                warning.object_type,
                warning.reason,
                warning.page_no,
                element_id,
                coverage,
                Jsonb(details),
                run_id,
            ),
        )


def _insert(conn: psycopg.Connection, extraction: Extraction, digest: str, run_id: str) -> None:
    entry, elements = extraction.entry, extraction.elements
    values = {
        "document_id": entry.document_id,
        "document_version": entry.document_version,
        "source_sha256": entry.source_sha256,
        **{name: getattr(entry, name) for name in _METADATA},
        "parser_name": PARSER_NAME,
        "parser_version": parser_version(),
        "pipeline_version": PIPELINE_VERSION,
        "ingestion_status": extraction.status,
        "element_count": len(elements),
        "table_count": sum(e.element_type == "TABLE" for e in elements),
        "cell_count": sum(e.element_type == "CELL" for e in elements),
        "content_sha256": digest,
        "run_id": run_id,
    }
    conn.execute(
        f"INSERT INTO {SCHEMA}.documents ({', '.join(values)}) "
        f"VALUES ({', '.join(f'%({name})s' for name in values)})",
        values,
    )
    rows = []
    for element in elements:
        row = dict(element.__dict__)
        for name in _JSON_FIELDS:
            row[name] = None if row[name] is None else Jsonb(row[name])
        rows.append(row)
    with conn.cursor() as cursor:
        cursor.executemany(_INSERT_ELEMENT, rows)
    ids = {e.element_id for e in elements}
    _insert_warnings(conn, entry, extraction.warnings, run_id, ids)


def _record_new_evidence(
    conn: psycopg.Connection,
    stored: dict[str, Any],
    extraction: Extraction,
    run_id: str,
    differs: bool,
) -> None:
    """Signs of loss that a new conversion of a stored source reports. Nothing is loosened."""
    status = stored["ingestion_status"]
    if not extraction.warnings or (status == "BLOCKED" and extraction.status != "BLOCKED"):
        return
    entry, warnings = extraction.entry, list(extraction.warnings)
    if status == "INGESTED" and differs:
        reason = "a new conversion of the same source differs from the stored content"
        warnings.append(ReviewWarning("EXTRACTION_CHANGED", "DOCUMENT", reason))
    ids = {e.element_id for e in stored_elements(conn, entry)}
    _insert_warnings(conn, entry, warnings, run_id, ids)
    if status == "INGESTED":
        conn.execute(
            f"UPDATE {SCHEMA}.documents SET ingestion_status = 'NEEDS_REVIEW' "
            "WHERE document_id = %s AND document_version = %s",
            (entry.document_id, entry.document_version),
        )


def _extract(entry: CatalogEntry, root: Path) -> Extraction:
    data = read_source(entry, root)
    try:
        return convert(entry, data)
    except _BLOCKING_ERRORS as exc:
        return blocked(entry, exc)


def _ingest_one(
    conn: psycopg.Connection,
    entry: CatalogEntry,
    run_id: str,
    root: Path,
    on_extraction: Callable[[Extraction], None] | None,
) -> Result:
    stored_sha = conn.execute(
        f"SELECT source_sha256 FROM {SCHEMA}.documents "
        "WHERE document_id = %s AND document_version = %s",
        (entry.document_id, entry.document_version),
    ).fetchone()
    if stored_sha and stored_sha[0] != entry.source_sha256:
        return Result(entry.key, "REJECTED", "SOURCE_CHANGED_WITHOUT_NEW_VERSION")
    extraction = _extract(entry, root)
    digest = content_sha256(extraction.elements)
    with conn.transaction():
        stored = _stored_document(conn, entry)
        if stored is None:
            _insert(conn, extraction, digest, run_id)
            outcome, reason = "PROCESSED", None
        else:
            reason = _difference(conn, entry, stored, digest)
            differs = reason == "EXTRACTION_DIFFERS_FOR_THE_SAME_SOURCE"
            if reason is None or differs:
                _record_new_evidence(conn, stored, extraction, run_id, differs)
            outcome, reason = ("REJECTED", reason) if reason else ("SKIPPED", "UNCHANGED")
        document = _stored_document(conn, entry)
        warnings = [w for _, w in pending_warnings(conn, entry)]
        status = document["ingestion_status"]
        elements = 0 if outcome == "REJECTED" else document["element_count"]
        result = Result(entry.key, outcome, reason, elements, warnings, status)
        # What is exported is the stored state, which may be stricter than this conversion's.
        for element in extraction.elements:
            element.ingestion_status = status
        exported = replace(extraction, warnings=warnings, status=status)
        if on_extraction and outcome == "PROCESSED":
            on_extraction(exported)  # before the commit: if it fails, nothing is stored either
    # For a stored document, after the commit: a failed export must not undo new warnings.
    if on_extraction and outcome == "SKIPPED":
        try:
            on_extraction(exported)
        except Exception as exc:  # the stored state stands and is still reported
            return replace(result, outcome="FAILED", reason=f"ERROR: {type(exc).__name__}")
    return result


def _close_run(conn: psycopg.Connection, report: Report) -> None:
    report.status = run_status(report.results)
    errors = [asdict(r) for r in report.results if r.outcome in ("REJECTED", "FAILED")]
    conn.execute(
        f"UPDATE {SCHEMA}.ingestion_runs SET finished_at = now(), status = %s, "
        "documents_processed = %s, documents_skipped = %s, documents_rejected = %s, "
        "documents_failed = %s, documents_needs_review = %s, documents_blocked = %s, "
        "elements_extracted = %s, results = %s, errors = %s WHERE run_id = %s",
        (
            report.status,
            report.count("PROCESSED"),
            report.count("SKIPPED"),
            report.count("REJECTED"),
            report.count("FAILED"),
            report.count_status("NEEDS_REVIEW"),
            report.count_status("BLOCKED"),
            sum(r.elements for r in report.results if r.outcome == "PROCESSED"),
            Jsonb([asdict(r) for r in report.results]),
            Jsonb(errors),
            report.run_id,
        ),
    )


def ingest(
    conn: psycopg.Connection,
    catalog: Catalog,
    root: Path = ROOT,
    on_extraction: Callable[[Extraction], None] | None = None,
) -> Report:
    """Ingest the catalogue. A rejected or failed document leaves no new trace of itself."""
    if not conn.autocommit:
        raise StoreError("the ingestion manages its transactions: open an autocommit connection")
    # Without waiting, and before the migrations: they take the same lock and would block.
    if not conn.execute(f"SELECT pg_try_advisory_lock({LOCK_KEY})").fetchone()[0]:
        raise StoreError("another ingestion is running")
    try:
        migrations = apply_migrations(conn, catalog)
        report = Report(str(uuid.uuid4()), "RUNNING", migrations)
        conn.execute(
            f"INSERT INTO {SCHEMA}.ingestion_runs (run_id, status, pipeline_version, "
            "schema_version, docling_version, docling_core_version, input_hashes, pdf_models) "
            "VALUES (%s, 'RUNNING', %s, %s, %s, %s, %s, %s)",
            (
                report.run_id,
                PIPELINE_VERSION,
                MIGRATIONS[-1][0],
                parser_version(),
                version("docling-core"),
                Jsonb({e.key: e.source_sha256 for e in catalog.documents}),
                Jsonb(
                    model_record()
                    if any(e.source_format == "PDF" for e in catalog.documents)
                    else {}
                ),
            ),
        )
        try:
            for entry in catalog.documents:
                try:
                    result = _ingest_one(conn, entry, report.run_id, root, on_extraction)
                except CatalogError as exc:
                    result = Result(entry.key, "REJECTED", str(exc))
                except ExtractionError as exc:  # the conversion failed; not a verdict on content
                    result = Result(entry.key, "FAILED", str(exc))
                except Exception as exc:  # its transaction is rolled back; the run goes on
                    if conn.closed:
                        raise
                    result = Result(entry.key, "FAILED", f"ERROR: {type(exc).__name__}")
                report.results.append(result)
            _close_run(conn, report)
        except BaseException:  # interrupted: the run must not stay RUNNING
            if not conn.closed:
                conn.execute(
                    f"UPDATE {SCHEMA}.ingestion_runs SET finished_at = now(), status = 'FAILED' "
                    "WHERE run_id = %s AND status = 'RUNNING'",
                    (report.run_id,),
                )
            raise
        return report
    finally:
        if not conn.closed:
            conn.execute(f"SELECT pg_advisory_unlock({LOCK_KEY})")


def verify(conn: psycopg.Connection, catalog: Catalog, root: Path = ROOT) -> Verification:
    """Compare the sources, a new conversion and what is stored. Writes nothing."""
    found = Verification()
    if not _has_schema(conn):
        found.structural = [f"{entry.key}: not ingested" for entry in catalog.documents]
        return found
    if pending := _pending(conn):
        found.structural = [f"the schema lacks migrations {pending}: run ingest to apply them"]
        return found
    for entry in catalog.documents:
        try:
            extraction = _extract(entry, root)
        except (CatalogError, ExtractionError) as exc:
            found.hashes.append(f"{entry.key}: {exc}")
            continue
        with conn.transaction():
            stored = _stored_document(conn, entry)
            if stored is None:
                found.structural.append(f"{entry.key}: not ingested")
                continue
            if reason := _difference(conn, entry, stored, content_sha256(extraction.elements)):
                metadata = reason.startswith("CATALOG_METADATA")
                (found.structural if metadata else found.hashes).append(f"{entry.key}: {reason}")
            elements = stored_elements(conn, entry)
            counts = (
                len(elements),
                sum(e.element_type == "TABLE" for e in elements),
                sum(e.element_type == "CELL" for e in elements),
            )
            if counts != (stored["element_count"], stored["table_count"], stored["cell_count"]):
                found.structural.append(
                    f"{entry.key}: the stored counts differ from the stored elements"
                )
            if stored["ingestion_status"] == "INGESTED" and extraction.warnings:
                found.completeness.append(
                    f"{entry.key}: INGESTED, but a new conversion reports signs of loss; run "
                    "ingest to record them"
                )
    catalogued = {e.key for e in catalog.documents}
    warnings = pending_warnings(conn)
    counts_by_document = Counter(document for document, _ in warnings)
    query = (
        "SELECT document_id || '/' || document_version, ingestion_status "
        f"FROM {SCHEMA}.documents ORDER BY document_id, document_version"
    )
    for document, status in conn.execute(query).fetchall():
        if document not in catalogued:
            found.structural.append(
                f"{document}: stored but not in the catalogue, so its source cannot be verified"
            )
        if status != "INGESTED":
            found.completeness.append(
                f"{document}: {status}, {counts_by_document[document]} pending warnings"
            )
    found.warnings = [f"{document}: {warning}" for document, warning in warnings]
    return found


def summary(conn: psycopg.Connection) -> list[dict[str, Any]]:
    """One row per stored document version, with its state and element and page counts."""
    if not _has_schema(conn):
        return []
    if pending := _pending(conn):
        raise StoreError(f"the schema lacks migrations {pending}: run ingest to apply them")
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            "SELECT d.document_id, d.document_version, d.application_id, d.document_scope, "
            "d.trust_level, d.document_type, d.verification_status, d.ingestion_status, "
            "d.element_count, d.table_count, d.cell_count, "
            "count(e.element_id) FILTER (WHERE e.page_no IS NOT NULL) AS elements_with_page, "
            "count(e.element_id) FILTER (WHERE e.source_line_start IS NOT NULL) "
            "  AS elements_with_lines, "
            "count(e.element_id) FILTER (WHERE e.trust_level <> d.trust_level "
            "  OR e.application_id IS DISTINCT FROM d.application_id "
            "  OR e.verification_status <> d.verification_status "
            "  OR e.ingestion_status <> d.ingestion_status) AS inheritance_mismatches, "
            "d.source_sha256 "
            f"FROM {SCHEMA}.documents d LEFT JOIN {SCHEMA}.elements e "
            "ON e.document_id = d.document_id AND e.document_version = d.document_version "
            "GROUP BY d.document_id, d.document_version ORDER BY 1, 2"
        )
        return list(cursor)


def last_run(conn: psycopg.Connection) -> tuple[str, str] | None:
    """(run id, status) of the most recent ingestion."""
    if not _has_schema(conn):
        return None
    row = conn.execute(
        f"SELECT run_id::text, status FROM {SCHEMA}.ingestion_runs ORDER BY started_at DESC LIMIT 1"
    ).fetchone()
    return (row[0], row[1]) if row else None
