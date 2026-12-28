"""Command line of the V2.1 ingestion (SYNTHETIC documents only).

    uv run --no-sync python -m financial_ai_copilot.ingestion validate
    uv run --no-sync python -m financial_ai_copilot.ingestion convert [--export]
    uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion ingest
    uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion verify
    uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion report

``validate`` and ``convert`` (the dry run) do not connect to a database unless ``--persisted``
asks them to show the stored state too. ``ingest``, ``verify`` and ``report`` use the
``POSTGRES_*`` settings. Exit code: 0 correct and complete, 1 invalid input or settings, 2
database failure, 3 rejected or failed documents or integrity discrepancies, 4 nothing wrong but
some document is NEEDS_REVIEW or BLOCKED.
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import psycopg

from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion.markdown_source import MarkdownSourceError
from financial_ai_copilot.ingestion.model import (
    ExtractionError,
    UnsupportedContentError,
    content_sha256,
)
from financial_ai_copilot.postgres_repository import DatabaseConfigError, conninfo_from_env

DEFAULT_OUTPUT = catalogue.ROOT / "data" / "derived" / "v2_ingestion"


def export(extraction, output: Path) -> None:
    """State, warnings, elements and Docling's representation, for audit. Ignored by Git."""
    entry = extraction.entry
    folder = output / f"{entry.document_id}_v{entry.document_version}"
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "document_id": entry.document_id,
        "document_version": entry.document_version,
        "source_sha256": entry.source_sha256,
        "ingestion_status": extraction.status,
        "warnings": [asdict(w) for w in extraction.warnings],
    }
    (folder / "document.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = (json.dumps(asdict(e), ensure_ascii=False) + "\n" for e in extraction.elements)
    (folder / "elements.jsonl").write_text("".join(lines), encoding="utf-8")
    if extraction.docling is None:  # BLOCKED: no export of an earlier conversion is left behind
        (folder / "docling.json").unlink(missing_ok=True)
    else:
        (folder / "docling.json").write_text(
            json.dumps(extraction.docling, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def _persisted_states() -> dict[str, str]:
    """Stored state and number of pending warnings of each document, from the database."""
    from financial_ai_copilot.ingestion import store

    with psycopg.connect(conninfo_from_env(), autocommit=True) as conn:
        counts = Counter(document for document, _ in store.pending_warnings(conn))
        states = {}
        for row in store.summary(conn):
            key = f"{row['document_id']}/{row['document_version']}"
            states[key] = f"{row['ingestion_status']} ({counts[key]} avisos)"
        return states


def _stored_column(states: dict[str, str] | None, key: str) -> str:
    return "" if states is None else f" guardado={states.get(key, 'no ingerido')}"


def _validate(catalog: catalogue.Catalog, root: Path, states: dict[str, str] | None) -> int:
    errors, notes = [], []
    for entry in catalog.documents:
        try:
            data = catalogue.read_source(entry, root)
            notes += catalogue.header_differences(entry, data)
            state = "OK"
        except catalogue.CatalogError as exc:
            errors.append(str(exc))
            state = "ERROR"
        print(
            f"  {state:5} {entry.key:20} {entry.source_format:8} {entry.document_scope:11} "
            f"{entry.application_id or '-':12} {entry.trust_level:9} "
            f"{entry.verification_status:14} {entry.source_sha256}"
            f"{_stored_column(states, entry.key)}"
        )
    for note in notes:
        print(f"Aviso: {note}")
    for error in errors:
        print(f"ERROR {error}", file=sys.stderr)
    print(f"Catálogo: {len(catalog.documents)} documentos, {len(errors)} con error.")
    print("validate comprueba catálogo y hashes, no la completitud de la extracción.")
    return 1 if errors else 0


def _convert(
    catalog: catalogue.Catalog,
    root: Path,
    output: Path | None,
    states: dict[str, str] | None,
) -> int:
    from financial_ai_copilot.ingestion.conversion import blocked, convert

    totals: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    failed = 0
    for entry in catalog.documents:
        try:
            data = catalogue.read_source(entry, root)
            try:
                extraction = convert(entry, data)
            except (UnsupportedContentError, MarkdownSourceError, UnicodeDecodeError) as exc:
                extraction = blocked(entry, exc)
        except (catalogue.CatalogError, ExtractionError) as exc:
            print(f"  ERROR {entry.key}: {exc}", file=sys.stderr)
            failed += 1
            continue
        counts = Counter(e.element_type for e in extraction.elements)
        totals += counts
        statuses[extraction.status] += 1
        pages = sorted({e.page_no for e in extraction.elements if e.page_no})
        print(
            f"  {entry.key:20} {extraction.status:12} elementos={len(extraction.elements):3} "
            f"tablas={counts['TABLE']} celdas={counts['CELL']:3} "
            f"páginas={pages or 'sin paginación'} "
            f"comentarios_omitidos={extraction.ignored_comments} "
            f"sha256_extracción={content_sha256(extraction.elements)[:12]}"
            f"{_stored_column(states, entry.key)}"
        )
        for warning in extraction.warnings:
            print(f"    Aviso {entry.key}: {warning}")
        if output:
            export(extraction, output)
    print(f"Total: {sum(totals.values())} elementos {dict(sorted(totals.items()))}")
    print(f"Estados previstos: {dict(sorted(statuses.items()))}; errores: {failed}")
    print(f"Sin escritura en base de datos. Exportado: {output or 'nada (usa --export)'}")
    if failed:
        return 3
    return 4 if statuses["NEEDS_REVIEW"] + statuses["BLOCKED"] else 0


def _ingest(conn, catalog: catalogue.Catalog, root: Path, output: Path) -> int:
    from financial_ai_copilot.ingestion import store

    report = store.ingest(conn, catalog, root, lambda x: export(x, output))
    for r in report.results:
        print(
            f"  {r.outcome:9} {r.document:20} {r.status or '-':12} elementos={r.elements:3} "
            f"{r.reason or ''}"
        )
        for warning in r.warnings:
            print(f"    Aviso {r.document}: {warning}")
    print(
        f"Ejecución {report.run_id}: {report.status}; procesados {report.count('PROCESSED')}, "
        f"omitidos {report.count('SKIPPED')}, rechazados {report.count('REJECTED')}, fallidos "
        f"{report.count('FAILED')}"
    )
    review, blocked = report.count_status("NEEDS_REVIEW"), report.count_status("BLOCKED")
    print(
        f"Estados: INGESTED {report.count_status('INGESTED')}, NEEDS_REVIEW {review}, "
        f"BLOCKED {blocked}"
    )
    if report.count("REJECTED") + report.count("FAILED"):
        return 3
    return 4 if review + blocked else 0


def _verify(conn, catalog: catalogue.Catalog, root: Path) -> int:
    from financial_ai_copilot.ingestion import store

    found = store.verify(conn, catalog, root)
    sections = (
        ("1. Integridad estructural", "DISCREPANCIA", found.structural),
        ("2. Integridad de fuentes y hashes", "DISCREPANCIA", found.hashes),
        ("3. Completitud de la extracción", "INCOMPLETO", found.completeness),
        ("4. Advertencias pendientes", "PENDIENTE", found.warnings),
    )
    for title, label, items in sections:
        print(f"{title}: {len(items)}")
        for item in items:
            print(f"  {label} {item}")
    complete = "completa" if found.complete else "INCOMPLETA"
    print(
        f"Verificación: {len(catalog.documents)} documentos del catálogo, "
        f"{len(found.integrity)} discrepancias de integridad; extracción {complete}."
    )
    if found.integrity:
        return 3
    return 0 if found.complete else 4


def _report(conn) -> int:
    from financial_ai_copilot.ingestion import store

    rows = store.summary(conn)
    warnings = store.pending_warnings(conn)
    for row in rows:
        key = f"{row['document_id']}/{row['document_version']}"
        print(
            f"  {key}: {row['ingestion_status']}; {row['element_count']} elementos, "
            f"{row['table_count']} tablas, {row['cell_count']} celdas; "
            f"{row['application_id'] or 'compartido'}, {row['trust_level']}, "
            f"{row['verification_status']}; con página {row['elements_with_page']}, con líneas "
            f"{row['elements_with_lines']}; herencia incorrecta {row['inheritance_mismatches']}"
        )
        for document, warning in warnings:
            if document == key:
                print(f"    Aviso {key}: {warning}")
    statuses = Counter(r["ingestion_status"] for r in rows)
    print(
        f"Total: {len(rows)} documentos, {sum(r['element_count'] for r in rows)} "
        f"elementos, {sum(r['table_count'] for r in rows)} tablas, "
        f"{sum(r['cell_count'] for r in rows)} celdas."
    )
    print(
        f"Estados: INGESTED {statuses['INGESTED']}, NEEDS_REVIEW {statuses['NEEDS_REVIEW']}, "
        f"BLOCKED {statuses['BLOCKED']}"
    )
    by_code = Counter(w.code for _, w in warnings)
    print(f"Advertencias pendientes por tipo: {dict(sorted(by_code.items())) or 'ninguna'}")
    run = store.last_run(conn)
    print(f"Última ejecución: {f'{run[0]} {run[1]}' if run else 'ninguna'}")
    return 0


def _with_database(command: str, catalog: catalogue.Catalog, root: Path, output: Path) -> int:
    from financial_ai_copilot.ingestion import store

    with psycopg.connect(conninfo_from_env(), autocommit=True) as conn:
        if command == "ingest":
            code = _ingest(conn, catalog, root, output)
        elif command == "verify":
            code = _verify(conn, catalog, root)
        else:
            code = _report(conn)
        vector = store.pgvector_version(conn)
        missing = "NO DISPONIBLE: sin instalar o sin permiso (migración 002 bloqueada)"
        print(f"pgvector: {vector or missing}")
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="financial_ai_copilot.ingestion", description=__doc__)
    parser.add_argument("command", choices=("validate", "convert", "ingest", "verify", "report"))
    parser.add_argument("--catalog", type=Path, default=catalogue.DEFAULT_CATALOG)
    parser.add_argument("--root", type=Path, default=catalogue.ROOT, help="base of source_path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="derived files")
    parser.add_argument("--export", action="store_true", help="convert: also write the files")
    parser.add_argument(
        "--persisted",
        action="store_true",
        help="validate, convert: also show the stored state (reads the database)",
    )
    options = parser.parse_args(argv)
    try:
        catalog = catalogue.load_catalog(options.catalog)
        if options.command in ("validate", "convert"):
            states = _persisted_states() if options.persisted else None
            if options.command == "validate":
                return _validate(catalog, options.root, states)
            output = options.output if options.export else None
            return _convert(catalog, options.root, output, states)
        return _with_database(options.command, catalog, options.root, options.output)
    except (catalogue.CatalogError, DatabaseConfigError) as exc:
        print(f"Configuración o catálogo no válidos: {exc}", file=sys.stderr)
        return 1
    except (psycopg.Error, RuntimeError) as exc:
        # Only the class of a database error: its text may carry connection settings.
        detail = type(exc).__name__ if isinstance(exc, psycopg.Error) else str(exc)
        print(f"No se pudo completar la operación ({detail}).", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
