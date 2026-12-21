"""Load the two SYNTHETIC registers into ``documents`` and ``chunks``.

    uv run --no-sync --env-file .env python -m financial_ai_copilot.ingest_regulatory

An explicit action: it never runs when the graph starts. It reads only
``docs/regulatory_synthetic/SOURCE_REGISTER.csv`` and
``docs/regulatory_synthetic/PROVISION_REGISTER.csv`` (invented demonstration data: every identifier
must carry the ``SRC-SYN-`` / ``PRV-SYN-`` prefix, so a real register is rejected by the contract).
Before connecting it validates their contract and cross-checks them against the synthetic
suitability register (referential integrity), and it writes everything in one transaction:

* idempotent upserts keyed by ``source_id`` and ``provision_id`` (unchanged rows are not
  touched, so a second run reports only "unchanged");
* rows no longer present in the registers are not deleted: they are kept for audit and marked
  ``NOT_IN_CURRENT_REGISTER`` (never eligible);
* it never reads or writes ``applications``.

If a register breaks the contract, nothing is written and the error is shown.
"""

import sys
from collections.abc import Iterable
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from financial_ai_copilot.db_setup import apply_schema
from financial_ai_copilot.grounding_policy import (
    GroundingRegistryError,
    check_registry_consistency,
    default_classification,
)
from financial_ai_copilot.postgres_repository import DatabaseConfigError, conninfo_from_env
from financial_ai_copilot.regulatory_registry import (
    NOT_IN_CURRENT_REGISTER,
    ProvisionChunk,
    RegisterContractError,
    RegisterSnapshot,
    SourceEntry,
    load_registers,
)

UPSERT_DOCUMENT_SQL = """
INSERT INTO documents AS current (
    source_id, short_name, official_title, issuer, number, resolution_date, publication_date,
    effective_from, effective_to, mvp_applicability, url_primary, verification_status,
    used_as_grounding, source_controls_passed, register_row, content_sha256, register_sha256)
VALUES (
    %(source_id)s, %(short_name)s, %(official_title)s, %(issuer)s, %(number)s,
    %(resolution_date)s, %(publication_date)s, %(effective_from)s, %(effective_to)s,
    %(mvp_applicability)s, %(url_primary)s, %(verification_status)s, %(used_as_grounding)s,
    %(source_controls_passed)s, %(register_row)s, %(content_sha256)s, %(register_sha256)s)
ON CONFLICT (source_id) DO UPDATE SET
    short_name = EXCLUDED.short_name,
    official_title = EXCLUDED.official_title,
    issuer = EXCLUDED.issuer,
    number = EXCLUDED.number,
    resolution_date = EXCLUDED.resolution_date,
    publication_date = EXCLUDED.publication_date,
    effective_from = EXCLUDED.effective_from,
    effective_to = EXCLUDED.effective_to,
    mvp_applicability = EXCLUDED.mvp_applicability,
    url_primary = EXCLUDED.url_primary,
    verification_status = EXCLUDED.verification_status,
    used_as_grounding = EXCLUDED.used_as_grounding,
    source_controls_passed = EXCLUDED.source_controls_passed,
    register_row = EXCLUDED.register_row,
    content_sha256 = EXCLUDED.content_sha256,
    register_sha256 = EXCLUDED.register_sha256,
    updated_at = now()
WHERE current.content_sha256 IS DISTINCT FROM EXCLUDED.content_sha256
   OR current.source_controls_passed IS DISTINCT FROM EXCLUDED.source_controls_passed
RETURNING (xmax = 0) AS inserted
"""

UPSERT_CHUNK_SQL = """
INSERT INTO chunks AS current (
    chunk_id, provision_id, source_id, provision_ref, content, content_type, regulatory_role,
    subject_scope, text_verification, status_at_cutoff, mvp_applicability, effective_from,
    effective_to, effective_date_basis, effective_from_date, effective_to_date, source_integrity,
    evidence_url, evidence_location, used_as_grounding, reference_date, grounding_eligible,
    exclusion_reasons, register_row, content_sha256, register_sha256)
VALUES (
    %(chunk_id)s, %(provision_id)s, %(source_id)s, %(provision_ref)s, %(content)s,
    %(content_type)s, %(regulatory_role)s, %(subject_scope)s, %(text_verification)s,
    %(status_at_cutoff)s, %(mvp_applicability)s, %(effective_from)s, %(effective_to)s,
    %(effective_date_basis)s, %(effective_from_date)s, %(effective_to_date)s,
    %(source_integrity)s, %(evidence_url)s, %(evidence_location)s, %(used_as_grounding)s,
    %(reference_date)s, %(grounding_eligible)s, %(exclusion_reasons)s, %(register_row)s,
    %(content_sha256)s, %(register_sha256)s)
ON CONFLICT (provision_id) DO UPDATE SET
    source_id = EXCLUDED.source_id,
    provision_ref = EXCLUDED.provision_ref,
    content = EXCLUDED.content,
    content_type = EXCLUDED.content_type,
    regulatory_role = EXCLUDED.regulatory_role,
    subject_scope = EXCLUDED.subject_scope,
    text_verification = EXCLUDED.text_verification,
    status_at_cutoff = EXCLUDED.status_at_cutoff,
    mvp_applicability = EXCLUDED.mvp_applicability,
    effective_from = EXCLUDED.effective_from,
    effective_to = EXCLUDED.effective_to,
    effective_date_basis = EXCLUDED.effective_date_basis,
    effective_from_date = EXCLUDED.effective_from_date,
    effective_to_date = EXCLUDED.effective_to_date,
    source_integrity = EXCLUDED.source_integrity,
    evidence_url = EXCLUDED.evidence_url,
    evidence_location = EXCLUDED.evidence_location,
    used_as_grounding = EXCLUDED.used_as_grounding,
    reference_date = EXCLUDED.reference_date,
    grounding_eligible = EXCLUDED.grounding_eligible,
    exclusion_reasons = EXCLUDED.exclusion_reasons,
    register_row = EXCLUDED.register_row,
    content_sha256 = EXCLUDED.content_sha256,
    register_sha256 = EXCLUDED.register_sha256,
    updated_at = now()
WHERE current.content_sha256 IS DISTINCT FROM EXCLUDED.content_sha256
   OR current.grounding_eligible IS DISTINCT FROM EXCLUDED.grounding_eligible
   OR current.exclusion_reasons IS DISTINCT FROM EXCLUDED.exclusion_reasons
RETURNING (xmax = 0) AS inserted
"""

MARK_STALE_CHUNKS_SQL = """
UPDATE chunks
SET grounding_eligible = false,
    exclusion_reasons = ARRAY[%(reason)s]::text[],
    updated_at = now()
WHERE NOT (provision_id = ANY(%(provision_ids)s))
  AND exclusion_reasons IS DISTINCT FROM ARRAY[%(reason)s]::text[]
"""

MARK_STALE_DOCUMENTS_SQL = """
UPDATE documents
SET source_controls_passed = false, updated_at = now()
WHERE NOT (source_id = ANY(%(source_ids)s)) AND source_controls_passed
"""


def _document_params(source: SourceEntry, register_sha256: str) -> dict[str, Any]:
    row = source.row
    return {
        "source_id": source.source_id,
        "short_name": row["short_name"],
        "official_title": row["official_title"],
        "issuer": row["issuer"],
        "number": row["number"],
        "resolution_date": row["resolution_date"],
        "publication_date": row["publication_date"],
        "effective_from": row["effective_from"],
        "effective_to": row["effective_to"],
        "mvp_applicability": row["mvp_applicability"],
        "url_primary": source.url_primary,
        "verification_status": row["verification_status"],
        "used_as_grounding": source.used_as_grounding,
        "source_controls_passed": source.source_controls_passed,
        "register_row": Jsonb(row),
        "content_sha256": source.content_sha256,
        "register_sha256": register_sha256,
    }


def _chunk_params(chunk: ProvisionChunk, register_sha256: str) -> dict[str, Any]:
    row = chunk.row
    return {
        "chunk_id": chunk.chunk_id,
        "provision_id": chunk.provision_id,
        "source_id": chunk.source_id,
        "provision_ref": row["provision_ref"],
        "content": chunk.content,
        "content_type": chunk.content_type,
        "regulatory_role": row["regulatory_role"],
        "subject_scope": row["subject_scope"],
        "text_verification": row["text_verification"],
        "status_at_cutoff": row["status_at_cutoff"],
        "mvp_applicability": row["mvp_applicability"],
        "effective_from": row["effective_from"],
        "effective_to": row["effective_to"],
        "effective_date_basis": row["effective_date_basis"],
        "effective_from_date": chunk.effective_from_date,
        "effective_to_date": chunk.effective_to_date,
        "source_integrity": row["source_integrity"],
        "evidence_url": chunk.evidence_url,
        "evidence_location": row["evidence_location"],
        "used_as_grounding": chunk.used_as_grounding,
        "reference_date": chunk.reference_date,
        "grounding_eligible": chunk.grounding_eligible,
        "exclusion_reasons": list(chunk.exclusion_reasons),
        "register_row": Jsonb(row),
        "content_sha256": chunk.content_sha256,
        "register_sha256": register_sha256,
    }


def _upsert(conn: psycopg.Connection, sql: str, params: Iterable[dict[str, Any]]) -> dict:
    counts = {"inserted": 0, "updated": 0, "unchanged": 0}
    for item in params:
        row = conn.execute(sql, item).fetchone()
        if row is None:
            counts["unchanged"] += 1
        elif row[0]:
            counts["inserted"] += 1
        else:
            counts["updated"] += 1
    return counts


def ingest(conn: psycopg.Connection, snapshot: RegisterSnapshot) -> dict[str, Any]:
    """Write a validated snapshot in one transaction; roll back on any inconsistency."""
    with conn.transaction():
        apply_schema(conn)
        documents = _upsert(
            conn,
            UPSERT_DOCUMENT_SQL,
            (_document_params(s, snapshot.source_register_sha256) for s in snapshot.sources),
        )
        chunks = _upsert(
            conn,
            UPSERT_CHUNK_SQL,
            (_chunk_params(c, snapshot.provision_register_sha256) for c in snapshot.chunks),
        )
        stale_chunks = conn.execute(
            MARK_STALE_CHUNKS_SQL,
            {
                "reason": NOT_IN_CURRENT_REGISTER,
                "provision_ids": [c.provision_id for c in snapshot.chunks],
            },
        ).rowcount
        stale_documents = conn.execute(
            MARK_STALE_DOCUMENTS_SQL, {"source_ids": [s.source_id for s in snapshot.sources]}
        ).rowcount
        stored_eligible = {
            row[0]
            for row in conn.execute(
                "SELECT provision_id FROM chunks WHERE grounding_eligible ORDER BY provision_id"
            )
        }
        expected_eligible = {c.provision_id for c in snapshot.chunks if c.grounding_eligible}
        if stored_eligible != expected_eligible:
            raise RuntimeError("stored eligibility differs from the registers; rolled back")
    return {
        "documents": documents,
        "chunks": chunks,
        "stale_chunks_marked": stale_chunks,
        "stale_documents_marked": stale_documents,
        "stored_eligible": len(stored_eligible),
    }


def _print_report(snapshot: RegisterSnapshot, result: dict[str, Any], totals: dict) -> None:
    summary = snapshot.summary
    print("Ingesta del corpus normativo SINTÉTICO (solo los dos CSV de docs/regulatory_synthetic)")
    print(f"  Fecha de referencia fija: {snapshot.reference_date.isoformat()}")
    print(f"  SOURCE_REGISTER.csv    sha256 {snapshot.source_register_sha256}")
    print(f"  PROVISION_REGISTER.csv sha256 {snapshot.provision_register_sha256}")
    for table in ("documents", "chunks"):
        c = result[table]
        print(
            f"  {table}: {c['inserted']} insertadas, {c['updated']} actualizadas, "
            f"{c['unchanged']} sin cambios"
        )
    print(
        f"  Filas ausentes del registro marcadas como no elegibles: "
        f"{result['stale_chunks_marked']} chunks, {result['stale_documents_marked']} documents"
    )
    print(
        f"  Fuentes: {summary['sources']} ({summary['sources_passing_controls']} superan los "
        f"controles: used_as_grounding=true y VERIFIED/VERIFIED_INDIRECT)"
    )
    print(
        f"  Disposiciones: {summary['provisions']} -> {summary['eligible']} habilitadas como "
        f"fundamento, {summary['excluded']} excluidas (se conservan solo para auditoría)"
    )
    print("  Motivos de exclusión (una disposición puede tener varios):")
    for reason, count in summary["excluded_by_reason"].items():
        print(f"    {reason}: {count}")
    print("  Con used_as_grounding=true en el registro pero excluidas por no poder verificarse:")
    for provision_id, reasons in summary["grounding_true_but_excluded"].items():
        print(f"    {provision_id}: {', '.join(reasons)}")
    print(
        f"  En la base: {totals['documents']} documents, {totals['chunks']} chunks, "
        f"{totals['eligible']} elegibles; applications sin tocar ({totals['applications']} filas)"
    )


def main() -> int:
    try:
        snapshot = load_registers()
        check_registry_consistency(default_classification(), snapshot)
    except RegisterContractError as exc:
        print(f"Contrato de registro incumplido: {exc}. No se escribió nada.", file=sys.stderr)
        return 1
    except GroundingRegistryError as exc:
        print(f"Registro de aptitud incumplido: {exc}. No se escribió nada.", file=sys.stderr)
        return 1
    try:
        conninfo = conninfo_from_env()
    except DatabaseConfigError as exc:
        print(f"Configuración incompleta: {exc}", file=sys.stderr)
        return 1
    try:
        with psycopg.connect(conninfo) as conn:
            result = ingest(conn, snapshot)
            totals = dict(
                zip(
                    ("documents", "chunks", "eligible", "applications"),
                    conn.execute(
                        "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks), "
                        "(SELECT count(*) FROM chunks WHERE grounding_eligible), "
                        "(SELECT count(*) FROM applications)"
                    ).fetchone(),
                    strict=True,
                )
            )
    except (psycopg.Error, RuntimeError) as exc:
        print(f"No se pudo completar la ingesta ({type(exc).__name__}).", file=sys.stderr)
        return 2
    _print_report(snapshot, result, totals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
