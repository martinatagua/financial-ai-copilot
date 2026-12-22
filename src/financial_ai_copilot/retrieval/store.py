"""Persistence of the retrieval layer: migrations, run records, units and embeddings.

Migrations 006 and 007 are recorded in ``v2_ingestion.schema_migrations`` with the ingestion's
own. 007 needs pgvector: without it, lexical search works and vector search reports that the
index is not ready. All functions that write take an autocommit connection.
"""

import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from financial_ai_copilot.ingestion import store as ingestion_store
from financial_ai_copilot.ingestion.catalog import sha256_bytes
from financial_ai_copilot.ingestion.model import ELEMENT_FIELDS, Element, content_sha256
from financial_ai_copilot.retrieval import NORMALIZER_VERSION, SERIALIZER_VERSION
from financial_ai_copilot.retrieval.boundary import (
    EgressDeniedError,
    EgressNotAuthorizedError,
    read_persisted,
)
from financial_ai_copilot.retrieval.chunking import Unit, build_units
from financial_ai_copilot.retrieval.config import DIMENSION, RetrievalConfig
from financial_ai_copilot.retrieval.normalize import exact_terms, search_text
from financial_ai_copilot.retrieval.providers import (
    EmbeddingProvider,
    IncompatibleModelError,
    ProviderError,
    check_compatible,
    check_vectors,
)

SCHEMA = ingestion_store.SCHEMA
MIGRATIONS = (("006_retrieval_units", None), ("007_retrieval_embeddings", "vector"))


class RetrievalStoreError(RuntimeError):
    """The database cannot be used for retrieval."""


class IndexNotReadyError(RetrievalStoreError):
    """Units or embeddings are missing. Never reported as an empty result."""


def _sql(name: str) -> str:
    package = resources.files("financial_ai_copilot.retrieval")
    return package.joinpath("migrations", f"{name}.sql").read_text("utf-8")


def _exists(conn: psycopg.Connection, table: str) -> bool:
    return conn.execute("SELECT to_regclass(%s) IS NOT NULL", (f"{SCHEMA}.{table}",)).fetchone()[0]


def apply_migrations(conn: psycopg.Connection) -> dict[str, str]:
    """APPLIED, ALREADY_APPLIED or BLOCKED. The ingestion schema must already be complete."""
    states: dict[str, str] = {}
    with conn.transaction():
        conn.execute(f"SELECT pg_advisory_xact_lock({ingestion_store.LOCK_KEY})")
        if not _exists(conn, "schema_migrations"):
            raise RetrievalStoreError("no ingestion schema: run the V2.1 ingestion first")
        applied = dict(conn.execute(f"SELECT name, sha256 FROM {SCHEMA}.schema_migrations"))
        required = [n for n, extension in ingestion_store.MIGRATIONS if not extension]
        if missing := [n for n in required if n not in applied]:
            raise RetrievalStoreError(f"the ingestion schema lacks migrations {missing}")
        for name, extension in MIGRATIONS:
            sql = _sql(name)
            digest = sha256_bytes(sql.encode("utf-8"))
            if name in applied:
                if applied[name] != digest:
                    raise RetrievalStoreError(f"migration {name} changed after being applied")
                states[name] = "ALREADY_APPLIED"
                continue
            if extension and not ingestion_store.pgvector_version(conn):
                states[name] = "BLOCKED"
                continue
            conn.execute(sql)
            conn.execute(
                f"INSERT INTO {SCHEMA}.schema_migrations (name, sha256) VALUES (%s, %s)",
                (name, digest),
            )
            states[name] = "APPLIED"
    return states


# --------------------------------------------------------------------------- runs


def start_run(
    conn: psycopg.Connection, run_type: str, index_id: str | None, config: dict[str, Any]
) -> str:
    run_id = str(uuid.uuid4())
    conn.execute(
        f"INSERT INTO {SCHEMA}.retrieval_runs (run_id, run_type, status, index_id, config) "
        "VALUES (%s, %s, 'RUNNING', %s, %s)",
        (run_id, run_type, index_id, Jsonb(config)),
    )
    return run_id


def finish_run(conn: psycopg.Connection, run_id: str, status: str, outcome: dict[str, Any]) -> None:
    conn.execute(
        f"UPDATE {SCHEMA}.retrieval_runs SET status = %s, finished_at = clock_timestamp(), "
        "outcome = %s WHERE run_id = %s",
        (status, Jsonb(outcome), run_id),
    )


@contextmanager
def recorded_run(
    conn: psycopg.Connection, run_type: str, index_id: str | None, config: dict[str, Any]
) -> Iterator[tuple[str, dict[str, Any]]]:
    """A run that ends SUCCEEDED, or FAILED with the class of the error. ``outcome`` is filled
    by the caller and stored in both cases."""
    run_id = start_run(conn, run_type, index_id, config)
    outcome: dict[str, Any] = {}
    try:
        yield run_id, outcome
    except BaseException as exc:
        if not conn.closed:
            finish_run(conn, run_id, "FAILED", {**outcome, "error": type(exc).__name__})
        raise
    finish_run(conn, run_id, "SUCCEEDED", outcome)


# --------------------------------------------------------------------------- units


@dataclass
class BuildReport:
    run_id: str
    index_id: str
    documents: dict[str, str] = field(default_factory=dict)  # document -> outcome
    units: int = 0

    def count(self, outcome: str) -> int:
        return Counter(self.documents.values())[outcome]


def _elements(conn: psycopg.Connection, document_id: str, version: str) -> list[Element]:
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            f"SELECT {', '.join(ELEMENT_FIELDS)} FROM {SCHEMA}.elements "
            "WHERE document_id = %s AND document_version = %s ORDER BY sequence_no",
            (document_id, version),
        )
        return [Element(**row) for row in cursor]


def _insert_unit(
    conn: psycopg.Connection, index_id: str, unit: Unit, document_hash: str, run_id: str
) -> None:
    values = {
        "index_id": index_id,
        "retrieval_unit_id": unit.retrieval_unit_id,
        "document_id": unit.document_id,
        "document_version": unit.document_version,
        "source_sha256": unit.source_sha256,
        "application_id": unit.application_id,
        "document_scope": unit.document_scope,
        "trust_level": unit.trust_level,
        "verification_status": unit.verification_status,
        "ingestion_status": unit.ingestion_status,
        "section_id": unit.section_id,
        "section_path": unit.section_path,
        "unit_kind": unit.unit_kind,
        "chunk_index": unit.chunk_index,
        "position": unit.position,
        "content": unit.content,
        "content_sha256": unit.content_sha256,
        "structure": None if unit.structure is None else Jsonb(unit.structure),
        "document_content_sha256": document_hash,
        "heading_search": search_text(unit.heading),
        "body_search": search_text(unit.body),
        "exact_terms": exact_terms(unit.content),
        "run_id": run_id,
    }
    conn.execute(
        f"INSERT INTO {SCHEMA}.retrieval_units ({', '.join(values)}) "
        f"VALUES ({', '.join(f'%({name})s' for name in values)})",
        values,
    )
    with conn.cursor() as cursor:
        cursor.executemany(
            f"INSERT INTO {SCHEMA}.retrieval_unit_elements (index_id, retrieval_unit_id, "
            "document_id, document_version, element_id, ordinal) VALUES (%s, %s, %s, %s, %s, %s)",
            [
                (
                    index_id,
                    unit.retrieval_unit_id,
                    unit.document_id,
                    unit.document_version,
                    element_id,
                    ordinal,
                )
                for ordinal, element_id in enumerate(unit.element_ids)
            ],
        )


def _searchable(conn: psycopg.Connection, units: list[Unit]) -> set[tuple[str, str, str, str]]:
    """What build would store to be searched, in the form the database returns it."""
    return {
        (
            unit.retrieval_unit_id,
            search_text(unit.heading),
            search_text(unit.body),
            conn.execute("SELECT (%s::text[])::text", (exact_terms(unit.content),)).fetchone()[0],
        )
        for unit in units
    }


def _build_document(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    index_id: str,
    document_id: str,
    version: str,
    run_id: str,
) -> tuple[str, int]:
    """(outcome, units of the document). One transaction per document."""
    with conn.transaction():
        conn.execute(f"SELECT pg_advisory_xact_lock({ingestion_store.LOCK_KEY})")
        status, document_hash = conn.execute(
            f"SELECT ingestion_status, content_sha256 FROM {SCHEMA}.documents "
            "WHERE document_id = %s AND document_version = %s",
            (document_id, version),
        ).fetchone()
        if status != "INGESTED":  # not fully read: it is not sent to any index or provider
            return f"EXCLUDED_{status}", 0
        elements = _elements(conn, document_id, version)
        if content_sha256(elements) != document_hash:
            # What was built from them can no longer be trusted, in any index.
            conn.execute(
                f"DELETE FROM {SCHEMA}.retrieval_units "
                "WHERE document_id = %s AND document_version = %s",
                (document_id, version),
            )
            return "FAILED_ELEMENTS_DO_NOT_MATCH_THEIR_HASH", 0
        units = build_units(elements, config.chunking)
        # The ids carry the hash of the content; the search columns are compared too, so that a
        # normaliser changed without a new version does not leave stale ones.
        stored = set(
            conn.execute(
                f"SELECT retrieval_unit_id, heading_search, body_search, exact_terms::text "
                f"FROM {SCHEMA}.retrieval_units "
                "WHERE index_id = %s AND document_id = %s AND document_version = %s",
                (index_id, document_id, version),
            ).fetchall()
        )
        if stored == _searchable(conn, units):
            return "SKIPPED", len(units)
        conn.execute(  # explicit invalidation: the unit ids carry the hash of their content
            f"DELETE FROM {SCHEMA}.retrieval_units "
            "WHERE index_id = %s AND document_id = %s AND document_version = %s",
            (index_id, document_id, version),
        )
        for unit in units:
            _insert_unit(conn, index_id, unit, document_hash, run_id)
        return "REPLACED" if stored else "BUILT", len(units)


def build_index(conn: psycopg.Connection, config: RetrievalConfig) -> BuildReport:
    """Units of every INGESTED document. Idempotent: unchanged documents are not rewritten."""
    index_id = config.chunking.index_id
    with recorded_run(conn, "BUILD", index_id, config.model_dump()) as (run_id, outcome):
        report = BuildReport(run_id, index_id)
        conn.execute(
            f"INSERT INTO {SCHEMA}.retrieval_indexes "
            "(index_id, chunking, serializer_version, normalizer_version) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT (index_id) DO NOTHING",
            (
                index_id,
                Jsonb(config.chunking.model_dump()),
                SERIALIZER_VERSION,
                NORMALIZER_VERSION,
            ),
        )
        documents = conn.execute(
            f"SELECT document_id, document_version FROM {SCHEMA}.documents ORDER BY 1, 2"
        ).fetchall()
        for document_id, version in documents:
            result, units = _build_document(conn, config, index_id, document_id, version, run_id)
            report.documents[f"{document_id}/{version}"] = result
            report.units += units
        outcome.update(documents=report.documents, units=report.units)
        if any(o.startswith("FAILED") for o in report.documents.values()):
            raise RetrievalStoreError(f"documents could not be indexed: {report.documents}")
    return report


# --------------------------------------------------------------------------- embeddings


@dataclass
class EmbedReport:
    run_id: str
    model: str
    created: int = 0
    reused: int = 0
    calls: int = 0
    billed_units: dict[str, float] = field(default_factory=dict)
    egress: dict[str, Any] | None = None  # the decision of the data boundary, if external


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vector) + "]"


_EMBEDDABLE = f"""
    SELECT DISTINCT ON (u.content_sha256) u.content_sha256, u.content,
           (SELECT e.embedding_space FROM {SCHEMA}.retrieval_embeddings e
             WHERE e.content_sha256 = u.content_sha256 AND e.model = %(model)s
               AND e.input_type = 'search_document') AS stored_space
      FROM {SCHEMA}.retrieval_units u
      JOIN {SCHEMA}.documents d USING (document_id, document_version)
     WHERE u.index_id = %(index_id)s AND d.ingestion_status = 'INGESTED'
     ORDER BY u.content_sha256
"""


def _add(total: dict[str, float], units: dict[str, float]) -> None:
    for name, value in units.items():
        total[name] = total.get(name, 0) + value


def embed_index(
    conn: psycopg.Connection, config: RetrievalConfig, provider: EmbeddingProvider
) -> EmbedReport:
    """Embeddings the index lacks for the provider's index model. Each answered batch is kept."""
    index_id = config.chunking.index_id
    space = check_compatible(provider.index_model, provider.query_model)
    if not _exists(conn, "retrieval_units"):
        raise IndexNotReadyError("no retrieval units: run build first")
    if not _exists(conn, "retrieval_embeddings"):
        raise IndexNotReadyError("no embeddings table: pgvector is required (migration 007)")
    settings = {**config.model_dump(), "provider": provider.name, "model": provider.index_model}
    with recorded_run(conn, "EMBED", index_id, settings) as (run_id, outcome):
        report = EmbedReport(run_id, provider.index_model)
        rows = conn.execute(
            _EMBEDDABLE, {"model": provider.index_model, "index_id": index_id}
        ).fetchall()
        if not rows:
            raise IndexNotReadyError(f"index {index_id} has no units: run build first")
        if other := {s for _, _, s in rows if s is not None and s != space}:
            # Checked before paying: these rows would neither be searched nor replaced.
            raise IncompatibleModelError(
                f"stored embeddings of {provider.index_model} belong to {sorted(other)}, "
                f"not to {space}"
            )
        pending = [(sha, content) for sha, content, stored in rows if stored is None]
        report.reused = len(rows) - len(pending)
        outcome.update(model=report.model, dimension=DIMENSION, input_type="search_document")
        cleared = None
        if boundary := provider.boundary:
            # The whole index is decided before the first call: no batch goes out of a mixed one.
            review = boundary.review(read_persisted(conn, index_id))
            report.egress = outcome["egress"] = review.record()
            try:
                cleared = boundary.release_documents(review, [sha for sha, _ in pending])
            except (EgressDeniedError, EgressNotAuthorizedError) as exc:
                outcome["egress"]["decision"] = "REFUSED"
                exc.record = outcome["egress"]
                raise
            outcome["egress"]["decision"] = "ALLOWED"
        size = config.embedding.batch_size
        for start in range(0, len(pending), size):
            batch = pending[start : start + size]
            report.calls += 1
            outcome.update(calls=report.calls, billed_units=report.billed_units)
            texts = [c for _, c in batch] if cleared is None else cleared.batch(start, size)
            try:
                response = provider.embed(texts, input_type="search_document")
            except ProviderError as exc:
                _add(report.billed_units, exc.billed_units or {})
                outcome["provider_error"] = {
                    "type": type(exc).__name__,
                    "billing_known": exc.billed_units is not None,
                }
                raise
            _add(report.billed_units, response.billed_units)
            check_vectors(response.vectors, len(batch))
            with conn.transaction(), conn.cursor() as cursor:
                cursor.executemany(
                    f"INSERT INTO {SCHEMA}.retrieval_embeddings (content_sha256, model, "
                    "input_type, provider, embedding_space, dimension, embedding, run_id) "
                    "VALUES (%s, %s, 'search_document', %s, %s, %s, %s::vector, %s) "
                    "ON CONFLICT DO NOTHING",
                    [
                        (
                            sha,
                            provider.index_model,
                            provider.name,
                            space,
                            DIMENSION,
                            vector_literal(vector),
                            run_id,
                        )
                        for (sha, _), vector in zip(batch, response.vectors, strict=True)
                    ],
                )
            report.created += len(batch)
            outcome.update(created=report.created)
        outcome.update(created=report.created, reused=report.reused, calls=report.calls)
    return report
