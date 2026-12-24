"""Persistence of the retrieval layer: migrations, run records, units and embeddings.

Migrations 006 to 008 are recorded in ``v2_ingestion.schema_migrations`` with the ingestion's
own. 007 and 008 need pgvector: without it, lexical search works and vector search reports that
the index is not ready. Vectors are written sealed (see ``vector_integrity.py``). All functions
that write take an autocommit connection.

``embed`` never pays twice on its own. Each text of a batch that was sent and not stored stays
blocked until it has a vector that passes the integrity check, and it is sent again only by a plan
that the operator inspected and confirmed (see ``plan_resend``). The history is only added to: a
later attempt names the batches it repeats, and releases nothing by naming them.
"""

import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from importlib import resources
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from financial_ai_copilot.ingestion import store as ingestion_store
from financial_ai_copilot.ingestion.catalog import sha256_bytes
from financial_ai_copilot.ingestion.model import ELEMENT_FIELDS, Element, content_sha256
from financial_ai_copilot.retrieval import (
    NORMALIZER_VERSION,
    SERIALIZER_VERSION,
    billing,
    ledger,
)
from financial_ai_copilot.retrieval.boundary import (
    EgressDeniedError,
    EgressNotAuthorizedError,
    read_persisted,
)
from financial_ai_copilot.retrieval.chunking import Unit, build_units
from financial_ai_copilot.retrieval.config import DIMENSION, RetrievalConfig, _digest
from financial_ai_copilot.retrieval.normalize import exact_terms, search_text
from financial_ai_copilot.retrieval.providers import (
    EmbeddingProvider,
    IncompatibleModelError,
    ProviderError,
    check_compatible,
    check_vectors,
)
from financial_ai_copilot.retrieval.vector_integrity import (
    INPUT_TYPE,
    DefectiveRow,
    EmbeddingIdentity,
    IndexNotReadyError,
    RetrievalStoreError,
    defective_rows,
    inspect_index,
    require_schema,
    seal,
)

SCHEMA = ingestion_store.SCHEMA
MIGRATIONS = (
    ("006_retrieval_units", None),
    ("007_retrieval_embeddings", "vector"),
    ("008_embedding_integrity", "vector"),
)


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
    conn: psycopg.Connection,
    run_type: str,
    index_id: str | None,
    config: dict[str, Any],
    run_id: str | None = None,
) -> str:
    """``run_id``: only for the run that consumes an authorisation to repeat. The primary key
    refuses a second one."""
    run_id = run_id or str(uuid.uuid4())
    try:
        conn.execute(
            f"INSERT INTO {SCHEMA}.retrieval_runs (run_id, run_type, status, index_id, config) "
            "VALUES (%s, %s, 'RUNNING', %s, %s)",
            (run_id, run_type, index_id, Jsonb(config)),
        )
    except psycopg.errors.UniqueViolation as exc:
        raise ledger.RepeatedEvaluationError(
            f"this authorisation was already consumed by run {run_id}: nothing was sent"
        ) from exc
    return run_id


def finish_run(conn: psycopg.Connection, run_id: str, status: str, outcome: dict[str, Any]) -> None:
    """Closes the running row of this run, and no other: a run that is closed stays as it was."""
    updated = conn.execute(
        f"UPDATE {SCHEMA}.retrieval_runs SET status = %s, finished_at = clock_timestamp(), "
        "outcome = %s WHERE run_id = %s AND status = 'RUNNING'",
        (status, Jsonb(outcome), run_id),
    ).rowcount
    if updated != 1:
        raise ProgressNotSavedError(
            f"run {run_id} is not running or is gone ({updated} rows updated): it was not closed"
        )


@contextmanager
def recorded_run(
    conn: psycopg.Connection,
    run_type: str,
    index_id: str | None,
    config: dict[str, Any],
    run_id: str | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """A run that ends SUCCEEDED, or FAILED with the class of the error. ``outcome`` is filled
    by the caller and stored in both cases."""
    run_id = start_run(conn, run_type, index_id, config, run_id)
    outcome: dict[str, Any] = {}

    def unclosed_run(failure: BaseException) -> None:
        if note := _closing_diagnosis(conn, run_id, run_type, config, outcome):
            failure.add_note(note)

    try:
        yield run_id, outcome
    except BaseException as exc:
        closed = False
        if not conn.closed:
            try:
                finish_run(conn, run_id, "FAILED", {**outcome, "error": type(exc).__name__})
                closed = True
            except ProgressNotSavedError as unclosed:  # must not hide why the run failed
                exc.add_note(str(unclosed))
            except psycopg.Error as unclosed:  # its class only: its text may carry settings
                exc.add_note(f"run {run_id} could not be closed ({type(unclosed).__name__})")
        else:
            exc.add_note(
                f"run {run_id} could not be closed: there is no connection. It stays RUNNING and "
                "this error is not persisted"
            )
        if not closed:
            unclosed_run(exc)
        raise
    try:
        finish_run(conn, run_id, "SUCCEEDED", outcome)
    except BaseException as unclosed:
        unclosed_run(unclosed)
        raise


def _closing_diagnosis(
    conn: psycopg.Connection,
    run_id: str,
    run_type: str,
    config: dict[str, Any],
    outcome: dict[str, Any],
) -> str | None:
    """Of an embed or an evaluation: from what the database holds, or from what this process holds
    if it cannot be read."""
    if run_type not in ("EMBED", "EVALUATE") or "operation" in config:
        return None
    status = None
    if not conn.closed:
        with suppress(psycopg.Error):
            if row := conn.execute(
                f"SELECT status, outcome FROM {SCHEMA}.retrieval_runs WHERE run_id = %s", (run_id,)
            ).fetchone():
                status, outcome = row
    run = ledger.Run(run_id, run_type, status or "RUNNING", config, outcome)
    return ledger.closing_diagnosis(run, status)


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
    calls: int = 0  # batches handed to the provider's adapter
    billed_units: dict[str, float] = field(default_factory=dict)
    billing: dict[str, Any] = field(default_factory=dict)  # ``billing.totals`` of the calls
    missing: int = 0  # units still without a vector: only after a resend
    egress: dict[str, Any] | None = None  # the decision of the data boundary, if external
    planned_calls: int = 0  # batches this run set out to send


@dataclass(frozen=True)
class ResendConfirmation:
    """What the operator repeats from the inspection, and who they are."""

    plan_sha256: str
    target: str
    operator: str
    batches: tuple[str, ...] = ()


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vector) + "]"


def _sealed_row(
    content_sha256: str, identity: EmbeddingIdentity, vector: list[float]
) -> tuple[str, str]:
    """The literal that is inserted and the hash that seals it, from the same float32 values."""
    values, digest = seal(content_sha256, identity, vector)
    return vector_literal(values), digest


# The most calls of an external provider that one embed of the corpus makes.
MAX_CORPUS_CALLS = 1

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


def embed_index(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    provider: EmbeddingProvider,
    *,
    resend: ResendConfirmation | None = None,
    max_calls: int | None = MAX_CORPUS_CALLS,
) -> EmbedReport:
    """Embeddings the index lacks for the provider's index model. Each answered batch is kept.
    What is already stored is verified first: nothing invalid is reused or replaced.

    Every call of an external provider is recorded in the run, saved before it is sent and when it
    ends. Texts of a batch that was sent and not stored are sent again only with ``resend``, which
    sends the texts of the confirmed plan and no other.

    An external provider is called by one paid operation at a time. Without ``resend`` it is not
    called while any charge of the ledger is open, nor more than ``max_calls`` times: a corpus that
    needs more batches than that sends none. A resend is bounded by the batches of its confirmed
    plan and speaks only of those of this model that were not stored: any other open charge stops
    it. Stored vectors of unknown billing stop an embed even with nothing to send."""
    index_id = config.chunking.index_id
    space = check_compatible(provider.index_model, provider.query_model)
    if not conn.autocommit or conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        raise RetrievalStoreError("embed commits as it goes: open an idle autocommit connection")
    if not _exists(conn, "retrieval_units"):
        raise IndexNotReadyError("no retrieval units: run build first")
    require_schema(conn)
    identity = EmbeddingIdentity.of(provider)
    # The identity of the run is compared with that of each vector it wrote.
    settings = {
        **config.model_dump(),
        "provider": provider.name,
        "model": provider.index_model,
        "input_type": INPUT_TYPE,
        "dimension": DIMENSION,
        "parameters": dict(identity.parameters),
        "parameters_sha256": identity.parameters_sha256,
        "sdk_client": getattr(provider, "sdk_settings", None),  # None: in process
    }
    if resend:
        destination = _destination(conn)
        if resend.target != destination.target:  # nothing is written to a database not meant
            raise ResendRefusedError(
                f"--target {resend.target} is not this database ({destination.target}): nothing "
                "was sent"
            )
        # Not "operation": that key marks a run that writes no vectors (vector_integrity).
        settings["resend_plan_sha256"] = resend.plan_sha256
    external = provider.name != "simulated"  # anything else is taken to be paid
    with (
        _embed_lock(conn, identity),
        paid_lock(conn) if external else nullcontext(),
        recorded_run(conn, "EMBED", index_id, settings) as (run_id, outcome),
    ):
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
        stored_now = inspect_index(conn, index_id, identity)
        if stored_now.problems:  # before the boundary and before paying
            outcome["vector_integrity"] = stored_now.record()
            replace(stored_now, missing=()).require(identity)
        pending = [(sha, content) for sha, content, stored in rows if stored is None]
        report.reused = len(rows) - len(pending)
        outcome.update(model=report.model, dimension=DIMENSION, input_type="search_document")
        size = config.embedding.batch_size
        open_now = open_charges(conn) if external else []
        beyond = _beyond_resend(open_now, provider.name, provider.index_model)
        # Stored with vectors by this model, and no one knows what they cost.
        charged = [
            (run, calls)
            for run, calls in beyond
            if run.run_type == "EMBED"
            and (run.config.get("provider"), run.config.get("model"))
            == (provider.name, provider.index_model)
        ]
        if resend is None:
            waiting = {sha for sha, _ in pending}
            listed_batches = blocked_batches(conn, identity, waiting)
            if blocked := [b for b in listed_batches if b["pending_sha256"]]:
                outcome["unreconciled"] = [
                    {k: b[k] for k in ("ref", "batch_state", "sent_at")} for b in blocked
                ]
                listed = ", ".join(f"{b['ref']} ({b['batch_state']})" for b in blocked)
                raise UnreconciledCallsError(
                    f"texts still pending were already sent and are not stored: {listed}. Nothing "
                    "was sent. Inspect them with resend-unreconciled and check the provider's usage"
                )
            ledger.require_reconciled(open_now if pending else charged)
            batches = [(pending[s : s + size], []) for s in range(0, len(pending), size)]
            if external:
                outcome["request_plan"] = {
                    "batch_size": size,
                    "pending_texts": len(pending),
                    "planned_calls": len(batches),
                    "max_calls": max_calls,
                }
                if max_calls is not None and len(batches) > max_calls:
                    raise billing.CallLimitError(
                        f"{len(pending)} texts in batches of {size} need {len(batches)} embed "
                        f"calls and at most {max_calls} is authorised: nothing was sent"
                    )
        else:  # exactly the texts of the confirmed plan, batch by batch
            ledger.require_reconciled(beyond)
            plan = _authorize_resend(conn, config, identity, resend, run_id, outcome)
            contents = {sha: content for sha, content, _ in rows}
            batches, taken = [], set()
            for blocked_batch in plan.batches:
                shas = [s for s in blocked_batch["pending_sha256"] if s not in taken]
                taken.update(shas)
                if shas:
                    repeats = [
                        b["ref"] for b in plan.batches if set(b["pending_sha256"]) & set(shas)
                    ]
                    batches.append(([(sha, contents[sha]) for sha in shas], repeats))
            pending = [item for batch, _ in batches for item in batch]
        report.planned_calls = len(batches)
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
        sent: list[dict[str, Any]] = []  # one record per call of an external provider

        def publish() -> None:
            report.billing = billing.totals(sent)
            report.billed_units = report.billing["billed_units"].get("embed", {})
            outcome.update(
                calls=report.calls,
                provider_calls=sent,
                billing=report.billing,
                billed_units=report.billed_units,
            )
            save_progress(conn, run_id, outcome)

        start = 0
        for batch, resend_of in batches:
            report.calls += 1
            outcome.update(calls=report.calls)
            texts = [c for _, c in batch] if cleared is None else cleared.batch(start, len(batch))
            start += len(batch)
            entry = {
                "batch": report.calls,
                "content_sha256": [sha for sha, _ in batch],  # hashes, never the texts
                "batch_state": NOT_SENT,
            }
            if resend_of:
                entry["resend_of"] = resend_of

            def note(call: billing.ProviderCall, entry: dict[str, Any] = entry) -> None:
                if not any(known is entry for known in sent):  # one record per batch
                    sent.append(entry)
                entry.update(call.record(), batch_state=_batch_state(call))
                publish()  # committed before anything that could fail later

            try:
                with billing.observing(note):
                    response = provider.embed(texts, input_type="search_document")
            except ProviderError as exc:
                outcome["provider_error"] = {
                    "type": type(exc).__name__,
                    "billing_known": exc.billed_units is not None,
                }
                raise
            check_vectors(response.vectors, len(batch))
            values = []
            for (sha, _), vector in zip(batch, response.vectors, strict=True):
                literal, digest = _sealed_row(sha, identity, vector)
                values.append(
                    (
                        sha,
                        identity.model,
                        identity.input_type,
                        identity.provider,
                        identity.space,
                        identity.dimension,
                        literal,
                        run_id,
                        identity.parameters_sha256,
                        digest,
                    )
                )
            recorded = any(known is entry for known in sent)  # False: an in-process provider
            unstored = entry["batch_state"]
            try:
                # The vectors and the record that says they are stored commit together.
                with conn.transaction(), conn.cursor() as cursor:
                    cursor.executemany(
                        f"INSERT INTO {SCHEMA}.retrieval_embeddings (content_sha256, model, "
                        "input_type, provider, embedding_space, dimension, embedding, run_id, "
                        "parameters_sha256, embedding_sha256) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s) "
                        "ON CONFLICT DO NOTHING",
                        values,
                    )
                    outcome.update(created=report.created + len(batch))
                    if recorded:
                        entry["batch_state"] = STORED
                        publish()
            except BaseException:  # rolled back: nothing says it was stored
                entry["batch_state"] = unstored
                outcome.update(created=report.created)
                raise
            report.created += len(batch)
            if recorded and not entry["billing_reported"]:
                # The vectors are stored, so they are not paid again. No other batch is sent.
                raise billing.UnknownBillingError(
                    f"run {run_id}: cohere embed answered batch {report.calls} without a usable "
                    "count of what it billed. Its vectors are stored"
                )
        report.billing = billing.totals(sent)
        outcome.update(
            created=report.created,
            reused=report.reused,
            calls=report.calls,
            billing=report.billing,
            billed_units=report.billed_units,
        )
        written = inspect_index(conn, index_id, identity)  # what was written, read back
        if resend:  # only the plan was sent: an ordinary embed completes the rest
            outcome["units_without_vector"] = report.missing = len(written.missing)
            written = replace(written, missing=())
        written.require(identity)
    return report


# --------------------------------------------------------------------------- discard


class ProgressNotSavedError(RetrievalStoreError):
    """The run could not be updated: nothing may go on as if it had been."""


class UnreconciledCallsError(RetrievalStoreError):
    """An earlier batch with texts still pending was sent and not stored: they are not sent again
    without a confirmed plan."""


class ResendRefusedError(RetrievalStoreError):
    """The confirmation is not of what would be sent here and now. Nothing was sent."""


class EmbedInProgressError(RetrievalStoreError):
    """Another process is embedding for the same provider and model. Nothing was sent."""


class PaidOperationInProgressError(RetrievalStoreError):
    """Another process is embedding, evaluating or reconciling. Nothing was sent."""


class DiscardRefusedError(RetrievalStoreError):
    """The confirmation is not of what would be deleted here and now. Nothing was deleted."""


@dataclass(frozen=True)
class Destination:
    host: str
    port: int
    database: str
    system_identifier: str  # of the PostgreSQL cluster: two servers may share an address
    database_oid: int  # of this database: not of another that had its name

    @property
    def target(self) -> str:
        """What the operator repeats to confirm. No user, no password."""
        return f"{self.host}:{self.port}/{self.database}"


def _destination(conn: psycopg.Connection) -> Destination:
    system, oid = conn.execute(
        "SELECT s.system_identifier::text, d.oid::bigint FROM pg_control_system() s, "
        "pg_database d WHERE d.datname = current_database()"
    ).fetchone()
    return Destination(conn.info.host, conn.info.port, conn.info.dbname, system, oid)


@dataclass(frozen=True)
class DiscardPlan:
    """What a confirmed discard would delete, and where."""

    destination: Destination
    identity: EmbeddingIdentity
    rows: tuple[DefectiveRow, ...]
    stored: int  # every vector of the model, to see how much of it the plan takes

    @property
    def digest(self) -> str:
        return _digest(
            {
                "format": "fac-discard/1",
                "destination": asdict(self.destination),
                "schema": SCHEMA,
                "identity": self.identity.record(),
                "stored": self.stored,
                "rows": [row.record() for row in self.rows],
            }
        )


def _discard_plan(conn: psycopg.Connection, identity: EmbeddingIdentity) -> DiscardPlan:
    """In a transaction of the caller."""
    stored = conn.execute(
        f"SELECT count(*) FROM {SCHEMA}.retrieval_embeddings WHERE model = %s", (identity.model,)
    ).fetchone()[0]
    return DiscardPlan(_destination(conn), identity, tuple(defective_rows(conn, identity)), stored)


def plan_discard(conn: psycopg.Connection, identity: EmbeddingIdentity) -> DiscardPlan:
    """The invalid and orphan vectors of one model, in a read-only snapshot."""
    require_schema(conn)
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        return _discard_plan(conn, identity)


@dataclass(frozen=True)
class DiscardReport:
    plan: DiscardPlan
    deleted: int
    run_id: str


def discard_embeddings(
    conn: psycopg.Connection, identity: EmbeddingIdentity, *, plan_sha256: str, target: str
) -> DiscardReport:
    """Deletes exactly the rows of an inspected plan, or nothing. The one way to replace a vector:
    nothing else removes or rewrites one. Documents, units and sources are not touched."""
    require_schema(conn)
    destination = _destination(conn)
    if target != destination.target:  # nothing is written to a database that was not meant
        raise DiscardRefusedError(
            f"--target {target} is not this database ({destination.target}): nothing was deleted"
        )
    settings = {
        "operation": "DISCARD",
        "provider": identity.provider,
        "model": identity.model,
        "parameters_sha256": identity.parameters_sha256,
        "plan_sha256": plan_sha256,
        "destination": asdict(destination),
    }
    with recorded_run(conn, "EMBED", None, settings) as (run_id, outcome):
        with conn.transaction():
            # Everything the plan is computed from is locked against writes until the deletion
            # is committed: the vectors, the units that use them and the runs that wrote them.
            conn.execute(
                f"LOCK TABLE {SCHEMA}.retrieval_runs, {SCHEMA}.retrieval_units, "
                f"{SCHEMA}.retrieval_embeddings IN SHARE ROW EXCLUSIVE MODE"
            )
            plan = _discard_plan(conn, identity)
            if plan.digest != plan_sha256:
                raise DiscardRefusedError(
                    "this is not the confirmed plan: the vectors, their units or runs, the "
                    "provider or the database differ from the inspection. Nothing was deleted: "
                    "inspect again"
                )
            deleted = 0
            for row in plan.rows:
                deleted += conn.execute(
                    f"DELETE FROM {SCHEMA}.retrieval_embeddings "
                    "WHERE content_sha256 = %s AND model = %s AND input_type = %s",
                    (row.content_sha256, row.model, row.input_type),
                ).rowcount
            if deleted != len(plan.rows):  # rolls back
                raise DiscardRefusedError("not every row of the plan was there: nothing deleted")
        outcome.update(deleted=deleted, rows=[row.record() for row in plan.rows])
    return DiscardReport(plan, deleted, run_id)


def save_progress(conn: psycopg.Connection, run_id: str, outcome: dict[str, Any]) -> None:
    """Keeps what a run has done so far. On an autocommit connection it is committed at once, so
    it outlasts whatever fails later, the connection and the process included. Exactly the running
    row of this run is updated, or this raises."""
    updated = conn.execute(
        f"UPDATE {SCHEMA}.retrieval_runs SET outcome = %s WHERE run_id = %s AND status = 'RUNNING'",
        (Jsonb(outcome), run_id),
    ).rowcount
    if updated != 1:
        raise ProgressNotSavedError(
            f"run {run_id} is not running or is gone ({updated} rows updated): nothing was saved"
        )


# What became of the batch of one call, in ``provider_calls[].batch_state``.
NOT_SENT = "NOT_SENT"
IN_FLIGHT = "IN_FLIGHT"
STORED = "STORED"  # written in the same transaction as its vectors
BILLING_KNOWN_NOT_STORED = "BILLING_KNOWN_NOT_STORED"
BILLING_UNKNOWN_NOT_STORED = "BILLING_UNKNOWN_NOT_STORED"


def _batch_state(call: billing.ProviderCall) -> str:
    """Before its vectors are written: whatever happens next, this is what stays."""
    if not call.sent:
        return NOT_SENT
    if call.status == billing.IN_FLIGHT:
        return IN_FLIGHT
    return BILLING_KNOWN_NOT_STORED if call.billing_determined else BILLING_UNKNOWN_NOT_STORED


# What a text of a blocked batch is now, in a resend plan. All but the first stay blocked.
VECTOR_STORED = "VECTOR_STORED"  # it has a vector of this identity that passes the integrity check
BLOCKED_PENDING = "BLOCKED_PENDING"  # this plan would send it
OUTSIDE_CURRENT_PLAN = "OUTSIDE_CURRENT_PLAN"  # not among what this configuration would embed
IN_LATER_ATTEMPT = "IN_LATER_ATTEMPT"  # listed under the unreconciled attempt that repeated it
VECTOR_UNVERIFIED = "VECTOR_UNVERIFIED"  # stored and failing the check: nothing can send it
TEXT_STATES = (
    VECTOR_STORED,
    BLOCKED_PENDING,
    OUTSIDE_CURRENT_PLAN,
    IN_LATER_ATTEMPT,
    VECTOR_UNVERIFIED,
)


def _stored_vectors(
    conn: psycopg.Connection, identity: EmbeddingIdentity
) -> tuple[set[str], set[str]]:
    """(texts with a vector that passes H3, texts with one that fails it), of any index."""
    stored = {
        sha
        for (sha,) in conn.execute(
            f"SELECT content_sha256 FROM {SCHEMA}.retrieval_embeddings "
            "WHERE model = %s AND input_type = %s",
            (identity.model, identity.input_type),
        )
    }
    # A vector that no unit uses can still be a good one: being an orphan is not a failure here.
    failing = {
        row.content_sha256 for row in defective_rows(conn, identity) if set(row.codes) - {"ORPHAN"}
    }
    return stored - failing, stored & failing


def blocked_batches(
    conn: psycopg.Connection, identity: EmbeddingIdentity, pending: set[str]
) -> list[dict[str, Any]]:
    """Batches that were sent, are not recorded as stored and hold texts without a verified vector.
    The question is asked of each (batch, text): a later attempt releases nothing by naming a
    batch, and only takes over the listing of the texts it holds while it is unreconciled itself.
    ``pending``: the texts that the current configuration would embed."""
    runs = conn.execute(
        f"SELECT run_id::text, outcome -> 'provider_calls', outcome -> 'resend_authorization' "
        f"FROM {SCHEMA}.retrieval_runs WHERE run_type = 'EMBED' AND config ->> 'provider' = %s "
        "AND config ->> 'model' = %s ORDER BY started_at, run_id",
        (identity.provider, identity.model),
    ).fetchall()
    verified, failing = _stored_vectors(conn, identity)
    repeated = {
        (ref, sha)
        for _, calls, _ in runs
        for c in calls or []
        if c["sent"] and c.get("batch_state") != STORED
        for ref in c.get("resend_of", [])
        for sha in c["content_sha256"]
    }
    authorizations: dict[str, list[dict[str, str]]] = {}
    for run_id, _, authorization in runs:
        for ref in (authorization or {}).get("batches", []):
            authorizations.setdefault(ref, []).append(
                {"run_id": run_id} | {k: authorization[k] for k in ("authorized_at", "plan_sha256")}
            )

    def state(ref: str, sha: str) -> str:
        if sha in verified:
            return VECTOR_STORED
        if (ref, sha) in repeated:
            return IN_LATER_ATTEMPT
        if sha in failing:
            return VECTOR_UNVERIFIED
        return BLOCKED_PENDING if sha in pending else OUTSIDE_CURRENT_PLAN

    blocked = []
    for run_id, calls, _ in runs:
        for call in calls or []:
            if not call["sent"] or call.get("batch_state") == STORED:
                continue
            ref = f"{run_id}:{call['batch']}"
            texts = {sha: state(ref, sha) for sha in call["content_sha256"]}
            if set(texts.values()) <= {VECTOR_STORED, IN_LATER_ATTEMPT}:
                continue  # nothing of this batch is blocked here
            blocked.append(
                {
                    "ref": ref,
                    "run_id": run_id,
                    "batch": call["batch"],
                    "call_status": call["status"],
                    "batch_state": call.get("batch_state"),
                    "sent_at": call.get("sent_at"),
                    "billing_reported": call["billing_reported"],
                    "billed_units": call["billed_units"],
                    "resend_of": call.get("resend_of", []),
                    "content_sha256": call["content_sha256"],
                    "texts": texts,
                    "pending_sha256": [s for s, now in texts.items() if now == BLOCKED_PENDING],
                    "authorizations": authorizations.get(ref, []),
                }
            )
    return blocked


@dataclass(frozen=True)
class ResendPlan:
    """The blocked batches, and which of their texts a confirmed resend would send."""

    destination: Destination
    index_id: str
    identity: EmbeddingIdentity
    batches: tuple[dict[str, Any], ...]
    not_selected: tuple[str, ...]  # blocked, and staying so

    @property
    def texts(self) -> int:
        return len({sha for batch in self.batches for sha in batch["pending_sha256"]})

    @property
    def digest(self) -> str:
        return _digest(
            {
                "format": "fac-resend/2",
                "destination": asdict(self.destination),
                "schema": SCHEMA,
                "index_id": self.index_id,
                "identity": self.identity.record(),
                "batches": list(self.batches),
                "texts": self.texts,
            }
        )


def _resend_plan(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    identity: EmbeddingIdentity,
    selection: tuple[str, ...],
) -> ResendPlan:
    """In a transaction of the caller. An empty ``selection`` is every blocked batch."""
    index_id = config.chunking.index_id
    rows = conn.execute(_EMBEDDABLE, {"model": identity.model, "index_id": index_id}).fetchall()
    # Every text of the index, stored or not: what a vector is worth is decided by its check.
    blocked = blocked_batches(conn, identity, {sha for sha, _, _ in rows})
    if unknown := sorted(set(selection) - {b["ref"] for b in blocked}):
        raise ResendRefusedError(
            f"not among the unreconciled batches: {', '.join(unknown)}. Nothing was sent"
        )
    chosen = tuple(b for b in blocked if not selection or b["ref"] in selection)
    left = tuple(b["ref"] for b in blocked if b not in chosen)
    return ResendPlan(_destination(conn), index_id, identity, chosen, left)


def plan_resend(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    identity: EmbeddingIdentity,
    selection: tuple[str, ...] = (),
) -> ResendPlan:
    """The unreconciled batches, in a read-only snapshot."""
    require_schema(conn)
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        return _resend_plan(conn, config, identity, selection)


def _authorize_resend(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    identity: EmbeddingIdentity,
    confirmation: ResendConfirmation,
    run_id: str,
    outcome: dict[str, Any],
) -> ResendPlan:
    """Computes the plan again under a write lock and records the authorisation in this run,
    committed before anything is sent. It says nothing about the bill of the first attempts."""
    with conn.transaction():
        conn.execute(
            f"LOCK TABLE {SCHEMA}.retrieval_runs, {SCHEMA}.retrieval_units, "
            f"{SCHEMA}.retrieval_embeddings IN SHARE ROW EXCLUSIVE MODE"
        )
        plan = _resend_plan(conn, config, identity, confirmation.batches)
        if not plan.texts:
            raise ResendRefusedError("there is no unreconciled text that this plan could send")
        if plan.digest != confirmation.plan_sha256:
            raise ResendRefusedError(
                "this is not the confirmed plan: the batches, the vectors, their state, the "
                "selection or the database differ from the inspection. Nothing was sent: inspect "
                "again"
            )
        sending = [batch for batch in plan.batches if batch["pending_sha256"]]
        outcome["resend_authorization"] = {
            "plan_sha256": plan.digest,
            "authorized_at": datetime.now(UTC).isoformat(),
            "os_user": confirmation.operator,
            "database_user": conn.execute("SELECT session_user").fetchone()[0],
            "target": plan.destination.target,
            "batches": [batch["ref"] for batch in sending],
            "content_sha256": {batch["ref"]: batch["pending_sha256"] for batch in sending},
            "texts": plan.texts,
            "accepted_risk": "the first attempts may have been billed and may be billed again",
        }
        save_progress(conn, run_id, outcome)
    return plan


@contextmanager
def _session_lock(conn: psycopg.Connection, key: str) -> Iterator[bool]:
    """A session lock, without waiting: False if another session holds it. The server releases it
    when the session ends."""
    if not conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()[
        0
    ]:
        yield False
        return
    try:
        yield True
    finally:
        if not conn.closed:
            with suppress(psycopg.Error):  # the session releases it in any case
                conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


def _embed_key(provider: str, model: str) -> str:
    return f"fac-embed/1|{provider}|{model}"


@contextmanager
def _embed_lock(conn: psycopg.Connection, identity: EmbeddingIdentity) -> Iterator[None]:
    """One embed per provider and model in a database, without waiting. A session lock on the
    connection that saves the progress: if it is lost, nothing more can be saved or sent. The
    server releases it when the session ends."""
    with _session_lock(conn, _embed_key(identity.provider, identity.model)) as held:
        if not held:
            raise EmbedInProgressError(
                f"another embed of {identity.provider} {identity.model} is running: nothing was "
                "sent"
            )
        yield


@contextmanager
def paid_lock(conn: psycopg.Connection) -> Iterator[None]:
    """One paid operation per database, without waiting: an embed of an external provider, an
    evaluation or a reconciliation, held from the check of what earlier runs left open until its
    run is closed. ``search`` does not take it."""
    with _session_lock(conn, "fac-paid-calls/1") as held:
        if not held:
            raise PaidOperationInProgressError(
                "another paid operation (embed, evaluation or reconciliation) is running: nothing "
                "was sent"
            )
        yield


@dataclass(frozen=True)
class Reconciliation:
    run_id: str
    calls: tuple[str, ...]  # references of the calls it covers


def open_charges(conn: psycopg.Connection) -> list[tuple[ledger.Run, list[ledger.Call]]]:
    """The embed, DEV and TEST runs with sent calls of unknown billing that no one has
    reconciled."""
    require_schema(conn)
    runs = ledger.history(conn)
    return ledger.unreconciled(runs, ledger.chargeable(runs))


def _beyond_resend(
    found: list[tuple[ledger.Run, list[ledger.Call]]], provider: str, model: str
) -> list[tuple[ledger.Run, list[ledger.Call]]]:
    """The open charges that the confirmation of a resend does not speak of: all but the batches
    of this model that were sent and not stored."""
    kept = []
    for run, calls in found:
        mine = run.run_type == "EMBED" and (
            run.config.get("provider"),
            run.config.get("model"),
        ) == (provider, model)
        if rest := [c for c in calls if not mine or c.record.get("batch_state") == STORED]:
            kept.append((run, rest))
    return kept


def reconcile(
    conn: psycopg.Connection, run_ids: tuple[str, ...], reason: str, operator: str, listing: str
) -> Reconciliation:
    """Records that the operator checked the provider's usage for the unreconciled calls of these
    runs, in a run of its own. No run is rewritten, no amount is recorded and the billing of those
    calls stays unknown. Nothing can be sending meanwhile: the paid lock is held, and the calls
    are read under it. ``listing``: the ``ledger.listing_digest`` of what the operator looked at.
    If the open calls are no longer exactly those, nothing is written."""
    require_schema(conn)
    if not reason.strip() or not run_ids:
        raise ledger.ReconcileRefusedError("a reconciliation names its runs and says why")
    with paid_lock(conn):
        current = open_charges(conn)
        if ledger.listing_digest(current) != listing:
            raise ledger.ReconcileRefusedError(
                "the calls left open are not exactly those of that listing: list them again and "
                "check the provider's usage for what it shows now. Nothing was recorded"
            )
        found = {run.run_id: (run, calls) for run, calls in current}
        if unknown := sorted(set(run_ids) - set(found)):
            raise ledger.ReconcileRefusedError(
                f"no unreconciled calls in: {', '.join(unknown)}. Nothing was recorded"
            )
        chosen = [found[run_id] for run_id in dict.fromkeys(run_ids)]
        settings = {
            "operation": ledger.RECONCILE,
            "reason": reason.strip(),
            "os_user": operator,
            "database_user": conn.execute("SELECT session_user").fetchone()[0],
            "destination": asdict(_destination(conn)),
            "listing_sha256": listing,
        }
        refs = tuple(call.ref for _, calls in chosen for call in calls)
        with recorded_run(conn, "EMBED", None, settings) as (run_id, outcome):
            outcome.update(
                calls=list(refs),
                reconciled_runs=[
                    {
                        "run_id": run.run_id,
                        "kind": ledger.kind(run),
                        "run_type": run.run_type,
                        "status": run.status,
                        "calls": [
                            {"ref": call.ref}
                            | {
                                k: call.record.get(k)
                                for k in ("operation", "status", "sent_at", "billed_units")
                            }
                            for call in calls
                        ],
                    }
                    for run, calls in chosen
                ],
            )
    return Reconciliation(run_id, refs)
