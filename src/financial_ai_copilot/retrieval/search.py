"""The four retrieval strategies, with authorization applied in SQL before any ranking.

``AUTHORIZED_SQL`` is the only source of candidates: every ranking query selects from it, so a
unit the analyst may not see is never scored, returned or sent to a provider. It reads the live
document row (state and file) and the V1 assignment table. The identity comes from the
server-built ``AnalystContext``; an ``application_id`` given by the caller only narrows the
search, and only to a file already assigned.

The same filter applies the server-built ``TemporalContext``, which every caller must give: a
policy that is not in force at the reference date is not a candidate, except in ALL_VERSIONS, where
each one is labelled. A unit whose document no longer has the source or content it was built from is
not a candidate either, nor is a policy that fails the integrity check against its canonical source.
When the query asks about another time of the policy, or holds a date that may be about it, and
the context is only the date of the server, no policy is a candidate until the consumer resolves it.
The same when an explicit date does not cover what the query names: the date is kept as given, the
outcome says MISMATCH and no policy is a candidate.

Retrieved text is data. It goes to the reranker as a document and can change nothing else:
filters are bound parameters taken from the context alone. ``trust_level`` and
``verification_status`` travel with every result.
"""

import hashlib
import re
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Any

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row, tuple_row

from financial_ai_copilot.retrieval.boundary import (
    EMBED_QUERY,
    POLICY,
    RERANK,
    EgressDeniedError,
    EgressNotAuthorizedError,
    read_persisted,
)
from financial_ai_copilot.retrieval.config import RetrievalConfig
from financial_ai_copilot.retrieval.integrity import CanonicalSources
from financial_ai_copilot.retrieval.normalize import exact_terms, search_text
from financial_ai_copilot.retrieval.providers import (
    EmbeddingProvider,
    ProviderError,
    Reranker,
    check_rerank,
    check_vectors,
)
from financial_ai_copilot.retrieval.ranking import (
    Candidate,
    Fused,
    Scored,
    order_key,
    reciprocal_rank_fusion,
    top_sections,
)
from financial_ai_copilot.retrieval.store import (
    SCHEMA,
    IndexNotReadyError,
    finish_run,
    start_run,
    vector_literal,
)
from financial_ai_copilot.retrieval.temporal import (
    POLICY_TYPE,
    Availability,
    PolicyAssessment,
    PolicyStatus,
    PolicyVersion,
    TemporalContext,
    TemporalMode,
    assess_policies,
    validity_of,
)
from financial_ai_copilot.retrieval.temporal_signal import TemporalSignal, read_temporal_signal
from financial_ai_copilot.retrieval.vector_integrity import (
    EmbeddingIdentity,
    EmbeddingIntegrityError,
    RetrievalStoreError,
    canonical_vector,
    verify_embeddings,
)
from financial_ai_copilot.tools import APPLICATION_ID_ARGUMENT_PATTERN, AnalystContext

MAX_QUERY_CHARS = 2000


class Strategy(StrEnum):
    LEXICAL = "lexical"
    DENSE = "dense"
    HYBRID = "hybrid"
    RERANK = "rerank"

    @property
    def label(self) -> str:
        return "ABCD"[list(Strategy).index(self)]

    @property
    def needs_embeddings(self) -> bool:
        return self is not Strategy.LEXICAL


class SearchStatus(StrEnum):
    OK = "OK"
    NO_RESULTS = "NO_RESULTS"  # the search ran and nothing authorized matched
    NOT_FOUND_OR_DENIED = "NOT_FOUND_OR_DENIED"  # the requested file is not available
    # The query asks about another time of the policy: what was found holds no policy.
    TEMPORAL_CONTEXT_REQUIRED = "TEMPORAL_CONTEXT_REQUIRED"
    AMBIGUOUS = "AMBIGUOUS"  # a date that may be about the policy: what was found holds no policy
    MISMATCH = "MISMATCH"  # the AS_OF date does not cover what the query names: holds no policy


AUTHORIZED_SQL = f"""
    SELECT u.index_id, u.retrieval_unit_id, u.document_id, u.document_version, u.section_id,
           u.position, u.unit_kind, u.content, u.content_sha256, u.source_sha256,
           d.application_id, d.document_scope, d.trust_level, d.verification_status,
           d.ingestion_status, u.search_vector, u.exact_terms,
           d.document_type, d.effective_from, d.effective_to
      FROM {SCHEMA}.retrieval_units u
      JOIN {SCHEMA}.documents d
        ON d.document_id = u.document_id AND d.document_version = u.document_version
     WHERE u.index_id = %(index_id)s
       AND d.ingestion_status = 'INGESTED'
       AND u.source_sha256 = d.source_sha256
       AND u.document_content_sha256 = d.content_sha256
       AND (%(policies)s OR d.document_type <> '{POLICY_TYPE}')
       AND NOT (d.document_id || '/' || d.document_version = ANY(%(withheld)s::text[]))
       AND (%(all_versions)s OR d.document_type <> '{POLICY_TYPE}'
            OR (d.effective_from IS NOT NULL AND d.effective_from <= %(reference_date)s
                AND (d.effective_to IS NULL OR d.effective_to >= %(reference_date)s)))
       AND (
            (d.document_scope = 'SHARED' AND d.document_type = 'INTERNAL_POLICY'
             AND d.application_id IS NULL)
         OR (d.document_scope = 'APPLICATION' AND EXISTS (
                SELECT 1 FROM public.applications a
                 WHERE a.application_id = d.application_id
                   AND a.assigned_analyst_id = %(analyst_id)s))
       )
       AND (%(application_id)s::text IS NULL OR d.document_scope = 'SHARED'
            OR d.application_id = %(application_id)s)
"""

_CANDIDATE_COLUMNS = f"""
    a.retrieval_unit_id, a.document_id, a.document_version, a.section_id, a.position,
    a.unit_kind, a.content, a.content_sha256, a.source_sha256, a.application_id,
    a.document_scope, a.trust_level, a.verification_status, a.ingestion_status,
    a.document_type, a.effective_from, a.effective_to,
    ARRAY(SELECT x.element_id FROM {SCHEMA}.retrieval_unit_elements x
           WHERE x.index_id = a.index_id AND x.retrieval_unit_id = a.retrieval_unit_id
           ORDER BY x.ordinal) AS element_ids
"""

_ORDER = (
    'ORDER BY score DESC, a.document_id COLLATE "C", a.document_version COLLATE "C", '
    'a.position, a.retrieval_unit_id COLLATE "C" LIMIT %(limit)s'
)

LEXICAL_SQL = """
    WITH authorized AS MATERIALIZED ({authorized}),
    q AS (SELECT {tsquery} AS tsq),
    matched AS (
        SELECT a.*, COALESCE(a.search_vector @@ q.tsq, false) AS text_match,
               ARRAY(SELECT t FROM unnest(a.exact_terms) t WHERE t = ANY(%(terms)s)) AS terms,
               COALESCE({rank}(%(weights)s::float4[], a.search_vector, q.tsq, %(norm)s), 0)
                   AS rank
          FROM authorized a CROSS JOIN q
    )
    SELECT {columns},
           a.rank + %(exact_weight)s * cardinality(a.terms) AS score,
           a.rank AS text_rank, a.terms AS matched_terms,
           ARRAY(SELECT v.lexeme FROM unnest(a.search_vector) v
                  WHERE v.lexeme = ANY(%(lexemes)s)) AS matched_lexemes
      FROM matched a
     WHERE a.text_match OR cardinality(a.terms) > 0
     {order}
"""

VECTOR_SQL = f"""
    WITH authorized AS MATERIALIZED ({AUTHORIZED_SQL})
    SELECT {_CANDIDATE_COLUMNS},
           1 - (e.embedding <=> %(vector)s::vector) AS score
      FROM authorized a
      JOIN {SCHEMA}.retrieval_embeddings e
        ON e.content_sha256 = a.content_sha256 AND e.model = %(model)s
       AND e.input_type = 'search_document' AND e.embedding_space = %(space)s
     {_ORDER}
"""

# Every version in every state: an unusable one still exists. ``stale`` counts the units of this
# index that were built from another source or content than the document holds now.
_POLICIES_SQL = f"""
    SELECT d.document_id, d.document_version, d.effective_from, d.effective_to,
           d.ingestion_status, d.source_sha256,
           (SELECT count(*) FROM {SCHEMA}.retrieval_units u
             WHERE u.index_id = %(index_id)s AND u.document_id = d.document_id
               AND u.document_version = d.document_version
               AND (u.source_sha256 <> d.source_sha256
                    OR u.document_content_sha256 <> d.content_sha256)) AS stale
      FROM {SCHEMA}.documents d
     WHERE d.document_type = '{POLICY_TYPE}'
     ORDER BY 1, 2
"""


def policy_assessment(
    conn: psycopg.Connection,
    temporal: TemporalContext,
    index_id: str,
    sources: CanonicalSources,
) -> PolicyAssessment:
    """Reads only: nothing is corrected, rebuilt or ingested again."""
    rows = conn.execute(_POLICIES_SQL, {"index_id": index_id}).fetchall()
    altered = sources.mismatches({(r[0], r[1]): r[5] for r in rows if r[4] == "INGESTED"})
    versions = []
    for document_id, version, effective_from, effective_to, status, _, stale in rows:
        if status != "INGESTED":
            availability = Availability(status)
        elif stale or (document_id, version) in altered:
            availability = Availability.INTEGRITY_MISMATCH
        else:
            availability = Availability.AVAILABLE
        versions.append(
            PolicyVersion(document_id, version, effective_from, effective_to, availability)
        )
    return assess_policies(versions, temporal)


def _withheld(assessment: PolicyAssessment) -> list[str]:
    """Policies that SQL alone would let through although they fail the integrity check."""
    return [
        f"{v.document_id}/{v.document_version}"
        for v in (*assessment.unavailable, *assessment.excluded)
        if v.availability is Availability.INTEGRITY_MISMATCH
    ]


def _candidate(
    row: dict[str, Any], temporal: TemporalContext, assessment: PolicyAssessment
) -> Candidate:
    computed = ("element_ids", "validity_status")
    values = {name: row[name] for name in Candidate.__dataclass_fields__ if name not in computed}
    status = "NOT_APPLICABLE"
    if row["document_type"] == POLICY_TYPE:
        key = (row["document_id"], row["document_version"])
        status = assessment.validity.get(key) or validity_of(
            row["effective_from"], row["effective_to"], temporal.reference_date
        )
    return Candidate(**values, element_ids=tuple(row["element_ids"]), validity_status=str(status))


def authorized_units(
    conn: psycopg.Connection,
    context: AnalystContext,
    index_id: str,
    application_id: str | None = None,
    *,
    temporal: TemporalContext,
    sources: CanonicalSources | None = None,
) -> list[Candidate]:
    """Everything a search may rank for this analyst at a date: the set before any ranking."""
    params = _filters(context, index_id, application_id, temporal)
    assessment = policy_assessment(conn, temporal, index_id, sources or CanonicalSources())
    params["withheld"] = _withheld(assessment)
    query = (
        f"WITH authorized AS MATERIALIZED ({AUTHORIZED_SQL}) "
        f"SELECT {_CANDIDATE_COLUMNS} FROM authorized a ORDER BY a.retrieval_unit_id"
    )
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(query, params)
        return [_candidate(row, temporal, assessment) for row in cursor]


def _filters(
    context: AnalystContext,
    index_id: str,
    application_id: str | None,
    temporal: TemporalContext,
) -> dict[str, Any]:
    if not isinstance(context, AnalystContext):
        raise TypeError("context must be the server-built AnalystContext")
    if not isinstance(temporal, TemporalContext):
        raise TypeError("temporal must be the server-built TemporalContext")
    _check_text(context.analyst_id, "analyst_id")
    return {
        "index_id": index_id,
        "analyst_id": context.analyst_id,
        "application_id": application_id,
        "all_versions": temporal.mode is TemporalMode.ALL_VERSIONS,
        "reference_date": temporal.reference_date,
        "policies": True,
        "withheld": [],
    }


def _check_text(value: str, name: str) -> None:
    """A text that PostgreSQL or the JSON trace cannot hold is refused before any run exists."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{name} is not valid Unicode text") from None
    if "\x00" in value:
        raise ValueError(f"{name} cannot hold a NUL character")


def tsquery_of(lexemes: list[str]) -> str | None:
    """OR of quoted lexemes. No operator of the query text reaches the tsquery parser."""
    quoted = ["'" + x.replace("\\", "\\\\").replace("'", "''") + "'" for x in lexemes]
    return " | ".join(quoted) or None


def lexical_search(
    conn: psycopg.Connection,
    query: str,
    filters: dict[str, Any],
    config: RetrievalConfig,
    temporal: TemporalContext,
    assessment: PolicyAssessment,
) -> list[Scored]:
    settings = config.lexical
    text = search_text(query)
    lexemes = [
        row[0]
        for row in conn.execute(
            "SELECT lexeme FROM unnest(to_tsvector('spanish'::regconfig, %s))", (text,)
        )
    ]
    if settings.query_mode == "websearch":
        tsquery = "websearch_to_tsquery('spanish'::regconfig, %(text)s)"
    else:
        tsquery = "%(tsquery)s::tsquery"
    statement = LEXICAL_SQL.format(
        authorized=AUTHORIZED_SQL,
        tsquery=tsquery,
        rank=settings.rank_function,  # a Literal of the configuration, never user text
        columns=_CANDIDATE_COLUMNS,
        order=_ORDER,
    )
    params = {
        **filters,
        "text": text,
        "tsquery": tsquery_of(lexemes),
        "lexemes": lexemes,
        "terms": exact_terms(query),
        "weights": [0.0, 0.0, settings.body_weight, settings.heading_weight],  # D, C, B, A
        "norm": settings.rank_normalization,
        "exact_weight": settings.exact_weight,
        "limit": config.max_candidates,
    }
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(statement, params)
        return [
            Scored(
                _candidate(row, temporal, assessment),
                float(row["score"]),
                {
                    "text_rank": float(row["text_rank"]),
                    "matched_lexemes": row["matched_lexemes"],
                    "matched_terms": row["matched_terms"],
                },
            )
            for row in cursor
        ]


def _require_snapshot(conn: psycopg.Connection) -> None:
    """Two statements see the same rows only in one transaction that keeps its snapshot."""
    alone = conn.autocommit and conn.info.transaction_status == TransactionStatus.IDLE
    if not alone:
        with conn.cursor(row_factory=tuple_row) as cursor:
            isolation = cursor.execute("SHOW transaction_isolation").fetchone()[0]
    if alone or isolation not in ("repeatable read", "serializable"):
        raise RetrievalStoreError("vector search needs a REPEATABLE READ transaction")


def vector_search(
    conn: psycopg.Connection,
    vector: list[float],
    identity: EmbeddingIdentity,
    filters: dict[str, Any],
    limit: int,
    temporal: TemporalContext,
    assessment: PolicyAssessment,
    *,
    timed: Callable[[str], AbstractContextManager] = lambda _: nullcontext(),
) -> list[Scored]:
    """Exact cosine search. Fails unless every authorized unit has an intact, comparable vector:
    a partial or altered index must not look like a complete search.

    ``conn`` must be in a REPEATABLE READ transaction, which is checked: what is verified is then
    what is ranked."""
    _require_snapshot(conn)
    with timed("vector_integrity"):
        verify_embeddings(conn, identity, AUTHORIZED_SQL, filters)
    params = {**filters, "model": identity.model, "space": identity.space}
    literal = vector_literal(canonical_vector(vector))
    with timed("vector_sql"), conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(VECTOR_SQL, {**params, "vector": literal, "limit": limit})
        return [
            Scored(
                _candidate(row, temporal, assessment),
                float(row["score"]),
                {"cosine_similarity": float(row["score"])},
            )
            for row in cursor
        ]


@dataclass
class SearchOutcome:
    status: SearchStatus
    strategy: Strategy
    query: str = field(repr=False)  # in memory only: never logged or stored
    ranked: list[Scored] = field(default_factory=list)  # units in rank order, at most 50
    sections: list[tuple[str, Scored]] = field(default_factory=list)  # first five distinct
    candidates_examined: int = 0
    run_id: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)
    temporal: TemporalContext | None = None
    policy_status: PolicyStatus | None = None  # None: nothing was searched
    temporal_signal: TemporalSignal | None = field(default=None, repr=False)  # about time
    policy: PolicyAssessment | None = None  # the versions at the reference date
    dates_describe_data: bool = False  # what the consumer confirmed


def _result_record(
    position: int, section: str, item: Scored, temporal: TemporalContext
) -> dict[str, Any]:
    unit = item.unit
    return {
        "rank": position,
        "section": section,
        "section_id": unit.section_id,
        "score": item.score,
        "retrieval_unit_id": unit.retrieval_unit_id,
        "unit_kind": unit.unit_kind,
        "element_ids": list(unit.element_ids),
        "document_id": unit.document_id,
        "document_version": unit.document_version,
        "source_sha256": unit.source_sha256,
        "content_sha256": unit.content_sha256,
        "application_id": unit.application_id,
        "document_scope": unit.document_scope,
        "trust_level": unit.trust_level,
        "verification_status": unit.verification_status,
        "ingestion_status": unit.ingestion_status,
        "effective_from": unit.effective_from.isoformat() if unit.effective_from else None,
        "effective_to": unit.effective_to.isoformat() if unit.effective_to else None,
        "validity_status": unit.validity_status,
        "temporal_mode": temporal.mode.value,
        "reference_date": temporal.reference_date.isoformat(),
        **recorded_detail(item.detail),
    }


def recorded_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """The words that matched are words of the query: only their number is kept."""
    matched = {"matched_terms": "matched_term_count", "matched_lexemes": "matched_lexeme_count"}
    return {
        matched.get(name, name): len(value) if name in matched else value
        for name, value in detail.items()
    }


class Retriever:
    def __init__(
        self,
        conninfo: str,
        config: RetrievalConfig,
        *,
        embeddings: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sources: CanonicalSources | None = None,
    ) -> None:
        self._conninfo = conninfo
        self.config = config
        self.embeddings = embeddings
        self.reranker = reranker
        self._clock = clock
        self.sources = sources or CanonicalSources()

    def settings(self, strategy: Strategy) -> dict[str, Any]:
        """What identifies a run: configuration, models and providers actually used."""
        value: dict[str, Any] = {
            "strategy": strategy.value,
            "config": self.config.model_dump(),
            "config_sha256": self.config.sha256,
            "index_id": self.config.chunking.index_id,
        }
        if strategy.needs_embeddings and self.embeddings:
            value["embeddings"] = {
                "provider": self.embeddings.name,
                "index_model": self.embeddings.index_model,
                "query_model": self.embeddings.query_model,
                "dimension": self.config.embedding.dimension,
                "input_types": ["search_document", "search_query"],
            }
        if strategy is Strategy.RERANK and self.reranker:
            value["reranker"] = {"provider": self.reranker.name, "model": self.reranker.model}
        return value

    @contextmanager
    def _reading(self):
        with psycopg.connect(self._conninfo) as conn:
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            conn.read_only = True
            yield conn

    @contextmanager
    def _timed(self, timings: dict[str, float], stage: str):
        started = self._clock()
        try:
            yield
        finally:
            timings[stage] = round((self._clock() - started) * 1000, 3)

    def check_ready(self, context: AnalystContext, strategy: Strategy) -> None:
        """Fails before any query if the index cannot serve a strategy for this analyst, at any
        date."""
        everything = TemporalContext.all_versions()
        filters = _filters(context, self.config.chunking.index_id, None, everything)
        with self._reading() as conn:
            self._require_units(conn, filters["index_id"])
            if strategy.needs_embeddings:
                identity = EmbeddingIdentity.of(self.embeddings)
                verify_embeddings(conn, identity, AUTHORIZED_SQL, filters)

    @staticmethod
    def _require_units(conn: psycopg.Connection, index_id: str) -> None:
        exists = conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL", (f"{SCHEMA}.retrieval_units",)
        ).fetchone()[0]
        if (
            not exists
            or not conn.execute(
                f"SELECT EXISTS (SELECT 1 FROM {SCHEMA}.retrieval_units WHERE index_id = %s)",
                (index_id,),
            ).fetchone()[0]
        ):
            raise IndexNotReadyError(f"index {index_id} has no units: run build")

    def search(
        self,
        query: str,
        *,
        context: AnalystContext,
        strategy: Strategy,
        application_id: str | None = None,
        record: bool = True,
        temporal: TemporalContext,
        dates_describe_data: bool = False,
    ) -> SearchOutcome:
        """Errors of a provider or of the index raise; they never become an empty result.
        ``temporal`` is built by the server; ``TemporalContext.current()`` is its usual value.
        ``dates_describe_data`` is the consumer's answer to an AMBIGUOUS outcome: the unclear
        dates of this query describe data, not the policy. No query text can set it."""
        strategy = Strategy(strategy)
        if type(dates_describe_data) is not bool:
            raise TypeError("dates_describe_data must be a bool")
        filters = _filters(context, self.config.chunking.index_id, application_id, temporal)
        if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"the query must have between 1 and {MAX_QUERY_CHARS} characters")
        _check_text(query, "the query")
        if application_id is not None and not re.fullmatch(
            APPLICATION_ID_ARGUMENT_PATTERN, application_id
        ):
            raise ValueError("invalid application_id")
        if strategy.needs_embeddings and self.embeddings is None:
            raise IndexNotReadyError(f"{strategy} needs an embedding provider")
        if strategy is Strategy.RERANK and self.reranker is None:
            raise IndexNotReadyError("rerank needs a reranker")

        trace: dict[str, Any] = {
            # Never the text: a query is free text and may name a real person.
            "query": {
                "sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                "characters": len(query),
            },
            "analyst_id": context.analyst_id,
            "strategy": strategy.value,
            "filters": {
                "ingestion_status": "INGESTED",
                "scope": "SHARED policies, or APPLICATION documents of an assigned file",
                "application_id": application_id,
                "policies": "every version"
                if temporal.mode is TemporalMode.ALL_VERSIONS
                else "in force at the reference date",
            },
            "temporal": temporal.record(),
            "latency_ms": {},
            "billed_units": {},
        }
        outcome = SearchOutcome(SearchStatus.OK, strategy, query, trace=trace, temporal=temporal)
        outcome.dates_describe_data = dates_describe_data
        run_id = None
        if record:
            with psycopg.connect(self._conninfo, autocommit=True) as conn:
                run_id = start_run(conn, "SEARCH", filters["index_id"], self.settings(strategy))
        outcome.run_id = trace["request_id"] = run_id
        started = self._clock()
        try:
            self._run(outcome, filters)
        except BaseException as exc:
            trace["error"] = type(exc).__name__
            if isinstance(exc, ProviderError):
                trace["provider_error"] = {
                    "operation": exc.operation,
                    "type": type(exc).__name__,
                    "billing_known": exc.billed_units is not None,
                }
                if exc.billed_units is not None:
                    trace["billed_units"][exc.operation] = exc.billed_units
            if isinstance(exc, EmbeddingIntegrityError):
                trace["vector_integrity"] = exc.record  # units of this analyst only, no text
            if isinstance(exc, EgressDeniedError | EgressNotAuthorizedError):
                trace.setdefault("egress", {"policy": POLICY})["refused"] = exc.record
            exc.search_trace = trace  # so that an evaluation keeps what was already billed
            self._close(run_id, "FAILED", trace)
            raise
        trace["latency_ms"]["total"] = round((self._clock() - started) * 1000, 3)
        trace["status"] = outcome.status.value
        self._close(run_id, "SUCCEEDED", trace)
        return outcome

    def _close(self, run_id: str | None, status: str, trace: dict[str, Any]) -> None:
        if run_id:
            with psycopg.connect(self._conninfo, autocommit=True) as conn:
                finish_run(conn, run_id, status, trace)

    @staticmethod
    def _require_policies_indexed(
        conn: psycopg.Connection, index_id: str, assessment: PolicyAssessment
    ) -> None:
        """A policy that applies and was ingested after the last build must not be silently
        absent from the results."""
        indexed = set(
            conn.execute(
                f"SELECT document_id, document_version FROM {SCHEMA}.retrieval_units "
                "WHERE index_id = %s AND document_scope = 'SHARED'",
                (index_id,),
            )
        )
        if missing := [
            f"{v.document_id}/{v.document_version}"
            for v in assessment.searchable
            if (v.document_id, v.document_version) not in indexed
        ]:
            raise IndexNotReadyError(f"applicable policies are not indexed: {missing}: run build")

    def _run(self, outcome: SearchOutcome, filters: dict[str, Any]) -> None:
        strategy, config, trace = outcome.strategy, self.config, outcome.trace
        timings: dict[str, float] = trace["latency_ms"]

        with self._reading() as conn:
            allowed = [
                row[0]
                for row in conn.execute(
                    "SELECT application_id FROM public.applications "
                    "WHERE assigned_analyst_id = %s ORDER BY 1",
                    (filters["analyst_id"],),
                )
            ]
            trace["allowed_applications"] = allowed
            requested = filters["application_id"]
            if requested is not None and requested not in allowed:
                outcome.status = SearchStatus.NOT_FOUND_OR_DENIED
                return  # nothing is searched and no provider is called
            self._require_units(conn, filters["index_id"])
            assessment = policy_assessment(
                conn, outcome.temporal, filters["index_id"], self.sources
            )
            self._require_policies_indexed(conn, filters["index_id"], assessment)

        signal = read_temporal_signal(
            outcome.query,
            outcome.temporal,
            assessment.versions_in_scope,
            dates_describe_data=outcome.dates_describe_data,
            superseded=assessment.superseded,
            policy_ids=self.sources.policy_ids(),
        )
        # An unsettled signal is the status of the outcome and of its policy, under the same name.
        outcome.temporal_signal, outcome.policy = signal, assessment
        outcome.policy_status = (
            PolicyStatus(signal.status.value) if signal.context_required else assessment.status
        )
        trace["temporal_signal"] = signal.record()
        trace["policy"] = {
            **assessment.record(),
            "status": outcome.policy_status.value,
            "status_at_reference_date": assessment.status.value,
        }
        if signal.context_required:
            trace["filters"]["policies"] = "withheld until the temporal question is resolved"
            trace["policy"]["withheld_versions"] = trace["policy"]["searched_versions"]
            trace["policy"]["searched_versions"] = []
        filters = {
            **filters,
            "policies": not signal.context_required,
            "withheld": _withheld(assessment),
        }

        vector = None
        if strategy.needs_embeddings:
            provider = self.embeddings
            identity = EmbeddingIdentity.of(provider)
            texts = [outcome.query]
            if boundary := provider.boundary:
                decision = {
                    "operation": EMBED_QUERY,
                    "provider": provider.name,
                    "model": provider.query_model,
                    "decision": "REFUSED",
                }
                trace["egress"] = {"policy": POLICY, "query": decision}
                texts = boundary.release_query(outcome.query)
                decision.update(decision="ALLOWED", authorization="operator, synthetic data egress")
            # Over an index that cannot be used, the query is neither sent nor paid for. What
            # decides is the second verification, in the transaction that ranks.
            with self._timed(timings, "vector_precheck"), self._reading() as conn:
                verify_embeddings(conn, identity, AUTHORIZED_SQL, filters)
            with self._timed(timings, "query_embedding"):
                response = provider.embed(texts, input_type="search_query")
            trace["billed_units"]["embed"] = response.billed_units
            check_vectors(response.vectors, 1)
            vector = canonical_vector(response.vectors[0])
            trace["embedding"] = {
                "index_model": provider.index_model,
                "query_model": response.model,
                "dimension": config.embedding.dimension,
                "input_type": response.input_type,
            }

        lexical: list[Scored] = []
        dense: list[Scored] = []
        with self._reading() as conn:
            if strategy is not Strategy.DENSE:
                with self._timed(timings, "lexical_sql"):
                    lexical = lexical_search(
                        conn, outcome.query, filters, config, outcome.temporal, assessment
                    )
                trace["lexical_candidates"] = len(lexical)
            if vector is not None:
                dense = vector_search(
                    conn,
                    vector,
                    identity,
                    filters,
                    config.max_candidates,
                    outcome.temporal,
                    assessment,
                    timed=partial(self._timed, timings),
                )
                trace["vector_candidates"] = len(dense)

        if strategy is Strategy.LEXICAL:
            ranked = lexical
        elif strategy is Strategy.DENSE:
            ranked = dense
        else:
            with self._timed(timings, "fusion"):
                fused = reciprocal_rank_fusion(lexical, dense, k=config.rrf.k)
            trace["rrf"] = {"k": config.rrf.k, "fused_sections": len(fused)}
            ranked = [f.as_scored() for f in fused][: config.max_candidates]
            if strategy is Strategy.RERANK and fused:
                ranked = self._rerank(outcome, filters, fused)

        outcome.ranked = ranked
        outcome.sections, outcome.candidates_examined = top_sections(ranked)
        if signal.context_required:
            outcome.status = SearchStatus(signal.status.value)
        elif not ranked:
            outcome.status = SearchStatus.NO_RESULTS
        trace.update(
            candidates=len(ranked),
            candidates_examined=outcome.candidates_examined,
            sections_found=len(outcome.sections),
            candidate_budget=config.max_candidates,
            results=[
                _result_record(position, section, item, outcome.temporal)
                for position, (section, item) in enumerate(outcome.sections, 1)
            ],
            ranking=[{"unit": item.unit.retrieval_unit_id, "score": item.score} for item in ranked],
        )

    def _rerank(
        self, outcome: SearchOutcome, filters: dict[str, Any], fused: list[Fused]
    ) -> list[Scored]:
        """Every unit of the fused sections, in fusion order, up to the candidate limit."""
        limit = self.config.rerank.max_candidates
        candidates: list[tuple[Candidate, Fused]] = [
            (unit, section) for section in fused for unit in section.units
        ][:limit]
        documents = [unit.content for unit, _ in candidates]
        if boundary := self.reranker.boundary:
            decision = {
                "operation": RERANK,
                "provider": self.reranker.name,
                "model": self.reranker.model,
                "decision": "REFUSED",
            }
            outcome.trace.setdefault("egress", {"policy": POLICY})["rerank"] = decision
            documents, kept, excluded = self._release(boundary, outcome.query, filters, candidates)
            candidates = [candidates[i] for i in kept]
            decision.update(decision="ALLOWED", released=len(documents), excluded=excluded)
        with self._timed(outcome.trace["latency_ms"], "rerank"):
            response = self.reranker.rerank(outcome.query, documents, top_n=len(documents))
        outcome.trace["billed_units"]["rerank"] = response.billed_units
        check_rerank(response, len(documents), len(documents))
        outcome.trace["rerank"] = {
            "model": response.model,
            "candidates_sent": len(documents),
            "max_candidates": limit,
            "top_n": len(documents),
        }
        ranked = []
        for item in response.items:
            unit, section = candidates[item.index]
            detail = {**section.as_scored().detail, "rerank_score": item.score}
            ranked.append(Scored(unit, item.score, detail))
        return sorted(ranked, key=order_key)

    def _release(
        self,
        boundary,
        query: str,
        filters: dict[str, Any],
        candidates: list[tuple[Candidate, Fused]],
    ):
        """What of the candidates may leave: authorised for this analyst now, and verified
        against the canonical corpus. The reranker sees nothing else and can add nothing."""
        with self._reading() as conn:
            authorized = {
                row[0]
                for row in conn.execute(
                    f"WITH authorized AS MATERIALIZED ({AUTHORIZED_SQL}) "
                    "SELECT retrieval_unit_id FROM authorized",
                    filters,
                )
            }
            review = boundary.review(read_persisted(conn, filters["index_id"]))
        return boundary.release_rerank(query, [u for u, _ in candidates], review, authorized)
