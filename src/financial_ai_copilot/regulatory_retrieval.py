"""Textual retrieval over the ingested regulatory registers (PostgreSQL full-text search).

* Native ``spanish`` configuration; ``plainto_tsquery`` (every term must match, no operators can be
  injected through the text) and ``ts_rank`` rounded to 6 decimals, ordered by rank and then by
  ``provision_id`` in byte order (``COLLATE "C"``), so ties are stable whatever the locale.
* The eligibility and validity filter is part of the SQL and cannot be changed by the query: only
  rows with ``grounding_eligible``, a source that passes the controls, ``IN_FORCE`` and dates
  that cover ``REGULATORY_REFERENCE_DATE`` are returned.
* The number of results is a server constant (``RESULT_LIMIT``); the caller cannot set it.
* Excluded provisions that match are only counted (``excluded_match_count``); their text is never
  returned.
* A database failure raises ``RetrievalUnavailableError``: it is never turned into "no evidence".
* ``get_by_provision_id`` is an additive exact lookup (used only by the server-bound operation
  ``REGULATORY_EFFECTIVE_DATE``): the identifier is a bound parameter validated beforehand, the
  same eligibility predicate applies, there is no rank and no text search, and ``search`` is
  unchanged.
"""

import re
from collections.abc import Callable
from datetime import date
from typing import Literal, Protocol

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict

from financial_ai_copilot.postgres_repository import configure_connection
from financial_ai_copilot.regulatory_registry import (
    CONTENT_TYPE_REGISTRY_SUMMARY,
    CONTENT_TYPE_VERIFIED_LITERAL,
    REGULATORY_REFERENCE_DATE,
)

RESULT_LIMIT = 5
MAX_QUERY_CHARS = 500

QueryStatus = Literal["OK", "NO_SEARCH_TERMS", "QUERY_INVALID"]

_PROVISION_ID = re.compile(r"PRV-[A-Za-z0-9.\-]{1,100}")

COUNT_TERMS_SQL = "SELECT numnode(plainto_tsquery('spanish', %(query)s))"

_ELIGIBLE_PREDICATE = """
    c.grounding_eligible
    AND d.source_controls_passed
    AND c.reference_date = %(reference_date)s
    AND c.status_at_cutoff = 'IN_FORCE'
    AND c.effective_from_date IS NOT NULL
    AND c.effective_from_date <= %(reference_date)s
    AND (c.effective_to_date IS NULL OR c.effective_to_date >= %(reference_date)s)
"""

_PROVISION_COLUMNS = """c.chunk_id, c.provision_id, c.source_id, c.provision_ref, c.content, c.content_type,
       c.regulatory_role, c.subject_scope, c.text_verification, c.status_at_cutoff,
       c.mvp_applicability, c.effective_from, c.effective_to, c.effective_date_basis,
       c.effective_from_date, c.effective_to_date, c.evidence_url, c.evidence_location,
       c.used_as_grounding, c.grounding_eligible, c.reference_date,
       d.short_name AS source_short_name, d.official_title AS source_official_title,
       d.issuer AS source_issuer, d.verification_status AS source_verification_status,
       d.used_as_grounding AS source_used_as_grounding, d.source_controls_passed,
       d.url_primary AS source_url_primary"""  # noqa: E501

SEARCH_SQL = f"""
SELECT {_PROVISION_COLUMNS},
       round(ts_rank(c.search_vector, q.tsq)::numeric, 6) AS rank
FROM chunks AS c
JOIN documents AS d ON d.source_id = c.source_id
CROSS JOIN plainto_tsquery('spanish', %(query)s) AS q(tsq)
WHERE c.search_vector @@ q.tsq
  AND {_ELIGIBLE_PREDICATE}
ORDER BY rank DESC, c.provision_id COLLATE "C" ASC
LIMIT %(limit)s
"""

EXCLUDED_MATCHES_SQL = f"""
SELECT count(*)
FROM chunks AS c
JOIN documents AS d ON d.source_id = c.source_id
CROSS JOIN plainto_tsquery('spanish', %(query)s) AS q(tsq)
WHERE c.search_vector @@ q.tsq
  AND ({_ELIGIBLE_PREDICATE}) IS NOT TRUE
"""

# Exact lookup by provision identifier (additive; ``search`` and the SQL above are untouched).
# ``chunks.provision_id`` is UNIQUE, so this is an indexed lookup that returns at most one row. The
# identifier is a bind parameter and the eligibility predicate is the same one ``search`` applies.
# There is no rank: an exact lookup scores nothing.
PROVISION_BY_ID_SQL = f"""
SELECT {_PROVISION_COLUMNS}
FROM chunks AS c
JOIN documents AS d ON d.source_id = c.source_id
WHERE c.provision_id = %(provision_id)s
  AND {_ELIGIBLE_PREDICATE}
LIMIT 1
"""

EXCLUDED_BY_ID_SQL = f"""
SELECT count(*)
FROM chunks AS c
JOIN documents AS d ON d.source_id = c.source_id
WHERE c.provision_id = %(provision_id)s
  AND ({_ELIGIBLE_PREDICATE}) IS NOT TRUE
"""


class RetrievalUnavailableError(RuntimeError):
    """The regulatory store could not be queried. Never reported as missing evidence."""


class RetrievedProvision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    provision_id: str
    source_id: str
    provision_ref: str
    content: str
    content_type: str
    is_registry_summary: bool
    is_verified_literal: bool
    regulatory_role: str
    subject_scope: str
    text_verification: str
    status_at_cutoff: str
    mvp_applicability: str
    effective_from: str
    effective_to: str
    effective_date_basis: str
    effective_from_date: date | None
    effective_to_date: date | None
    evidence_url: str | None
    evidence_location: str
    used_as_grounding: bool
    grounding_eligible: bool
    reference_date: date
    source_short_name: str
    source_official_title: str
    source_issuer: str
    source_verification_status: str
    source_used_as_grounding: bool
    source_controls_passed: bool
    source_url_primary: str | None
    # ``None`` for an exact lookup, which scores nothing; a lexical search always sets it. The
    # grounding gate never reads it.
    rank: float | None


class RetrievalOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query_status: QueryStatus
    results: tuple[RetrievedProvision, ...] = ()
    excluded_match_count: int = 0
    reference_date: date = REGULATORY_REFERENCE_DATE
    result_limit: int = RESULT_LIMIT


class RegulatoryRetriever(Protocol):
    def search(self, query: str) -> RetrievalOutcome: ...


class ProvisionLookup(Protocol):
    """Exact lookup of one provision by its identifier. The caller is server code that takes the
    identifier from the operation registry, never from a user or a model. Like ``search``, it only
    returns candidates: the grounding gate keeps the authority over what may ground an answer."""

    def get_by_provision_id(self, provision_id: str) -> RetrievalOutcome: ...


def precheck_query(query: object) -> QueryStatus | None:
    """Server-side checks before any database access; ``None`` when the query can run."""
    if not isinstance(query, str) or "\x00" in query or len(query) > MAX_QUERY_CHARS:
        return "QUERY_INVALID"
    if not query.strip():
        return "NO_SEARCH_TERMS"
    return None


def precheck_provision_id(provision_id: object) -> QueryStatus | None:
    """Server-side shape check of an identifier before any database access."""
    if not isinstance(provision_id, str) or not _PROVISION_ID.fullmatch(provision_id):
        return "QUERY_INVALID"
    return None


def _to_provision(row: dict) -> RetrievedProvision:
    content_type = row["content_type"]
    rank = row.get("rank")
    return RetrievedProvision(
        **{k: v for k, v in row.items() if k != "rank"},
        is_registry_summary=content_type == CONTENT_TYPE_REGISTRY_SUMMARY,
        is_verified_literal=content_type == CONTENT_TYPE_VERIFIED_LITERAL,
        rank=None if rank is None else round(float(rank), 6),
    )


class PostgresRegulatoryRetriever:
    """Read-only full-text retrieval; one connection per query, no fallback."""

    def __init__(
        self, conninfo: str, *, connect: Callable[..., psycopg.Connection] = psycopg.connect
    ) -> None:
        self._conninfo = conninfo
        self._connect = connect

    def search(self, query: str) -> RetrievalOutcome:
        status = precheck_query(query)
        if status is not None:
            return RetrievalOutcome(query_status=status)
        params = {
            "query": query,
            "reference_date": REGULATORY_REFERENCE_DATE,
            "limit": RESULT_LIMIT,
        }
        try:
            with self._connect(self._conninfo) as conn:
                configure_connection(conn)
                conn.read_only = True
                terms = conn.execute(COUNT_TERMS_SQL, params).fetchone()[0]
                if not terms:
                    return RetrievalOutcome(query_status="NO_SEARCH_TERMS")
                with conn.cursor(row_factory=dict_row) as cur:
                    rows = cur.execute(SEARCH_SQL, params).fetchall()
                excluded = conn.execute(EXCLUDED_MATCHES_SQL, params).fetchone()[0]
        except psycopg.Error as exc:
            raise RetrievalUnavailableError(
                f"regulatory retrieval unavailable ({type(exc).__name__})"
            ) from None
        return RetrievalOutcome(
            query_status="OK",
            results=tuple(_to_provision(row) for row in rows),
            excluded_match_count=excluded,
        )

    def get_by_provision_id(self, provision_id: str) -> RetrievalOutcome:
        """Read-only exact lookup. At most one result; an empty result is not an error and carries
        ``excluded_match_count`` (1 when the provision exists but is not eligible), whereas a
        database failure raises ``RetrievalUnavailableError``."""
        if precheck_provision_id(provision_id) is not None:
            return RetrievalOutcome(query_status="QUERY_INVALID")
        params = {"provision_id": provision_id, "reference_date": REGULATORY_REFERENCE_DATE}
        try:
            with self._connect(self._conninfo) as conn:
                configure_connection(conn)
                conn.read_only = True
                with conn.cursor(row_factory=dict_row) as cur:
                    rows = cur.execute(PROVISION_BY_ID_SQL, params).fetchall()
                excluded = 0 if rows else conn.execute(EXCLUDED_BY_ID_SQL, params).fetchone()[0]
        except psycopg.Error as exc:
            raise RetrievalUnavailableError(
                f"regulatory retrieval unavailable ({type(exc).__name__})"
            ) from None
        return RetrievalOutcome(
            query_status="OK",
            results=tuple(_to_provision(row) for row in rows),
            excluded_match_count=excluded,
        )
