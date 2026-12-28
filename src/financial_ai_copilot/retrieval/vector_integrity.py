"""Integrity of the stored vectors.

Every embedding carries the SHA-256 of its exact float32 bytes and of its origin: the text it was
computed from, the provider, model, space, input type, dimension and parameters. The hash is
recomputed here whenever vectors are about to be used, in the transaction that uses them. Nothing
is cached and nothing is repaired.

A hash stored next to the vector authenticates nothing: it shows that the vector is still the one
that was stored with that origin. Whoever writes both the vector and its hash passes, and only a
fingerprint kept outside the database (an evaluation report) tells the two apart.

Nothing here writes. A report carries identifiers, hashes and reason codes, never a text.
"""

import hashlib
import math
import struct
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC
from typing import Any

import psycopg
from psycopg.rows import dict_row

from financial_ai_copilot.ingestion.store import SCHEMA
from financial_ai_copilot.retrieval import providers
from financial_ai_copilot.retrieval.config import DIMENSION, RetrievalConfig, _digest

RECORD_FORMAT = "fac-embedding/1"
INPUT_TYPE = "search_document"
# pgvector adds up the squares of a vector in float32. Far outside this range of squared norms its
# cosine is NaN, or 1 against anything, and such a vector would rank first.
MIN_SQUARED_NORM, MAX_SQUARED_NORM = 1e-20, 1e20
_HEADER = struct.pack(">HH", DIMENSION, 0)  # as vector_send writes it


class RetrievalStoreError(RuntimeError):
    """The database cannot be used for retrieval."""


class IndexNotReadyError(RetrievalStoreError):
    """Units or embeddings are missing. Never reported as an empty result."""


class EmbeddingIntegrityError(IndexNotReadyError):
    """A stored vector is not what it claims to be. It aborts: it is neither a failure of a
    provider nor of the database, which an evaluation would note and go on from."""

    def __init__(self, message: str, record: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.record = record or {}


# --------------------------------------------------------------------------- bytes


def _comparable(values: Sequence[float]) -> bool:
    return (
        all(map(math.isfinite, values))
        and MIN_SQUARED_NORM <= math.fsum(v * v for v in values) <= MAX_SQUARED_NORM
    )


def canonical_vector(vector: Sequence[float]) -> list[float]:
    """The float32 values of a vector, converted first and validated afterwards. These, and no
    others, are written to the database and hashed."""
    try:
        layout = f">{len(vector)}f"
        values = list(struct.unpack(layout, struct.pack(layout, *vector)))
    except (OverflowError, struct.error, TypeError):
        raise providers.EmbeddingError("vector with a component that is not a float32") from None
    providers.check_vectors([values], 1)
    if not _comparable(values):
        raise providers.EmbeddingError("vector whose norm pgvector cannot compare")
    return values


def vector_bytes(vector: Sequence[float]) -> bytes:
    """What ``vector_send`` of pgvector returns for these float32 values."""
    return _HEADER + struct.pack(f">{DIMENSION}f", *vector)


# --------------------------------------------------------------------------- identity


def _canonical(value: Any) -> Any:
    """Only what has one JSON form: no floats, no objects."""
    if isinstance(value, str | bool | int):
        return value
    if isinstance(value, list | tuple):
        return [_canonical(item) for item in value]
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {key: _canonical(value[key]) for key in sorted(value)}
    raise ValueError("embedding parameters must be text, integers, booleans, lists or mappings")


@dataclass(frozen=True)
class EmbeddingIdentity:
    """What the server expects of a stored vector. Equal dimensions are not compatibility."""

    provider: str
    model: str
    space: str
    parameters: Mapping[str, Any]
    input_type: str = INPUT_TYPE
    dimension: int = DIMENSION

    def __post_init__(self) -> None:
        for name in ("provider", "model", "space", "input_type"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or "\n" in value:
                raise ValueError(f"invalid embedding {name}")
        if not isinstance(self.parameters, Mapping):
            raise ValueError("embedding parameters must be a mapping")
        object.__setattr__(self, "parameters", _canonical(self.parameters))

    @property
    def parameters_sha256(self) -> str:
        return _digest(self.parameters)

    @classmethod
    def of(cls, provider: providers.EmbeddingProvider) -> "EmbeddingIdentity":
        space = providers.check_compatible(provider.index_model, provider.query_model)
        return cls(provider.name, provider.index_model, space, provider.parameters)

    def record(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "embedding_space": self.space,
            "dimension": self.dimension,
            "input_type": self.input_type,
            "parameters": dict(self.parameters),
            "parameters_sha256": self.parameters_sha256,
        }


def identity_of(provider: str, config: RetrievalConfig) -> EmbeddingIdentity:
    """Without a client or a credential: to inspect what is stored."""
    if provider == "simulated":
        return EmbeddingIdentity.of(providers.SimulatedEmbeddings())
    model = config.embedding.index_model
    return EmbeddingIdentity(
        "cohere", model, providers.embedding_space(model), providers.cohere_parameters()
    )


def _hash(data: bytes, *fields: str) -> str:
    header = "".join(f"{value}\n" for value in (RECORD_FORMAT, *fields))
    return hashlib.sha256(header.encode("utf-8") + data).hexdigest()


def embedding_sha256(content_sha256: str, identity: EmbeddingIdentity, data: bytes) -> str:
    """The same bytes as the CHECK of migration 008."""
    return _hash(
        data,
        content_sha256,
        identity.provider,
        identity.model,
        identity.space,
        identity.input_type,
        str(identity.dimension),
        identity.parameters_sha256,
    )


def seal(
    content_sha256: str, identity: EmbeddingIdentity, vector: Sequence[float]
) -> tuple[list[float], str]:
    """(the values to write, their hash)."""
    values = canonical_vector(vector)
    return values, embedding_sha256(content_sha256, identity, vector_bytes(values))


# --------------------------------------------------------------------------- verdicts


@dataclass(frozen=True)
class Problem:
    code: str
    content_sha256: str
    units: tuple[str, ...]
    stored_sha256: str | None = None
    computed_sha256: str | None = None

    def record(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "units": list(self.units),
            "content_sha256": self.content_sha256,
            "stored_sha256": self.stored_sha256,
            "computed_sha256": self.computed_sha256,
        }


@dataclass(frozen=True)
class VectorReport:
    units: int
    snapshot: Mapping[str, str]  # retrieval_unit_id -> recomputed hash
    problems: tuple[Problem, ...]
    missing: tuple[str, ...]  # units without a vector of the model
    orphans: tuple[Problem, ...] = ()  # strict inspection only
    duplicates: tuple[Problem, ...] = ()  # equal vectors of different texts

    def record(self) -> dict[str, Any]:
        problems = (*self.problems, *self.orphans, *self.duplicates)
        return {
            "record_format": RECORD_FORMAT,
            "problems": [p.record() for p in problems],
            "units_without_vector": list(self.missing),
        }

    def require(self, identity: EmbeddingIdentity, *, strict: bool = False) -> "VectorReport":
        """``strict``: orphans and duplicates fail too, as an evaluation needs."""
        failed = [*self.problems, *((*self.orphans, *self.duplicates) if strict else ())]
        if failed:
            counts = Counter(p.code for p in failed)
            raise EmbeddingIntegrityError(
                f"the stored vectors of {identity.model} fail their integrity check "
                f"({', '.join(f'{code}: {n}' for code, n in sorted(counts.items()))}): run check",
                self.record(),
            )
        if self.missing:
            raise IndexNotReadyError(
                f"{len(self.missing)} units lack an embedding of {identity.model}: run embed"
            )
        return self

    def fingerprint(self, identity: EmbeddingIdentity) -> dict[str, Any]:
        return {
            "record_format": RECORD_FORMAT,
            "identity": identity.record(),
            "count": len(self.snapshot),
            "snapshot_sha256": _digest(dict(self.snapshot)),
        }


def _check_row(row: Mapping[str, Any], identity: EmbeddingIdentity) -> tuple[list[str], str | None]:
    """(reason codes, recomputed hash) of one stored vector."""
    data = row["data"]
    codes = []
    readable = len(data) == 4 + 4 * DIMENSION and data[:4] == _HEADER
    if not readable or row["dimension"] != identity.dimension:
        codes.append("DIMENSION_MISMATCH")
    if readable and not _comparable(struct.unpack(f">{DIMENSION}f", data[4:])):
        codes.append("VECTOR_INVALID")
    if row["parameters_sha256"] is None or row["embedding_sha256"] is None:
        return ["UNSEALED", *codes], None  # from before migration 008: never sealed afterwards
    computed = _hash(  # over what the row says of itself
        data,
        row["content_sha256"],
        row["provider"],
        row["model"],
        row["embedding_space"],
        row["input_type"],
        str(row["dimension"]),
        row["parameters_sha256"],
    )
    if computed != row["embedding_sha256"]:
        codes.append("HASH_MISMATCH")
    # ... and what it says of itself against what the server expects.
    if row["provider"] != identity.provider:
        codes.append("PROVIDER_MISMATCH")
    if row["embedding_space"] != identity.space:
        codes.append("SPACE_MISMATCH")
    if row["parameters_sha256"] != identity.parameters_sha256:
        codes.append("PARAMETERS_MISMATCH")
    if not _run_matches(row, identity):
        codes.append("RUN_MISMATCH")
    return codes, computed


def _run_matches(row: Mapping[str, Any], identity: EmbeddingIdentity) -> bool:
    """The run that wrote the vector was an embedding run of this very identity. Its status does
    not matter: the batches answered before a failure are kept."""
    config = row["run_config"]
    if row["run_type"] != "EMBED" or not isinstance(config, dict) or "operation" in config:
        return False
    expected = {
        "provider": identity.provider,
        "model": identity.model,
        "input_type": identity.input_type,
        "dimension": identity.dimension,
        "parameters_sha256": identity.parameters_sha256,
    }
    return all(config.get(name) == value for name, value in expected.items())


def evaluate(rows: Sequence[Mapping[str, Any]], identity: EmbeddingIdentity) -> VectorReport:
    """The verdict over units and their vectors, as ``_read`` returns them. No database."""
    snapshot: dict[str, str] = {}
    problems: list[Problem] = []
    missing: list[str] = []
    same: dict[bytes, dict[str, list[str]]] = {}  # vector -> text -> units
    for row in rows:
        unit, content = row["retrieval_unit_id"], row["content_sha256"]
        if hashlib.sha256(row["content"].encode("utf-8")).hexdigest() != content:
            problems.append(Problem("UNIT_CONTENT_MISMATCH", content, (unit,)))
        if row["data"] is None:
            missing.append(unit)
            continue
        codes, computed = _check_row(row, identity)
        problems += [
            Problem(code, content, (unit,), row["embedding_sha256"], computed) for code in codes
        ]
        if computed:
            snapshot[unit] = computed
        same.setdefault(row["data"], {}).setdefault(content, []).append(unit)
    duplicates = tuple(
        Problem("DUPLICATE_VECTOR", content, tuple(units))
        for texts in same.values()
        if len(texts) > 1
        for content, units in texts.items()
    )
    return VectorReport(len(rows), snapshot, tuple(problems), tuple(missing), duplicates=duplicates)


# --------------------------------------------------------------------------- reading

_COLUMNS = (
    "e.model, e.input_type, e.provider, e.embedding_space, e.dimension, e.parameters_sha256, "
    "e.embedding_sha256, vector_send(e.embedding) AS data, r.run_type, r.config AS run_config"
)

# ``scope``: a SELECT that returns retrieval_unit_id, content and content_sha256.
_SCOPE_SQL = f"""
    WITH scope AS MATERIALIZED ({{scope}})
    SELECT s.retrieval_unit_id, s.content, s.content_sha256, {_COLUMNS}
      FROM scope s
      LEFT JOIN {SCHEMA}.retrieval_embeddings e
        ON e.content_sha256 = s.content_sha256 AND e.model = %(integrity_model)s
       AND e.input_type = '{INPUT_TYPE}'
      LEFT JOIN {SCHEMA}.retrieval_runs r ON r.run_id = e.run_id
     ORDER BY s.retrieval_unit_id
"""

# The units that embed covers.
_INDEX_SCOPE = f"""
    SELECT u.retrieval_unit_id, u.content, u.content_sha256
      FROM {SCHEMA}.retrieval_units u
      JOIN {SCHEMA}.documents d USING (document_id, document_version)
     WHERE u.index_id = %(index_id)s AND d.ingestion_status = 'INGESTED'
"""


def require_schema(conn: psycopg.Connection) -> None:
    exists, sealed = conn.execute(
        "SELECT to_regclass(%(table)s) IS NOT NULL, EXISTS (SELECT 1 FROM pg_attribute "
        "WHERE attrelid = to_regclass(%(table)s) AND attname = 'embedding_sha256' "
        "AND NOT attisdropped)",
        {"table": f"{SCHEMA}.retrieval_embeddings"},
    ).fetchone()
    if not exists:
        raise IndexNotReadyError("no embeddings table: pgvector is required (migration 007)")
    if not sealed:
        raise IndexNotReadyError(
            "the embeddings are not sealed: migration 008 is missing, run build"
        )


def _rows(conn: psycopg.Connection, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    with conn.cursor(binary=True, row_factory=dict_row) as cursor:
        return cursor.execute(query, params).fetchall()


def _read(
    conn: psycopg.Connection,
    identity: EmbeddingIdentity,
    scope_sql: str,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    query = _SCOPE_SQL.format(scope=scope_sql)
    return _rows(conn, query, {**params, "integrity_model": identity.model})


def verify_embeddings(
    conn: psycopg.Connection,
    identity: EmbeddingIdentity,
    scope_sql: str,
    params: dict[str, Any],
) -> VectorReport:
    """Every unit of the scope has an intact vector of this identity, or this raises. Only the
    scope is read: nothing is said of the units outside it."""
    require_schema(conn)
    return evaluate(_read(conn, identity, scope_sql, params), identity).require(identity)


def inspect_index(
    conn: psycopg.Connection, index_id: str, identity: EmbeddingIdentity
) -> VectorReport:
    """The whole index, strictly: also the vectors of the model that no unit of any index uses.
    Reports and does not raise."""
    require_schema(conn)
    report = evaluate(_read(conn, identity, _INDEX_SCOPE, {"index_id": index_id}), identity)
    orphans = conn.execute(
        f"SELECT e.content_sha256, e.embedding_sha256 FROM {SCHEMA}.retrieval_embeddings e "
        "WHERE e.model = %s AND NOT EXISTS (SELECT 1 FROM "
        f"{SCHEMA}.retrieval_units u WHERE u.content_sha256 = e.content_sha256) ORDER BY 1",
        (identity.model,),
    ).fetchall()
    return replace(report, orphans=tuple(Problem("ORPHAN", c, (), stored) for c, stored in orphans))


@dataclass(frozen=True)
class DefectiveRow:
    """A stored vector of a model that fails on its own, or that nothing uses."""

    content_sha256: str
    input_type: str
    provider: str
    model: str
    stored_sha256: str | None
    computed_sha256: str | None
    codes: tuple[str, ...]
    units: tuple[str, ...]
    embedding_space: str
    dimension: int
    parameters_sha256: str | None
    vector_sha256: str  # of the stored bytes: also of a row without a seal
    run_id: str
    created_at: str  # UTC

    def record(self) -> dict[str, Any]:
        return {
            "content_sha256": self.content_sha256,
            "input_type": self.input_type,
            "provider": self.provider,
            "model": self.model,
            "stored_sha256": self.stored_sha256,
            "computed_sha256": self.computed_sha256,
            "codes": list(self.codes),
            "units": list(self.units),
            "embedding_space": self.embedding_space,
            "dimension": self.dimension,
            "parameters_sha256": self.parameters_sha256,
            "vector_sha256": self.vector_sha256,
            "run_id": self.run_id,
            "created_at": self.created_at,
        }


def defective_rows(conn: psycopg.Connection, identity: EmbeddingIdentity) -> list[DefectiveRow]:
    """Invalid and orphan vectors of the model of this identity, in any index. A unit whose text
    was altered is not among them: the fault is not in the vector."""
    require_schema(conn)
    rows = _rows(
        conn,
        f"SELECT e.content_sha256, {_COLUMNS}, e.run_id::text AS run_id, e.created_at, "
        f"ARRAY(SELECT DISTINCT u.retrieval_unit_id FROM {SCHEMA}.retrieval_units u "
        "WHERE u.content_sha256 = e.content_sha256 ORDER BY 1) AS units "
        f"FROM {SCHEMA}.retrieval_embeddings e "
        f"LEFT JOIN {SCHEMA}.retrieval_runs r ON r.run_id = e.run_id "
        "WHERE e.model = %(integrity_model)s ORDER BY e.content_sha256, e.input_type",
        {"integrity_model": identity.model},
    )
    defective = []
    for row in rows:
        codes, computed = _check_row(row, identity)
        if not row["units"]:
            codes.append("ORPHAN")
        if codes:
            defective.append(
                DefectiveRow(
                    row["content_sha256"],
                    row["input_type"],
                    row["provider"],
                    row["model"],
                    row["embedding_sha256"],
                    computed,
                    tuple(codes),
                    tuple(row["units"]),
                    row["embedding_space"],
                    row["dimension"],
                    row["parameters_sha256"],
                    hashlib.sha256(row["data"]).hexdigest(),
                    row["run_id"],
                    row["created_at"].astimezone(UTC).isoformat(),
                )
            )
    return defective
