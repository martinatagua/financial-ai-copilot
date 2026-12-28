"""The data boundary of the external providers: what may leave this process, and only that.

Every text for an external embedding model or reranker is released here. A Cohere adapter refuses
anything that did not come out of this boundary, for that operation and, for a reranker, for that
query. The simulated providers run in process and have no boundary.

* Documents: only the canonical synthetic corpus, the entries of the V2.1 catalogue whose files
  the frozen manifest of the benchmark hashes. What is stored is compared with what those files
  give again. Identifiers, names, ``trust_level`` and ``ingestion_status`` alone prove nothing.
* Queries: free text that cannot be verified. They need the operator's explicit authorisation of
  data egress, a decision of its own, separate from the authorisation to spend.

Nothing here writes, repairs or ingests. A refusal carries identifiers, hashes and reason codes,
never a text of a document or of a query.
"""

import hashlib
import json
import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
from psycopg.rows import dict_row

from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion.conversion import convert
from financial_ai_copilot.ingestion.model import content_sha256
from financial_ai_copilot.ingestion.store import SCHEMA, stored_elements
from financial_ai_copilot.retrieval.chunking import build_units
from financial_ai_copilot.retrieval.config import RetrievalConfig

POLICY = "SYNTHETIC_CORPUS_V2"
MANIFEST = catalogue.ROOT / "evals" / "v2" / "manifest.json"  # the frozen benchmark, read only
EMBED_DOCUMENTS = "EMBED_DOCUMENTS"
EMBED_QUERY = "EMBED_QUERY"
RERANK = "RERANK"
# The catalogue fields that the stored document must repeat.
METADATA = (
    "source_path",
    "source_format",
    "document_type",
    "document_scope",
    "application_id",
    "trust_level",
    "origin",
    "verification_status",  # NOT_VERIFIED is the canonical value, not a sign of corruption
    "published_at",
    "effective_from",
    "effective_to",
)

Key = tuple[str, str]  # (document_id, version)


class AuthorizationRequiredError(RuntimeError):
    """An explicit authorisation is missing: nothing was sent."""


class EgressNotAuthorizedError(AuthorizationRequiredError):
    """The operator has not authorised synthetic data to leave this process."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.record: dict[str, Any] = {"reason": "EGRESS_NOT_AUTHORIZED"}


class EgressDeniedError(RuntimeError):
    """Something is not eligible to leave this process. ``record`` holds no text."""

    def __init__(self, message: str, record: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.record = record or {}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


@dataclass(frozen=True)
class CanonicalUnit:
    section_id: str
    unit_kind: str
    content: str
    element_ids: tuple[str, ...]


@dataclass(frozen=True)
class CanonicalDocument:
    """What an authorised document must be, derived again from its canonical file."""

    source_sha256: str
    content_sha256: str
    metadata: dict[str, str | None]
    units: dict[str, CanonicalUnit]


@dataclass(frozen=True)
class PersistedUnit:
    retrieval_unit_id: str
    section_id: str
    unit_kind: str
    content: str
    content_sha256: str
    source_sha256: str
    document_content_sha256: str
    element_ids: tuple[str, ...]


@dataclass(frozen=True)
class PersistedDocument:
    """A document as PostgreSQL holds it, with its units of one index."""

    document_id: str
    document_version: str
    ingestion_status: str
    source_sha256: str
    content_sha256: str
    elements_sha256: str  # recomputed from the stored elements
    metadata: dict[str, str | None]
    units: tuple[PersistedUnit, ...]

    @property
    def key(self) -> Key:
        return (self.document_id, self.document_version)


def read_persisted(conn: psycopg.Connection, index_id: str) -> list[PersistedDocument]:
    """Every stored document, eligible or not. Reads only."""
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            f"SELECT document_id, document_version, ingestion_status, source_sha256, "
            f"content_sha256, {', '.join(METADATA)} FROM {SCHEMA}.documents ORDER BY 1, 2"
        ).fetchall()
        units = cursor.execute(
            f"SELECT u.document_id, u.document_version, u.retrieval_unit_id, u.section_id, "
            "u.unit_kind, u.content, u.content_sha256, u.source_sha256, "
            "u.document_content_sha256, "
            f"ARRAY(SELECT x.element_id FROM {SCHEMA}.retrieval_unit_elements x "
            "WHERE x.index_id = u.index_id AND x.retrieval_unit_id = u.retrieval_unit_id "
            f"ORDER BY x.ordinal) AS element_ids FROM {SCHEMA}.retrieval_units u "
            "WHERE u.index_id = %s ORDER BY u.retrieval_unit_id",
            (index_id,),
        ).fetchall()
    by_document: dict[Key, list[PersistedUnit]] = {}
    for unit in units:
        key = (unit.pop("document_id"), unit.pop("document_version"))
        unit["element_ids"] = tuple(unit["element_ids"])
        by_document.setdefault(key, []).append(PersistedUnit(**unit))
    documents = []
    for row in rows:
        entry = SimpleNamespace(
            document_id=row["document_id"], document_version=row["document_version"]
        )
        documents.append(
            PersistedDocument(
                **{name: row[name] for name in ("document_id", "document_version")},
                ingestion_status=row["ingestion_status"],
                source_sha256=row["source_sha256"],
                content_sha256=row["content_sha256"],
                elements_sha256=content_sha256(stored_elements(conn, entry)),
                metadata={name: _text(row[name]) for name in METADATA},
                units=tuple(by_document.get((entry.document_id, entry.document_version), ())),
            )
        )
    return documents


@dataclass(frozen=True)
class Rejection:
    document_id: str
    document_version: str
    source_sha256: str
    content_sha256: str
    ingestion_status: str
    reasons: tuple[str, ...]
    units: tuple[str, ...]  # affected units of the index
    blocking: bool  # its units would be part of an embedding batch

    def record(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "version": self.document_version,
            "source_sha256": self.source_sha256,
            "content_sha256": self.content_sha256,
            "ingestion_status": self.ingestion_status,
            "reasons": list(self.reasons),
            "units": list(self.units),
            "blocking": self.blocking,
        }


@dataclass(frozen=True)
class Review:
    """The decision about what is stored."""

    eligible: dict[Key, PersistedDocument]
    rejected: tuple[Rejection, ...]

    def record(self) -> dict[str, Any]:
        return {
            "policy": POLICY,
            "eligible": [
                {
                    "document_id": d.document_id,
                    "version": d.document_version,
                    "source_sha256": d.source_sha256,
                    "content_sha256": d.content_sha256,
                    "units": len(d.units),
                }
                for d in self.eligible.values()
            ],
            "rejected": [r.record() for r in self.rejected],
        }


class Released(tuple):
    """Texts that a boundary has cleared, for one operation. A slice or a copy is a plain
    sequence again, which no external adapter accepts."""

    boundary: "ProviderDataBoundary"
    operation: str
    query_sha256: str | None
    # Set only by ``release_rerank``. Taken once, atomically, and never given back.
    single_use: "threading.Lock | None" = None

    def __repr__(self) -> str:  # a released text may be a query: a repr must not show it
        return f"Released({self.operation}, {len(self)} texts)"

    def __new__(
        cls,
        texts: Sequence[str],
        *,
        boundary: "ProviderDataBoundary",
        operation: str,
        query: str | None = None,
    ) -> "Released":
        released = super().__new__(cls, texts)
        released.boundary = boundary
        released.operation = operation
        released.query_sha256 = None if query is None else _sha256(query)
        return released

    def batch(self, start: int, size: int) -> "Released":
        part = Released(
            self[start : start + size], boundary=self.boundary, operation=self.operation
        )
        part.query_sha256 = self.query_sha256
        return part


class ProviderDataBoundary:
    """One per command, built by the server or the command line. ``egress_authorized`` is the
    operator's own decision: no document and no query can set it."""

    def __init__(
        self,
        config: RetrievalConfig,
        *,
        egress_authorized: bool = False,
        catalog_path: Path = catalogue.DEFAULT_CATALOG,
        root: Path = catalogue.ROOT,
    ) -> None:
        if type(egress_authorized) is not bool:
            raise TypeError("egress_authorized must be a bool")
        self.config = config
        self._egress_authorized = egress_authorized
        self._catalog_path = catalog_path
        self._root = root

    def require_egress(self) -> None:
        if not self._egress_authorized:
            raise EgressNotAuthorizedError(
                "PENDING_DATA_EGRESS_AUTHORIZATION: sending synthetic data to Cohere needs "
                "--allow-synthetic-data-egress (--allow-paid-api only authorises the cost)"
            )

    # ----------------------------------------------------------------------- allowlist

    def canonical(self) -> tuple[dict[Key, CanonicalDocument], set[Key]]:
        """(verified documents, authorised ones whose canonical file cannot be verified now).
        Read and derived again on every call."""
        try:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
            frozen = {
                f"evals/v2/{name}": digest
                for name, digest in manifest["files"].items()
                if name.startswith("corpus/")
            }
            status = manifest["status"]
        except (OSError, ValueError, KeyError) as exc:
            raise EgressDeniedError(f"unreadable manifest ({type(exc).__name__})") from None
        if status != "FROZEN" or not frozen:
            raise EgressDeniedError("the manifest of the canonical corpus is not FROZEN")
        documents: dict[Key, CanonicalDocument] = {}
        unverifiable: set[Key] = set()
        for entry in catalogue.load_catalog(self._catalog_path).documents:
            if entry.source_path not in frozen:
                continue
            key = (entry.document_id, entry.document_version)
            if entry.source_sha256 != frozen[entry.source_path]:
                unverifiable.add(key)
                continue
            try:
                data = catalogue.read_source(entry, self._root)  # the file has that hash
            except catalogue.CatalogError:
                unverifiable.add(key)
                continue
            extraction = convert(entry, data)
            if extraction.status != "INGESTED":
                unverifiable.add(key)
                continue
            documents[key] = CanonicalDocument(
                source_sha256=entry.source_sha256,
                content_sha256=content_sha256(extraction.elements),
                metadata={name: _text(getattr(entry, name)) for name in METADATA},
                units={
                    u.retrieval_unit_id: CanonicalUnit(
                        u.section_id, u.unit_kind, u.content, tuple(u.element_ids)
                    )
                    for u in build_units(extraction.elements, self.config.chunking)
                },
            )
        return documents, unverifiable

    # ----------------------------------------------------------------------- decisions

    def review(self, persisted: Sequence[PersistedDocument]) -> Review:
        canonical, unverifiable = self.canonical()
        allowed_ids = {document_id for document_id, _ in (*canonical, *unverifiable)}
        eligible: dict[Key, PersistedDocument] = {}
        rejected: list[Rejection] = []
        for stored in persisted:
            reasons: list[str] = []
            units: list[str] = []
            expected = canonical.get(stored.key)
            if stored.ingestion_status != "INGESTED":
                reasons.append(f"INGESTION_STATUS_{stored.ingestion_status}")
            if expected is None:
                if stored.key in unverifiable:
                    reasons.append("CANONICAL_SOURCE_UNVERIFIABLE")
                elif stored.document_id in allowed_ids:
                    reasons.append("VERSION_NOT_IN_ALLOWLIST")
                else:
                    reasons.append("NOT_IN_ALLOWLIST")
                units = [u.retrieval_unit_id for u in stored.units]
            else:
                if stored.source_sha256 != expected.source_sha256:
                    reasons.append("SOURCE_HASH_MISMATCH")
                if stored.content_sha256 != expected.content_sha256:
                    reasons.append("CONTENT_HASH_MISMATCH")
                if stored.elements_sha256 != expected.content_sha256:
                    reasons.append("ELEMENTS_MISMATCH")
                reasons += [
                    f"METADATA_MISMATCH:{name}"
                    for name, value in expected.metadata.items()
                    if stored.metadata.get(name) != value
                ]
                document_reasons = bool(reasons)
                for unit in stored.units:
                    wrong = self._unit_reason(unit, expected)
                    if wrong:
                        units.append(unit.retrieval_unit_id)
                        if wrong not in reasons:
                            reasons.append(wrong)
                if document_reasons:
                    units = [u.retrieval_unit_id for u in stored.units]
            if not reasons:
                eligible[stored.key] = stored
                continue
            rejected.append(
                Rejection(
                    stored.document_id,
                    stored.document_version,
                    stored.source_sha256,
                    stored.content_sha256,
                    stored.ingestion_status,
                    tuple(reasons),
                    tuple(units),
                    blocking=stored.ingestion_status == "INGESTED" and bool(stored.units),
                )
            )
        return Review(eligible, tuple(rejected))

    @staticmethod
    def _unit_reason(unit: PersistedUnit, expected: CanonicalDocument) -> str | None:
        canonical = expected.units.get(unit.retrieval_unit_id)
        if canonical is None:
            return "UNIT_WITHOUT_CANONICAL_MATCH"
        if not unit.element_ids or unit.element_ids != canonical.element_ids:
            return "UNIT_ELEMENTS_MISMATCH"
        if (
            unit.content != canonical.content
            or unit.content_sha256 != _sha256(canonical.content)
            or unit.section_id != canonical.section_id
            or unit.unit_kind != canonical.unit_kind
            or unit.source_sha256 != expected.source_sha256
            or unit.document_content_sha256 != expected.content_sha256
        ):
            return "UNIT_CONTENT_MISMATCH"
        return None

    # ----------------------------------------------------------------------- releases

    def release_documents(self, review: Review, content_hashes: Sequence[str]) -> Released:
        """The texts with these hashes, in this order, as verified by ``review``. All or nothing:
        one ineligible unit among those that would be embedded stops the whole operation."""
        self.require_egress()
        if blocking := [r for r in review.rejected if r.blocking]:
            raise EgressDeniedError(
                "nothing was sent: the index holds content that may not leave: "
                + "; ".join(
                    f"{r.document_id}/{r.document_version} ({', '.join(r.reasons)}, "
                    f"{len(r.units)} units)"
                    for r in blocking
                ),
                review.record(),
            )
        verified = {u.content_sha256: u.content for d in review.eligible.values() for u in d.units}
        if missing := [h for h in content_hashes if h not in verified]:
            raise EgressDeniedError(
                f"nothing was sent: {len(missing)} texts are not verified units", review.record()
            )
        return Released(
            [verified[h] for h in content_hashes], boundary=self, operation=EMBED_DOCUMENTS
        )

    def release_query(self, query: str) -> Released:
        """The query alone: no history, file, document, note or identity goes with it."""
        self.require_egress()
        if not isinstance(query, str) or not query.strip():
            raise EgressDeniedError("nothing was sent: the query is empty or not text")
        return Released([query], boundary=self, operation=EMBED_QUERY)

    def release_rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        review: Review,
        authorized_units: Collection[str],
    ) -> tuple[Released, list[int], list[dict[str, Any]]]:
        """(texts, positions of the candidates they come from, exclusions). An ineligible
        candidate never enters the request; with none left, the operation fails."""
        self.require_egress()
        rejected = {(r.document_id, r.document_version): r.reasons for r in review.rejected}
        verified = {
            u.retrieval_unit_id: (d.key, u.content)
            for d in review.eligible.values()
            for u in d.units
        }
        texts: list[str] = []
        kept: list[int] = []
        excluded: list[dict[str, Any]] = []
        for position, candidate in enumerate(candidates):
            key = (candidate.document_id, candidate.document_version)
            reasons = list(rejected.get(key, ()))
            if candidate.retrieval_unit_id not in authorized_units:
                reasons.append("NOT_AUTHORIZED_FOR_ANALYST")
            if not reasons and verified.get(candidate.retrieval_unit_id) != (
                key,
                candidate.content,
            ):
                reasons.append("UNIT_NOT_VERIFIED")
            if reasons:
                excluded.append(
                    {
                        "unit": candidate.retrieval_unit_id,
                        "document_id": candidate.document_id,
                        "version": candidate.document_version,
                        "source_sha256": candidate.source_sha256,
                        "content_sha256": candidate.content_sha256,
                        "reasons": reasons,
                    }
                )
            else:
                texts.append(candidate.content)
                kept.append(position)
        if not texts:
            raise EgressDeniedError(
                "nothing was sent: no candidate may leave this process", {"excluded": excluded}
            )
        released = Released(texts, boundary=self, operation=RERANK, query=query)
        released.single_use = threading.Lock()
        return released, kept, excluded

    # ----------------------------------------------------------------------- the last gate

    def check(self, texts: Any, operation: str, *, query: str | None = None) -> None:
        """Called by an external adapter before it builds its request. A reranking release is
        spent here: whatever happens to the call, sending again needs a new release, and with it
        a new reading of the authorisation."""
        self.require_egress()
        if (
            not isinstance(texts, Released)
            or texts.boundary is not self
            or texts.operation != operation
            or not texts
        ):
            raise EgressDeniedError(f"nothing was sent: {operation} texts were not released")
        if operation == EMBED_QUERY:
            if len(texts) != 1:
                raise EgressDeniedError("nothing was sent: a query is one text")
            return
        if operation == RERANK and (query is None or texts.query_sha256 != _sha256(query)):
            raise EgressDeniedError("nothing was sent: the release is for another query")
        canonical, _ = self.canonical()
        authorised = {u.content for d in canonical.values() for u in d.units.values()}
        if any(text not in authorised for text in texts):
            raise EgressDeniedError("nothing was sent: a text is not of the canonical corpus")
        # Last, so that a refused attempt spends nothing. One test-and-set: of two concurrent
        # calls only one gets it.
        if operation == RERANK and (
            texts.single_use is None or not texts.single_use.acquire(blocking=False)
        ):
            raise EgressDeniedError("nothing was sent: a reranking release is sent only once")
