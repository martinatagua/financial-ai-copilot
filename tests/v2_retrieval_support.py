"""Helpers of the V2.2 retrieval tests (SYNTHETIC data, simulated providers only).

No helper builds a real Cohere client. The HTTP double answers the real SDK in memory, so the
adapters are exercised without network or credentials.
"""

import hashlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import psycopg

from financial_ai_copilot.db_setup import apply_schema
from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion import store as ingestion_store
from financial_ai_copilot.retrieval import providers, store
from financial_ai_copilot.retrieval.boundary import (
    PersistedDocument,
    PersistedUnit,
    ProviderDataBoundary,
    Released,
)
from financial_ai_copilot.retrieval.config import DIMENSION, RetrievalConfig, load_config
from financial_ai_copilot.seed_demo import seed
from v2_ingestion_support import copy_root, load

ROOT = catalogue.ROOT
FIXTURES = ROOT / "tests" / "fixtures" / "v2_isolation"
OTHER_DOCUMENT = "SYN-EXP-0004_v1.0.md"
# Text that only the SYN-APP-0004 fixture holds.
# Not "SYN-APP-0004": the adversarial text of the SYN-APP-0003 visit report names it on purpose.
MARKERS_0004 = ("Wara", "4,875,300", "137,500", "Almacén Demo Sur", "OBL-0004-01")
MARKERS_0003 = ("Quilla", "3,150,000", "90,000.00", "Almacén Demo Norte", "OBL-0003")


def config() -> RetrievalConfig:
    """The preselected configuration of the repository."""
    return load_config()


class Aside:
    """A call run in its own daemon thread. A regression that waits for a release that is never
    given back then fails the test instead of hanging the suite."""

    def __init__(self, call) -> None:
        self.result = self.error = None
        self._call = call
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self.result = self._call()
        except Exception as exc:
            self.error = exc

    def wait(self, seconds: float = 10) -> bool:
        """Whether it has finished. The limit is a safety bound, not a way to synchronise."""
        self._thread.join(seconds)
        return not self._thread.is_alive()

    def outcome(self, seconds: float = 10):
        assert self.wait(seconds), "a call waited instead of answering"
        if self.error:
            raise self.error
        return self.result


def bounded(call):
    return Aside(call).outcome()


def boundary(
    settings: RetrievalConfig | None = None, *, authorized: bool = True, **options
) -> ProviderDataBoundary:
    return ProviderDataBoundary(settings or config(), egress_authorized=authorized, **options)


def cohere_embeddings(client, settings: RetrievalConfig | None = None, **options):
    settings = settings or config()
    return providers.CohereEmbeddings(client, settings, boundary(settings, **options))


def cohere_reranker(client, settings: RetrievalConfig | None = None, **options):
    settings = settings or config()
    return providers.CohereReranker(client, settings, boundary(settings, **options))


def canonical_snapshot(gate: ProviderDataBoundary) -> list[PersistedDocument]:
    """The canonical corpus as a faithful database would hold it, without a database."""
    documents, unverifiable = gate.canonical()
    assert not unverifiable
    return [
        PersistedDocument(
            document_id=key[0],
            document_version=key[1],
            ingestion_status="INGESTED",
            source_sha256=d.source_sha256,
            content_sha256=d.content_sha256,
            elements_sha256=d.content_sha256,
            metadata=dict(d.metadata),
            units=tuple(
                PersistedUnit(
                    retrieval_unit_id=unit_id,
                    section_id=u.section_id,
                    unit_kind=u.unit_kind,
                    content=u.content,
                    content_sha256=hashlib.sha256(u.content.encode()).hexdigest(),
                    source_sha256=d.source_sha256,
                    document_content_sha256=d.content_sha256,
                    element_ids=u.element_ids,
                )
                for unit_id, u in d.units.items()
            ),
        )
        for key, d in sorted(documents.items())
    ]


def candidates_of(documents: list[PersistedDocument]) -> list[SimpleNamespace]:
    """The units as the reranker stage receives them."""
    return [
        SimpleNamespace(
            document_id=d.document_id,
            document_version=d.document_version,
            retrieval_unit_id=u.retrieval_unit_id,
            content=u.content,
            content_sha256=u.content_sha256,
            source_sha256=u.source_sha256,
        )
        for d in documents
        for u in d.units
    ]


def released_documents(gate: ProviderDataBoundary, count: int = 2) -> Released:
    snapshot = canonical_snapshot(gate)
    hashes = [u.content_sha256 for d in snapshot for u in d.units][:count]
    return gate.release_documents(gate.review(snapshot), hashes)


def released_rerank(gate: ProviderDataBoundary, query: str, count: int = 2) -> Released:
    snapshot = canonical_snapshot(gate)
    candidates = candidates_of(snapshot)[:count]
    released, _, excluded = gate.release_rerank(
        query,
        candidates,
        gate.review(snapshot),
        {c.retrieval_unit_id for c in candidates},
    )
    assert not excluded
    return released


def add_document(root: Path, name: str, data: bytes, **entry) -> None:
    """Add a synthetic document to the private catalogue of ``root``."""
    path = root / "fixtures" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    document_id, version = name.rsplit(".", 1)[0].split("_v")
    catalog_path = root / "catalog.json"
    content = json.loads(catalog_path.read_text(encoding="utf-8"))
    content["documents"].append(
        {
            "document_id": document_id,
            "document_version": version,
            "source_path": f"fixtures/{name}",
            "source_sha256": hashlib.sha256(data).hexdigest(),
            "source_format": "MARKDOWN",
            "published_at": "2026-12-15",
            "effective_from": None,
            "effective_to": None,
            **entry,
        }
    )
    catalog_path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def two_file_root(target: Path) -> Path:
    """The canonical corpus plus the SYN-APP-0004 fixture, outside the frozen benchmark."""
    root = copy_root(target)
    add_document(
        root,
        OTHER_DOCUMENT,
        (FIXTURES / OTHER_DOCUMENT).read_bytes(),
        document_type="CREDIT_FILE",
        document_scope="APPLICATION",
        application_id="SYN-APP-0004",
        trust_level="TRUSTED",
        origin="INTERNAL_CREDIT_FILE",
        verification_status="NOT_VERIFIED",
    )
    return root


def reset_database(conninfo: str, root: Path | None) -> None:
    """V1 assignments, a fresh ingestion of ``root`` (or of the canonical catalogue) and the
    retrieval tables. Only ``v2_ingestion`` is dropped."""
    with psycopg.connect(conninfo) as conn:
        apply_schema(conn)
        seed(conn)
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS v2_ingestion CASCADE")
        if root is None:
            ingestion_store.ingest(conn, catalogue.load_catalog())
        else:
            ingestion_store.ingest(conn, load(root), root)
        store.apply_migrations(conn)


def build_and_embed(conninfo: str, settings: RetrievalConfig) -> None:
    with psycopg.connect(conninfo, autocommit=True) as conn:
        store.build_index(conn, settings)
        if ingestion_store.pgvector_version(conn):
            store.embed_index(conn, settings, providers.SimulatedEmbeddings())


class RecordingEmbeddings(providers.SimulatedEmbeddings):
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def embed(self, texts, *, input_type):
        self.calls.append((input_type, list(texts)))
        return super().embed(texts, input_type=input_type)


class RecordingReranker(providers.SimulatedReranker):
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query, documents, *, top_n):
        self.calls.append((query, list(documents)))
        return super().rerank(query, documents, top_n=top_n)


class CohereDouble:
    """An in-memory Cohere API behind the real SDK."""

    def __init__(self, *, dimension: int = DIMENSION, status: int = 200) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.dimension = dimension
        self.status = status
        self.rerank_results: list[dict] | None = None

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.cohere.com"
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if self.status != 200:
            return httpx.Response(self.status, json={"message": "synthetic failure"})
        if request.url.path == "/v2/embed":
            simulated = providers.SimulatedEmbeddings().embed(
                body["texts"], input_type=body["input_type"]
            )
            vectors = [v[: self.dimension] for v in simulated.vectors]
            return httpx.Response(
                200,
                json={
                    "id": "embed-double",
                    "embeddings": {"float": vectors},
                    "texts": body["texts"],
                    "meta": {"billed_units": {"input_tokens": 7}},
                },
            )
        results = self.rerank_results
        if results is None:
            results = [{"index": i, "relevance_score": 1 / (i + 1)} for i in range(body["top_n"])]
        return httpx.Response(
            200,
            json={
                "id": "rerank-double",
                "results": results,
                "meta": {"billed_units": {"input_tokens": 11, "search_units": 1}},
            },
        )

    def client(self):
        return providers.cohere_client(
            authorized=True,
            environ={providers.API_KEY_VARIABLE: "synthetic-test-key"},
            httpx_client=httpx.Client(transport=httpx.MockTransport(self.handle)),
            max_retries=0,
        )


# Another process or a server backend does not act at once: wait for what can be observed, with a
# limit, never for an amount of time.


def wait_until(condition: Callable[[], object], what: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"timed out after {timeout:.0f} s waiting for {what}"
        time.sleep(0.05)


def advisory_locks(conninfo: str) -> int:
    with psycopg.connect(conninfo, autocommit=True) as conn:
        return conn.execute(
            "SELECT count(*) FROM pg_locks l JOIN pg_database d ON d.oid = l.database "
            "WHERE l.locktype = 'advisory' AND d.datname = current_database()"
        ).fetchone()[0]


def wait_for_no_advisory_locks(conninfo: str) -> None:
    """The server releases the locks of a dead session when it notices, not when it dies."""
    wait_until(lambda: advisory_locks(conninfo) == 0, "the locks of a session that ended")


def terminate_backend(conninfo: str, pid: int) -> None:
    """Ends another session, and returns once the server has seen it gone."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        assert conn.execute("SELECT pg_terminate_backend(%s, 10000)", (pid,)).fetchone()[0]
    wait_for_no_advisory_locks(conninfo)
