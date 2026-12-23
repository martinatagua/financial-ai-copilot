"""The provider data boundary: what reaches the SDK, and what never does.

Every case checks the requests that the real SDK made to an in-memory API, not only the error.
No database: the persisted state is built from the canonical files and then altered.
"""

import copy
import hashlib
import json
import re
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion.conversion import convert
from financial_ai_copilot.ingestion.model import content_sha256
from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import boundary as boundary_module
from financial_ai_copilot.retrieval import providers
from financial_ai_copilot.retrieval.boundary import (
    EMBED_DOCUMENTS,
    METADATA,
    RERANK,
    EgressDeniedError,
    EgressNotAuthorizedError,
    PersistedDocument,
    PersistedUnit,
    Released,
)
from financial_ai_copilot.retrieval.chunking import build_units
from v2_ingestion_support import copy_root, edit_entry, edit_source, load
from v2_retrieval_support import (
    MARKERS_0004,
    Aside,
    CohereDouble,
    boundary,
    bounded,
    candidates_of,
    canonical_snapshot,
    cohere_embeddings,
    cohere_reranker,
    config,
    released_documents,
    released_rerank,
    two_file_root,
)

CANONICAL = {
    ("SYN-CRO-0003", "1.0"),
    ("SYN-ERI-0003", "1.0"),
    ("SYN-ESF-0003", "1.0"),
    ("SYN-EXP-0003", "1.0"),
    ("SYN-FCM-0003", "1.0"),
    ("SYN-POL-CRED", "1.0"),
    ("SYN-POL-CRED", "2.0"),
    ("SYN-VIS-0003", "1.0"),
}
QUERY = "plazo máximo para capital de trabajo"
TARGET = ("SYN-ESF-0003", "1.0")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _persisted(root: Path, key: tuple[str, str]) -> PersistedDocument:
    """A document of the catalogue of ``root`` as a correct ingestion and build would store it."""
    entry = next(e for e in load(root).documents if (e.document_id, e.document_version) == key)
    elements = convert(entry, catalogue.read_source(entry, root)).elements
    digest = content_sha256(elements)
    return PersistedDocument(
        document_id=key[0],
        document_version=key[1],
        ingestion_status="INGESTED",
        source_sha256=entry.source_sha256,
        content_sha256=digest,
        elements_sha256=digest,
        metadata={
            name: None if getattr(entry, name) is None else str(getattr(entry, name))
            for name in METADATA
        },
        units=tuple(
            PersistedUnit(
                u.retrieval_unit_id,
                u.section_id,
                u.unit_kind,
                u.content,
                u.content_sha256,
                entry.source_sha256,
                digest,
                tuple(u.element_ids),
            )
            for u in build_units(elements, config().chunking)
        ),
    )


@pytest.fixture(scope="module")
def other_file(tmp_path_factory) -> PersistedDocument:
    """SYN-EXP-0004: correctly ingested, outside the canonical corpus."""
    root = two_file_root(tmp_path_factory.mktemp("other"))
    return _persisted(root, ("SYN-EXP-0004", "1.0"))


@pytest.fixture
def double() -> CohereDouble:
    return CohereDouble()


def _sent(double: CohereDouble) -> str:
    return json.dumps(double.requests, ensure_ascii=False)


def _with(snapshot, key=TARGET, **changes) -> list[PersistedDocument]:
    return [replace(d, **changes) if d.key == key else d for d in snapshot]


def _with_unit(snapshot, key=TARGET, **changes) -> list[PersistedDocument]:
    return [
        replace(d, units=(replace(d.units[0], **changes), *d.units[1:])) if d.key == key else d
        for d in snapshot
    ]


def _embed_all(embeddings, snapshot) -> None:
    """The flow of ``embed``: decide the whole set, then send it."""
    review = embeddings.boundary.review(snapshot)
    hashes = [u.content_sha256 for d in snapshot for u in d.units]
    released = embeddings.boundary.release_documents(review, hashes)
    embeddings.embed(released, input_type="search_document")


def _refused_embedding(double, snapshot, key, reason: str) -> EgressDeniedError:
    embeddings = cohere_embeddings(double.client())
    with pytest.raises(EgressDeniedError) as refused:
        _embed_all(embeddings, snapshot)
    assert double.requests == []  # not even the eligible units of the same batch
    [item] = [
        r for r in refused.value.record["rejected"] if (r["document_id"], r["version"]) == key
    ]
    assert reason in item["reasons"] and item["blocking"] and item["units"]
    assert item["source_sha256"] and item["content_sha256"]
    texts = [u.content for d in snapshot for u in d.units]
    told = str(refused.value) + json.dumps(refused.value.record, ensure_ascii=False)
    assert not [t for t in texts if t in told]
    return refused.value


# --------------------------------------------------------------------------- allowlist


def test_the_allowlist_is_exactly_the_eight_canonical_documents():
    documents, unverifiable = boundary().canonical()

    assert set(documents) == CANONICAL and not unverifiable
    # NOT_VERIFIED is the canonical state of a file's document, not a reason to refuse it.
    assert {
        (d.metadata["document_scope"], d.metadata["verification_status"])
        for d in documents.values()
    } == {
        ("APPLICATION", "NOT_VERIFIED"),
        ("SHARED", "NOT_APPLICABLE"),
    }


def test_an_authorised_canonical_corpus_is_sent_exactly(double):
    embeddings = cohere_embeddings(double.client())
    snapshot = canonical_snapshot(embeddings.boundary)

    _embed_all(embeddings, snapshot)

    [(path, body)] = double.requests
    assert path == "/v2/embed"
    assert body["texts"] == [u.content for d in snapshot for u in d.units]
    record = embeddings.boundary.review(snapshot).record()
    assert {(d["document_id"], d["version"]) for d in record["eligible"]} == CANONICAL
    assert record["rejected"] == []


def test_an_ingested_document_outside_the_allowlist_stops_the_whole_batch(double):
    snapshot = canonical_snapshot(boundary())
    source = next(d for d in snapshot if d.key == TARGET)
    extra = replace(source, document_id="SYN-ESF-9999")  # INGESTED, consistent, not canonical

    _refused_embedding(double, [*snapshot, extra], extra.key, "NOT_IN_ALLOWLIST")


def test_the_other_file_syn_exp_0004_is_never_sent(double, other_file):
    snapshot = [*canonical_snapshot(boundary()), other_file]

    _refused_embedding(double, snapshot, other_file.key, "NOT_IN_ALLOWLIST")


def test_adding_a_document_to_the_catalogue_does_not_authorise_it(double, tmp_path, other_file):
    root = two_file_root(tmp_path)
    gate = boundary(root=root, catalog_path=root / "catalog.json")

    documents, _ = gate.canonical()
    review = gate.review([other_file])

    assert set(documents) == CANONICAL
    assert not review.eligible and review.rejected[0].reasons == ("NOT_IN_ALLOWLIST",)


@pytest.mark.parametrize("status", ["NEEDS_REVIEW", "BLOCKED"])
def test_a_document_in_review_or_blocked_is_never_sent(double, status):
    """It is not part of the batch: the others go, and it is reported as rejected."""
    embeddings = cohere_embeddings(double.client())
    gate = embeddings.boundary
    snapshot = _with(canonical_snapshot(gate), ingestion_status=status)
    held = next(d for d in snapshot if d.key == TARGET)
    review = gate.review(snapshot)
    others = [u.content_sha256 for d in snapshot if d.key != TARGET for u in d.units]

    embeddings.embed(gate.release_documents(review, others), input_type="search_document")
    with pytest.raises(EgressDeniedError):  # asked for by hash, it is still not released
        gate.release_documents(review, [held.units[0].content_sha256])

    [(_, body)] = double.requests
    assert not {u.content for u in held.units} & set(body["texts"])
    [item] = [r.record() for r in review.rejected]
    assert item["reasons"] == [f"INGESTION_STATUS_{status}"] and not item["blocking"]


@pytest.mark.parametrize("pinned", [False, True], ids=["file", "file-and-catalogue"])
def test_an_altered_canonical_file_stops_the_batch(double, tmp_path, pinned):
    """The frozen manifest anchors the hash: pinning the new one in the catalogue is no way in."""
    root = copy_root(tmp_path)
    snapshot = canonical_snapshot(boundary())
    edit_source(root, "SYN-ESF-0003/1.0", "Activo", "Activo alterado", pin=pinned)
    gate = boundary(root=root, catalog_path=root / "catalog.json")
    embeddings = providers.CohereEmbeddings(double.client(), config(), gate)

    with pytest.raises(EgressDeniedError) as refused:
        _embed_all(embeddings, snapshot)

    assert double.requests == []
    [item] = refused.value.record["rejected"]
    assert item["reasons"] == ["CANONICAL_SOURCE_UNVERIFIABLE"]


def test_a_stored_source_hash_that_differs_stops_the_batch(double):
    snapshot = _with(canonical_snapshot(boundary()), source_sha256="0" * 64)

    _refused_embedding(double, snapshot, TARGET, "SOURCE_HASH_MISMATCH")


@pytest.mark.parametrize(
    "field, reason",
    [("content_sha256", "CONTENT_HASH_MISMATCH"), ("elements_sha256", "ELEMENTS_MISMATCH")],
)
def test_an_altered_content_hash_stops_the_batch(double, field, reason):
    snapshot = _with(canonical_snapshot(boundary()), **{field: "0" * 64})

    _refused_embedding(double, snapshot, TARGET, reason)


def test_an_altered_unit_text_stops_the_batch_even_with_a_matching_hash(double):
    text = "Texto ajeno insertado en la base"
    snapshot = _with_unit(canonical_snapshot(boundary()), content=text, content_sha256=_sha(text))

    _refused_embedding(double, snapshot, TARGET, "UNIT_CONTENT_MISMATCH")
    assert text not in _sent(double)


@pytest.mark.parametrize(
    "name, value",
    [
        ("source_path", "tests/elsewhere.md"),
        ("document_type", "INTERNAL_POLICY"),
        ("document_scope", "SHARED"),
        ("application_id", "SYN-APP-0004"),
        ("trust_level", "UNTRUSTED"),
    ],
)
def test_a_catalogue_and_database_that_disagree_stop_the_batch(double, name, value):
    snapshot = canonical_snapshot(boundary())
    stored = next(d for d in snapshot if d.key == TARGET)
    snapshot = _with(snapshot, metadata={**stored.metadata, name: value})

    _refused_embedding(double, snapshot, TARGET, f"METADATA_MISMATCH:{name}")


def test_a_catalogue_that_changed_its_classification_is_compared(double, tmp_path):
    root = copy_root(tmp_path)
    edit_entry(root, "SYN-ESF-0003/1.0", trust_level="UNTRUSTED")
    gate = boundary(root=root, catalog_path=root / "catalog.json")

    review = gate.review(canonical_snapshot(boundary()))

    [rejection] = review.rejected  # the classification is also part of every element
    assert (rejection.document_id, rejection.document_version) == TARGET
    assert "METADATA_MISMATCH:trust_level" in rejection.reasons


def test_a_wrong_document_version_stops_the_batch(double):
    snapshot = _with(canonical_snapshot(boundary()), document_version="1.1")

    _refused_embedding(double, snapshot, ("SYN-ESF-0003", "1.1"), "VERSION_NOT_IN_ALLOWLIST")


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"element_ids": ()}, "UNIT_ELEMENTS_MISMATCH"),
        ({"element_ids": ("no-such-element",)}, "UNIT_ELEMENTS_MISMATCH"),
        ({"retrieval_unit_id": "SYN-ESF-0003/1.0/none/0"}, "UNIT_WITHOUT_CANONICAL_MATCH"),
    ],
)
def test_a_unit_without_its_canonical_elements_stops_the_batch(double, changes, reason):
    snapshot = _with_unit(canonical_snapshot(boundary()), **changes)

    _refused_embedding(double, snapshot, TARGET, reason)


def test_not_verified_figures_are_not_a_broken_source(double):
    """Two dimensions: whether a figure was verified, and whether the document is the canonical
    one. Only the second decides what may leave."""
    embeddings = cohere_embeddings(double.client())
    gate = embeddings.boundary
    snapshot = canonical_snapshot(gate)
    unverified = [d for d in snapshot if d.metadata["verification_status"] == "NOT_VERIFIED"]
    assert {d.document_id for d in unverified} == {
        key[0] for key in CANONICAL if key[0] != "SYN-POL-CRED"
    }

    _embed_all(embeddings, unverified)

    assert double.requests[0][1]["texts"] == [u.content for d in unverified for u in d.units]
    assert gate.review(unverified).rejected == ()
    # The same unverified document, altered at its source, is what gets refused: and the
    # reason speaks of the source, not of the verification.
    [rejection] = gate.review(_with(unverified, source_sha256="0" * 64)).rejected
    assert rejection.reasons == ("SOURCE_HASH_MISMATCH", "UNIT_CONTENT_MISMATCH") or (
        rejection.reasons == ("SOURCE_HASH_MISMATCH",)
    )


# --------------------------------------------------------------------------- queries


def test_a_query_without_the_egress_authorisation_never_reaches_the_sdk(double):
    embeddings = cohere_embeddings(double.client(), authorized=False)
    elsewhere = boundary().release_query(QUERY)  # another boundary's release does not count

    with pytest.raises(EgressNotAuthorizedError, match="PENDING_DATA_EGRESS_AUTHORIZATION"):
        embeddings.boundary.release_query(QUERY)
    for texts in (elsewhere, [QUERY]):
        with pytest.raises(EgressNotAuthorizedError):
            embeddings.embed(texts, input_type="search_query")

    assert double.requests == []


def test_a_query_with_both_authorisations_sends_the_query_and_nothing_else(double):
    embeddings = cohere_embeddings(double.client())

    embeddings.embed(embeddings.boundary.release_query(QUERY), input_type="search_query")

    [(_, body)] = double.requests
    assert body["texts"] == [QUERY]
    assert set(body) == {
        "model",
        "input_type",
        "texts",
        "output_dimension",
        "embedding_types",
        "truncate",
    }


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_only_a_bool_authorises_egress(value):
    with pytest.raises(TypeError):
        boundary(authorized=value)


@pytest.fixture
def no_database(monkeypatch):
    def connect(*_, **__):
        raise AssertionError("the command reached the database")

    monkeypatch.setattr(cli.psycopg, "connect", connect)


@pytest.mark.parametrize(
    "arguments, message",
    [
        # The egress authorisation alone does not authorise the cost.
        (["embed", "--allow-synthetic-data-egress"], "PENDING_API_AUTHORIZATION"),
        (["search", "--strategy", "dense", "--allow-synthetic-data-egress", "q"], "PENDING_API"),
        (["compare-test", "--allow-synthetic-data-egress"], "PENDING_API_AUTHORIZATION"),
        # The spending authorisation alone does not let data leave.
        (["embed", "--allow-paid-api"], "PENDING_DATA_EGRESS_AUTHORIZATION"),
        (["search", "--strategy", "dense", "--allow-paid-api", "q"], "PENDING_DATA_EGRESS"),
        (["search", "--strategy", "rerank", "--allow-paid-api", "q"], "PENDING_DATA_EGRESS"),
        (["compare-test", "--allow-paid-api"], "PENDING_DATA_EGRESS_AUTHORIZATION"),
    ],
)
def test_the_command_line_needs_two_separate_authorisations(
    monkeypatch, capsys, no_database, double, arguments, message
):
    client = double.client()

    def cohere_client(*, authorized, **_options):
        if not authorized:
            raise providers.CredentialsRequiredError("PENDING_API_AUTHORIZATION: synthetic")
        return client

    monkeypatch.setattr(providers, "cohere_client", cohere_client)

    assert cli.main(arguments) == 4
    assert message in capsys.readouterr().err
    assert double.requests == []


# --------------------------------------------------------------------------- reranking


def _rerank(reranker, snapshot, candidates, authorized=None):
    gate = reranker.boundary
    allowed = {c.retrieval_unit_id for c in candidates} if authorized is None else authorized
    released, kept, excluded = gate.release_rerank(
        QUERY, candidates, gate.review(snapshot), allowed
    )
    reranker.rerank(QUERY, released, top_n=len(released))
    return kept, excluded


def test_a_candidate_outside_the_corpus_is_excluded_from_the_request(double, other_file):
    reranker = cohere_reranker(double.client())
    snapshot = [*canonical_snapshot(reranker.boundary)[:1], other_file]
    candidates = candidates_of(snapshot)

    kept, excluded = _rerank(reranker, snapshot, candidates)

    [(_, body)] = double.requests
    assert body["query"] == QUERY
    assert body["documents"] == [candidates[i].content for i in kept]
    assert {e["document_id"] for e in excluded} == {"SYN-EXP-0004"}
    assert len(excluded) == len(other_file.units)
    assert not [m for m in MARKERS_0004 if m in _sent(double)]
    assert not [u for u in other_file.units if u.content in json.dumps(excluded)]


def test_a_candidate_the_analyst_may_not_see_is_excluded(double):
    reranker = cohere_reranker(double.client())
    snapshot = canonical_snapshot(reranker.boundary)
    candidates = candidates_of(snapshot)[:4]

    kept, excluded = _rerank(
        reranker, snapshot, candidates, {c.retrieval_unit_id for c in candidates[1:]}
    )

    assert kept == [1, 2, 3]
    assert excluded[0]["reasons"] == ["NOT_AUTHORIZED_FOR_ANALYST"]
    [(_, body)] = double.requests
    assert candidates[0].content not in body["documents"]


@pytest.mark.parametrize(
    "changes",
    [
        {"content_sha256": "0" * 64},
        {"source_sha256": "0" * 64},
        {"elements_sha256": "0" * 64},
        {"ingestion_status": "NEEDS_REVIEW"},
        {"ingestion_status": "BLOCKED"},
    ],
)
def test_a_corrupt_or_held_document_is_excluded_from_the_rerank(double, changes):
    reranker = cohere_reranker(double.client())
    snapshot = _with(canonical_snapshot(reranker.boundary), **changes)
    held = next(d for d in snapshot if d.key == TARGET)

    _, excluded = _rerank(reranker, snapshot, candidates_of(snapshot))

    [(_, body)] = double.requests
    assert not {u.content for u in held.units} & set(body["documents"])
    assert {e["document_id"] for e in excluded} == {TARGET[0]}


def test_a_candidate_text_that_is_not_the_verified_one_is_excluded(double):
    reranker = cohere_reranker(double.client())
    snapshot = canonical_snapshot(reranker.boundary)
    candidates = candidates_of(snapshot)[:3]
    candidates[0].content = "Texto que el catálogo no contiene"

    _, excluded = _rerank(reranker, snapshot, candidates)

    assert excluded[0]["reasons"] == ["UNIT_NOT_VERIFIED"]
    assert candidates[0].content not in _sent(double)


def test_a_rerank_with_nothing_eligible_fails_closed(double, other_file):
    reranker = cohere_reranker(double.client())
    candidates = candidates_of([other_file])

    with pytest.raises(EgressDeniedError, match="no candidate"):
        _rerank(reranker, [other_file], candidates)

    assert double.requests == []


def test_a_rerank_needs_the_egress_authorisation(double):
    reranker = cohere_reranker(double.client(), authorized=False)
    released = released_rerank(boundary(), QUERY)

    with pytest.raises(EgressNotAuthorizedError):
        reranker.boundary.release_rerank(QUERY, [], reranker.boundary.review([]), set())
    with pytest.raises(EgressNotAuthorizedError):
        reranker.rerank(QUERY, released, top_n=2)

    assert double.requests == []


# --------------------------------------------------------------------------- one send only

SPENT = "sent only once"


def test_a_rerank_release_is_sent_once(double):
    reranker = cohere_reranker(double.client())
    released = released_rerank(reranker.boundary, QUERY)

    reranker.rerank(QUERY, released, top_n=2)
    for _ in range(2):
        with pytest.raises(EgressDeniedError, match=SPENT):
            bounded(lambda: reranker.rerank(QUERY, released, top_n=2))
    # Another adapter over the same boundary does not give it a second life.
    other = providers.CohereReranker(double.client(), config(), reranker.boundary)
    with pytest.raises(EgressDeniedError, match=SPENT):
        bounded(lambda: other.rerank(QUERY, released, top_n=2))

    assert len(double.requests) == 1
    reranker.rerank(QUERY, released_rerank(reranker.boundary, QUERY), top_n=2)  # a new release
    assert len(double.requests) == 2


def test_a_release_stays_spent_when_the_provider_fails():
    double = CohereDouble(status=400)
    reranker = cohere_reranker(double.client())
    released = released_rerank(reranker.boundary, QUERY)

    with pytest.raises(providers.RerankError):
        reranker.rerank(QUERY, released, top_n=2)
    with pytest.raises(EgressDeniedError, match=SPENT):
        bounded(lambda: reranker.rerank(QUERY, released, top_n=2))

    assert len(double.requests) == 1


def test_a_refused_attempt_sends_nothing_and_spends_nothing(double):
    reranker = cohere_reranker(double.client())
    embeddings = providers.CohereEmbeddings(double.client(), config(), reranker.boundary)
    released = released_rerank(reranker.boundary, QUERY)

    with pytest.raises(EgressDeniedError, match="another query"):
        reranker.rerank("otra consulta", released, top_n=2)
    for input_type in ("search_document", "search_query"):
        with pytest.raises(EgressDeniedError, match="not released"):
            embeddings.embed(released, input_type=input_type)
    assert double.requests == []

    reranker.rerank(QUERY, released, top_n=2)
    assert len(double.requests) == 1


def test_only_release_rerank_issues_a_release_that_can_be_sent(double):
    reranker = cohere_reranker(double.client())
    released = released_rerank(reranker.boundary, QUERY)
    remade = Released(list(released), boundary=reranker.boundary, operation=RERANK, query=QUERY)

    for unissued in (remade, released.batch(0, len(released))):
        with pytest.raises(EgressDeniedError, match=SPENT):
            reranker.rerank(QUERY, unissued, top_n=len(unissued))
    with pytest.raises(TypeError):
        copy.copy(released)

    assert double.requests == []


def test_two_calls_that_both_passed_every_check_send_once(double, monkeypatch):
    reranker = cohere_reranker(double.client())
    gate = reranker.boundary
    released = released_rerank(gate, QUERY)
    both = threading.Barrier(2, timeout=30)
    canonical = gate.canonical

    def wait_for_the_other():  # the last reading before the release is taken
        result = canonical()
        both.wait()
        return result

    monkeypatch.setattr(gate, "canonical", wait_for_the_other)

    attempts = [Aside(lambda: reranker.rerank(QUERY, released, top_n=2)) for _ in range(2)]
    assert all([attempt.wait(40) for attempt in attempts])

    assert sorted(type(a.error).__name__ for a in attempts) == ["EgressDeniedError", "NoneType"]
    assert len(double.requests) == 1


class HeldDouble(CohereDouble):
    """Does not answer until it is told to."""

    def __init__(self) -> None:
        super().__init__()
        self.arrived, self.answer = threading.Event(), threading.Event()

    def handle(self, request):
        response = super().handle(request)
        self.arrived.set()
        assert self.answer.wait(timeout=30)
        return response


def test_a_release_is_spent_before_the_provider_answers():
    double = HeldDouble()
    reranker = cohere_reranker(double.client())
    released = released_rerank(reranker.boundary, QUERY)

    first = Aside(lambda: reranker.rerank(QUERY, released, top_n=2))
    assert double.arrived.wait(timeout=10)
    second = Aside(lambda: reranker.rerank(QUERY, released, top_n=2))
    try:
        refused = second.wait()  # while the first is still in flight
    finally:
        double.answer.set()

    assert refused and isinstance(second.error, EgressDeniedError)
    assert first.outcome().items and len(double.requests) == 1


def _with_a_second_use_at(step: int, first, second) -> tuple[Aside, Aside | None]:
    """Runs ``first`` and, just before its ``step``-th bytecode instruction in the boundary or in
    the adapter, the whole of ``second``; ``first`` then goes on. No timing is involved."""
    traced = {boundary_module.__file__, providers.__file__}
    seen = 0
    injected: list[Aside] = []

    def trace(frame, event, _):
        nonlocal seen
        if frame.f_code.co_filename not in traced:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            if seen == step:
                injected.append(Aside(second))
                injected[0].wait()  # if it waits for the first, that is found below
            seen += 1
        return trace

    def run_first():
        # CPython 3.12 only reports instructions if a frame already asks when tracing starts.
        sys._getframe().f_trace_opcodes = True
        sys.settrace(trace)  # this thread only
        try:
            return first()
        finally:
            sys.settrace(None)

    one = Aside(run_first)
    assert one.wait(30), "the first consumer waited for the second"
    return one, injected[0] if injected else None


def test_no_point_of_a_first_use_lets_a_second_one_through(double, monkeypatch):
    """A check and a consumption made in two steps leave a point between them where a second use
    gets through. Every such point of the boundary and the adapter is tried, one at a time.

    Covered: one switch to a complete second use, at any instruction of those two modules. Not
    covered: a consumption moved to another module, or interleavings with more switches."""
    reranker = cohere_reranker(double.client())
    gate = reranker.boundary
    snapshot = canonical_snapshot(gate)
    candidates = candidates_of(snapshot)[:2]
    review = gate.review(snapshot)
    allowed = {c.retrieval_unit_id for c in candidates}
    canonical = gate.canonical()
    monkeypatch.setattr(gate, "canonical", lambda: canonical)  # read once, to try many points

    step, winners = 0, set()
    while True:
        released, _, _ = gate.release_rerank(QUERY, candidates, review, allowed)
        double.requests.clear()

        def use(release=released):
            return reranker.rerank(QUERY, release, top_n=2)

        first, second = _with_a_second_use_at(step, use, use)
        if second is None:  # past the last instruction
            break
        assert second.wait(0), f"at instruction {step} the second consumer waited for the first"
        errors = [first.error, second.error]
        assert errors.count(None) == 1, f"at instruction {step}: {errors}"
        assert any(isinstance(e, EgressDeniedError) for e in errors)
        assert len(double.requests) == 1, f"at instruction {step} the texts left twice"
        winners.add("first" if first.error is None else "second")
        step += 1

    # Not vacuous: many points were tried, on both sides of the consumption.
    assert step > 100 and winners == {"first", "second"}, (step, winners)


class RecordedLock:
    """Stands for the lock of a release and notes how it is taken. It never waits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.taken: list[tuple[bool, float]] = []

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        self.taken.append((blocking, timeout))
        return self._lock.acquire(blocking=False)


def test_a_release_is_taken_by_one_non_blocking_operation(double):
    """A contract on the mechanism, not on a race: each use asks the lock once, without waiting,
    and nothing else of it."""
    reranker = cohere_reranker(double.client())
    released = released_rerank(reranker.boundary, QUERY)
    released.single_use = lock = RecordedLock()

    reranker.rerank(QUERY, released, top_n=2)
    with pytest.raises(EgressDeniedError, match=SPENT):
        reranker.rerank(QUERY, released, top_n=2)

    assert lock.taken == [(False, -1), (False, -1)] and len(double.requests) == 1


def test_the_batches_of_an_embedding_release_are_still_sent(double):
    embeddings = cohere_embeddings(double.client())
    released = released_documents(embeddings.boundary, 5)

    for start in range(0, len(released), 2):
        embeddings.embed(released.batch(start, 2), input_type="search_document")

    assert [t for _, body in double.requests for t in body["texts"]] == list(released)
    assert len(double.requests) == 3 and released.single_use is None


# --------------------------------------------------------------------------- no way round


def _forged(gate, operation, query=None) -> Released:
    return Released(["Texto ajeno"], boundary=gate, operation=operation, query=query)


@pytest.mark.parametrize(
    "make",
    [
        lambda gate: ["Texto ajeno"],
        lambda gate: list(released_documents(gate)),
        lambda gate: released_documents(gate)[:1],
        lambda gate: released_documents(boundary()),
        lambda gate: released_rerank(gate, "q"),
        lambda gate: _forged(gate, EMBED_DOCUMENTS),
    ],
    ids=["plain", "copy", "slice", "another-boundary", "another-operation", "forged"],
)
def test_the_embedding_adapter_sends_only_what_its_boundary_released(double, make):
    embeddings = cohere_embeddings(double.client())

    with pytest.raises(EgressDeniedError):
        embeddings.embed(make(embeddings.boundary), input_type="search_document")

    assert double.requests == []


@pytest.mark.parametrize(
    "make",
    [
        lambda gate: ["Texto ajeno"],
        lambda gate: released_documents(gate),
        lambda gate: released_rerank(gate, "otra consulta"),
        lambda gate: _forged(gate, RERANK, "q"),
    ],
    ids=["plain", "documents-release", "another-query", "forged"],
)
def test_the_rerank_adapter_sends_only_what_its_boundary_released(double, make):
    reranker = cohere_reranker(double.client())

    with pytest.raises(EgressDeniedError):
        reranker.rerank("q", make(reranker.boundary), top_n=1)

    assert double.requests == []


def test_a_query_release_is_one_text_and_no_other_input_type_exists(double):
    embeddings = cohere_embeddings(double.client())
    gate = embeddings.boundary

    with pytest.raises(EgressDeniedError):
        embeddings.embed(released_documents(gate), input_type="search_query")
    with pytest.raises(EgressDeniedError):
        embeddings.embed(gate.release_query("q"), input_type="search_document")
    with pytest.raises(EgressDeniedError):
        embeddings.embed(released_documents(gate), input_type="classification")

    assert double.requests == []


@pytest.mark.parametrize("adapter", [providers.CohereEmbeddings, providers.CohereReranker])
def test_an_adapter_cannot_exist_without_a_boundary(double, adapter):
    with pytest.raises(TypeError):
        adapter(double.client(), config())
    for nothing in (None, object()):
        with pytest.raises(EgressDeniedError):
            adapter(double.client(), config(), nothing)


def test_the_only_sdk_calls_are_behind_the_boundary_check():
    package = Path(providers.__file__).resolve().parents[1]
    calls = {
        path.name: found
        for path in package.rglob("*.py")
        if (found := re.findall(r"client\.(?:embed|rerank|embed_jobs|chat)\b", path.read_text()))
    }
    assert calls == {"providers.py": ["client.embed", "client.rerank"]}

    source = Path(providers.__file__).read_text()
    for call in ("self._client.embed(", "self._client.rerank("):
        before = source[: source.index(call)]
        method = before[before.rindex("    def ") :]
        assert "self.boundary.check(" in method
