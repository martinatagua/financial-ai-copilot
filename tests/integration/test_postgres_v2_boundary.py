"""The provider data boundary on a real, ISOLATED PostgreSQL 17. SYNTHETIC documents.

No Cohere call: the real SDK answers from memory. Each test asserts what that in-memory API
received. The tests that need pgvector are skipped on the plain postgres image; the decision about
what is stored is tested everywhere.
"""

import hashlib
import json
import logging
import traceback

import psycopg
import pytest

import pg_regulatory_support as support
from financial_ai_copilot.ingestion import store as ingestion_store
from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import providers, store
from financial_ai_copilot.retrieval.boundary import (
    EgressDeniedError,
    EgressNotAuthorizedError,
    read_persisted,
)
from financial_ai_copilot.retrieval.search import Retriever, Strategy
from financial_ai_copilot.retrieval.temporal import TemporalContext, parse_date
from financial_ai_copilot.tools import AnalystContext
from pg_isolation import clear_working_settings, verify_isolated_server
from v2_ingestion_support import copy_root, edit_source
from v2_retrieval_support import (
    MARKERS_0004,
    CohereDouble,
    add_document,
    boundary,
    bounded,
    build_and_embed,
    cohere_embeddings,
    cohere_reranker,
    config,
    reset_database,
    two_file_root,
)

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

CONFIG = config()
INDEX = CONFIG.chunking.index_id
NOW = TemporalContext.current(parse_date("2026-12-18"))
ANA = AnalystContext(analyst_id="ANL-DEMO-001")  # files 0001 to 0003
BRUNO = AnalystContext(analyst_id="ANL-DEMO-002")  # file 0004
QUERY = "ventas netas"
EGRESS = ["--allow-paid-api", "--allow-synthetic-data-egress"]


def _connect() -> psycopg.Connection:
    return psycopg.connect(CONNINFO, autocommit=True)


def _has_vector() -> bool:
    with _connect() as conn:
        return ingestion_store.pgvector_version(conn) is not None


@pytest.fixture(scope="module", autouse=True)
def database():
    verify_isolated_server(CONNINFO)  # before any write, and before any drop
    yield
    with _connect() as conn:
        conn.execute("DROP SCHEMA IF EXISTS v2_ingestion CASCADE")


@pytest.fixture(scope="module")
def two_files(tmp_path_factory):
    return two_file_root(tmp_path_factory.mktemp("boundary_two_files"))


def _index(root) -> None:
    reset_database(CONNINFO, root)
    build_and_embed(CONNINFO, CONFIG)


@pytest.fixture
def canonical(database):
    _index(None)


@pytest.fixture
def mixed(database, two_files):
    """The canonical corpus and a correctly ingested SYN-EXP-0004."""
    _index(two_files)


@pytest.fixture
def pgvector(database):
    if not _has_vector():
        pytest.skip("pgvector is not installed on this server")


def _review():
    gate = boundary()
    with _connect() as conn:
        return gate, gate.review(read_persisted(conn, INDEX))


def _units() -> dict[tuple[str, str], str]:
    """(document, unit) -> stored content."""
    with _connect() as conn:
        return {
            (row[0], row[1]): row[2]
            for row in conn.execute(
                "SELECT document_id, retrieval_unit_id, content "
                "FROM v2_ingestion.retrieval_units WHERE index_id = %s",
                (INDEX,),
            )
        }


def _sent(double: CohereDouble, path: str = "/v2/embed") -> list[str]:
    key = "texts" if path == "/v2/embed" else "documents"
    return [text for url, body in double.requests if url == path for text in body[key]]


def _last_run(run_type: str):
    with _connect() as conn:
        return conn.execute(
            "SELECT status, outcome FROM v2_ingestion.retrieval_runs WHERE run_type = %s "
            "ORDER BY started_at DESC LIMIT 1",
            (run_type,),
        ).fetchone()


def _traces() -> str:
    with _connect() as conn:
        rows = conn.execute("SELECT config, outcome FROM v2_ingestion.retrieval_runs").fetchall()
    return json.dumps(rows, ensure_ascii=False)


def _embed(double: CohereDouble) -> store.EmbedReport:
    with _connect() as conn:
        return store.embed_index(conn, CONFIG, cohere_embeddings(double.client()))


def _cohere_vectors() -> int:
    with _connect() as conn:
        return conn.execute(
            "SELECT count(*) FROM v2_ingestion.retrieval_embeddings WHERE provider = 'cohere'"
        ).fetchone()[0]


def _retriever(**overrides) -> Retriever:
    values = {
        "embeddings": providers.SimulatedEmbeddings(),
        "reranker": providers.SimulatedReranker(),
        **overrides,
    }
    return Retriever(CONNINFO, CONFIG, **values)


# --------------------------------------------------------------------------- the decision


def test_a_real_canonical_index_is_eligible_from_file_to_unit(canonical):
    gate, review = _review()

    assert len(review.eligible) == 8 and review.rejected == ()
    verified = {u.retrieval_unit_id: u.content for d in review.eligible.values() for u in d.units}
    assert verified == {unit: content for (_, unit), content in _units().items()}
    released = gate.release_documents(
        review, [hashlib.sha256(t.encode()).hexdigest() for t in verified.values()]
    )
    assert sorted(released) == sorted(verified.values())


def test_an_extra_ingested_document_is_outside_the_boundary(mixed):
    gate, review = _review()

    [rejection] = review.rejected
    assert (rejection.document_id, rejection.ingestion_status) == ("SYN-EXP-0004", "INGESTED")
    assert rejection.reasons == ("NOT_IN_ALLOWLIST",) and rejection.blocking
    assert set(rejection.units) == {u for d, u in _units() if d == "SYN-EXP-0004"}
    with pytest.raises(EgressDeniedError):
        gate.release_documents(review, [])


@pytest.mark.parametrize(
    "statement, reason",
    [
        (
            "UPDATE v2_ingestion.documents SET source_path = 'tests/elsewhere.md' "
            "WHERE document_id = 'SYN-ESF-0003'",
            "METADATA_MISMATCH:source_path",
        ),
        (
            "UPDATE v2_ingestion.documents SET content_sha256 = repeat('0', 64) "
            "WHERE document_id = 'SYN-ESF-0003'",
            "CONTENT_HASH_MISMATCH",
        ),
        (
            "UPDATE v2_ingestion.retrieval_units SET content = 'Texto alterado', content_sha256 = "
            "encode(sha256(convert_to('Texto alterado', 'UTF8')), 'hex') "
            "WHERE retrieval_unit_id = (SELECT min(retrieval_unit_id) "
            "FROM v2_ingestion.retrieval_units WHERE document_id = 'SYN-ESF-0003')",
            "UNIT_CONTENT_MISMATCH",
        ),
        (
            "DELETE FROM v2_ingestion.retrieval_unit_elements WHERE retrieval_unit_id = "
            "(SELECT min(retrieval_unit_id) FROM v2_ingestion.retrieval_units "
            "WHERE document_id = 'SYN-ESF-0003')",
            "UNIT_ELEMENTS_MISMATCH",
        ),
    ],
    ids=["catalogue-metadata", "content", "unit-text", "unit-elements"],
)
def test_a_persisted_discrepancy_is_found_and_nothing_is_repaired(canonical, statement, reason):
    with _connect() as conn:
        assert conn.execute(statement).rowcount >= 1
        before = read_persisted(conn, INDEX)
        gate = boundary()
        review = gate.review(before)
        after = read_persisted(conn, INDEX)

    [rejection] = review.rejected
    assert rejection.document_id == "SYN-ESF-0003" and reason in rejection.reasons
    assert rejection.blocking and before == after
    with pytest.raises(EgressDeniedError):
        gate.release_documents(review, [])


def test_the_database_itself_refuses_another_source_hash(canonical):
    with _connect() as conn, pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute("UPDATE v2_ingestion.documents SET source_sha256 = repeat('0', 64)")


# --------------------------------------------------------------------------- embed


def test_embed_sends_the_canonical_units_and_records_the_decision(pgvector, canonical):
    double = CohereDouble()

    report = _embed(double)

    assert sorted(_sent(double)) == sorted(set(_units().values()))
    status, outcome = _last_run("EMBED")
    assert status == "SUCCEEDED" and report.created == _cohere_vectors() > 0
    assert outcome["egress"]["decision"] == "ALLOWED"
    assert len(outcome["egress"]["eligible"]) == 8 and outcome["egress"]["rejected"] == []


def test_a_mixed_index_sends_nothing_at_all(pgvector, mixed):
    double = CohereDouble()

    with pytest.raises(EgressDeniedError, match="SYN-EXP-0004"):
        _embed(double)

    assert double.requests == [] and _cohere_vectors() == 0
    status, outcome = _last_run("EMBED")
    assert status == "FAILED" and outcome["error"] == "EgressDeniedError"
    assert outcome["egress"]["decision"] == "REFUSED"
    [rejected] = outcome["egress"]["rejected"]
    assert rejected["document_id"] == "SYN-EXP-0004" and rejected["units"]
    assert rejected["reasons"] == ["NOT_IN_ALLOWLIST"]
    assert rejected["source_sha256"] and rejected["content_sha256"]
    assert not [m for m in MARKERS_0004 if m in _traces()]


def test_a_document_in_review_is_left_out_of_the_batch(pgvector, canonical):
    with _connect() as conn, conn.transaction():
        conn.execute(
            "INSERT INTO v2_ingestion.document_warnings "
            "(document_id, document_version, warning_code, object_type, reason) "
            "VALUES ('SYN-ESF-0003', '1.0', 'EXTRACTION_CHANGED', 'DOCUMENT', 'synthetic test')"
        )
        conn.execute(
            "UPDATE v2_ingestion.documents SET ingestion_status = 'NEEDS_REVIEW' "
            "WHERE document_id = 'SYN-ESF-0003'"
        )
    double = CohereDouble()

    _embed(double)

    held = {content for (document, _), content in _units().items() if document == "SYN-ESF-0003"}
    assert held and _sent(double) and not held & set(_sent(double))
    [rejected] = _last_run("EMBED")[1]["egress"]["rejected"]
    assert rejected["reasons"] == ["INGESTION_STATUS_NEEDS_REVIEW"]


def test_a_blocked_document_is_reported_and_never_sent(pgvector, database, tmp_path):
    root = copy_root(tmp_path)
    add_document(
        root,
        "SYN-BLK-0001_v1.0.md",
        b"---\ndocument_id: SYN-BLK-0001\nversion: 1.0\n---\n# Bloqueado\n\n![imagen](x.png)\n",
        document_type="CREDIT_FILE",
        document_scope="APPLICATION",
        application_id="SYN-APP-0003",
        trust_level="TRUSTED",
        origin="INTERNAL_CREDIT_FILE",
        verification_status="NOT_VERIFIED",
    )
    _index(root)
    with _connect() as conn:
        status = conn.execute(
            "SELECT ingestion_status FROM v2_ingestion.documents WHERE document_id = 'SYN-BLK-0001'"
        ).fetchone()[0]
    double = CohereDouble()

    _embed(double)

    assert status != "INGESTED"
    assert not [t for t in _sent(double) if "Bloqueado" in t]
    [rejected] = _last_run("EMBED")[1]["egress"]["rejected"]
    assert rejected["document_id"] == "SYN-BLK-0001" and rejected["units"] == []
    assert f"INGESTION_STATUS_{status}" in rejected["reasons"]


def test_a_file_altered_after_the_ingestion_stops_the_embedding(pgvector, database, tmp_path):
    root = copy_root(tmp_path)
    _index(root)
    edit_source(root, "SYN-ESF-0003/1.0", "Activo", "Activo alterado", pin=False)
    gate = boundary(root=root, catalog_path=root / "catalog.json")
    double = CohereDouble()
    embeddings = providers.CohereEmbeddings(double.client(), CONFIG, gate)

    with _connect() as conn, pytest.raises(EgressDeniedError):
        store.embed_index(conn, CONFIG, embeddings)

    assert double.requests == []


# --------------------------------------------------------------------------- queries


def test_an_authorised_query_is_the_only_text_sent(pgvector, canonical):
    double = CohereDouble()
    _embed(double)
    double.requests.clear()

    _retriever(embeddings=cohere_embeddings(double.client())).search(
        QUERY, context=ANA, strategy=Strategy.DENSE, temporal=NOW
    )

    assert _sent(double) == [QUERY] and len(double.requests) == 1
    outcome = _last_run("SEARCH")[1]
    assert outcome["egress"]["query"]["decision"] == "ALLOWED"


def test_a_query_without_egress_authorisation_is_refused_and_recorded(pgvector, canonical):
    double = CohereDouble()
    _embed(double)
    double.requests.clear()
    search = _retriever(embeddings=cohere_embeddings(double.client(), authorized=False))

    with pytest.raises(EgressNotAuthorizedError):
        search.search(QUERY, context=ANA, strategy=Strategy.DENSE, temporal=NOW)

    assert double.requests == []
    status, outcome = _last_run("SEARCH")
    assert status == "FAILED" and outcome["error"] == "EgressNotAuthorizedError"
    assert outcome["egress"]["refused"] == {"reason": "EGRESS_NOT_AUTHORIZED"}
    assert "results" not in outcome


# --------------------------------------------------------------------------- rerank


def test_the_other_file_never_reaches_an_external_reranker(pgvector, mixed):
    """Its owner may search it; it still is not part of what may leave."""
    double = CohereDouble()

    outcome = _retriever(reranker=cohere_reranker(double.client())).search(
        QUERY, context=BRUNO, strategy=Strategy.RERANK, temporal=NOW
    )

    units = _units()
    sent = _sent(double, "/v2/rerank")
    assert sent and set(sent) <= {c for (d, _), c in units.items() if d.startswith("SYN-POL")}
    assert "SYN-EXP-0004" not in {s.unit.document_id for s in outcome.ranked}
    recorded = _last_run("SEARCH")[1]["egress"]["rerank"]
    assert recorded == outcome.trace["egress"]["rerank"]
    assert recorded["released"] == len(sent)
    assert {e["document_id"] for e in recorded["excluded"]} == {"SYN-EXP-0004"}
    assert all(e["reasons"] == ["NOT_IN_ALLOWLIST"] for e in recorded["excluded"])
    assert not [m for m in MARKERS_0004 if m in _traces() or m in json.dumps(double.requests)]


def test_a_tampered_candidate_is_excluded_and_the_reranker_adds_none(pgvector, canonical):
    with _connect() as conn:
        conn.execute(
            "DELETE FROM v2_ingestion.retrieval_unit_elements WHERE retrieval_unit_id IN "
            "(SELECT retrieval_unit_id FROM v2_ingestion.retrieval_units "
            "WHERE document_id = 'SYN-ESF-0003')"
        )
    double = CohereDouble()

    outcome = _retriever(reranker=cohere_reranker(double.client())).search(
        "activo corriente", context=ANA, strategy=Strategy.RERANK, temporal=NOW
    )

    sent = _sent(double, "/v2/rerank")
    held = {content for (document, _), content in _units().items() if document == "SYN-ESF-0003"}
    assert sent and not held & set(sent)
    assert [s.unit.content for s in outcome.ranked] != [] and len(outcome.ranked) == len(sent)
    assert {s.unit.content for s in outcome.ranked} == set(sent)
    excluded = outcome.trace["egress"]["rerank"]["excluded"]
    assert {e["document_id"] for e in excluded} == {"SYN-ESF-0003"}
    assert all("UNIT_ELEMENTS_MISMATCH" in e["reasons"] for e in excluded)


def test_an_unauthorised_file_is_never_a_candidate_of_the_request(pgvector, mixed):
    double = CohereDouble()

    _retriever(reranker=cohere_reranker(double.client())).search(
        "crédito Wara", context=ANA, strategy=Strategy.RERANK, temporal=NOW
    )

    other = {content for (document, _), content in _units().items() if document == "SYN-EXP-0004"}
    assert _sent(double, "/v2/rerank") and not other & set(_sent(double, "/v2/rerank"))


# --------------------------------------------------------------------------- analysts

# SYN-APP-0003 is of ANA and SYN-APP-0004 of BRUNO. Every document of SYN-APP-0003 is canonical and
# intact, so only the authorisation of the analyst can keep it out of BRUNO's request.


def _documents_of_file(application_id: str) -> set[str]:
    with _connect() as conn:
        return {
            row[0]
            for row in conn.execute(
                "SELECT u.content FROM v2_ingestion.retrieval_units u "
                "JOIN v2_ingestion.documents d USING (document_id, document_version) "
                "WHERE u.index_id = %s AND d.application_id = %s",
                (INDEX, application_id),
            )
        }


def _reranked_for(context: AnalystContext, query: str):
    double = CohereDouble()
    outcome = _retriever(reranker=cohere_reranker(double.client())).search(
        query, context=context, strategy=Strategy.RERANK, temporal=NOW
    )
    return outcome, set(_sent(double, "/v2/rerank"))


def test_an_eligible_document_of_another_analyst_is_never_sent(pgvector, canonical):
    query = "ventas netas, activo corriente y deuda de Quilla"
    file_0003 = _documents_of_file("SYN-APP-0003")

    _, owner_sent = _reranked_for(ANA, query)
    stranger, stranger_sent = _reranked_for(BRUNO, query)

    assert file_0003 & owner_sent  # the control: the same query does send them to their analyst
    assert stranger_sent and not file_0003 & stranger_sent
    assert {s.unit.application_id for s in stranger.ranked} == {None}  # shared policy only
    # SQL authorisation removed them first: the boundary never had to exclude one.
    assert stranger.trace["egress"]["rerank"]["excluded"] == []
    assert stranger.trace["allowed_applications"] == ["SYN-APP-0004"]


def test_each_analyst_sends_only_the_own_file(pgvector, mixed):
    other = _documents_of_file("SYN-APP-0004")

    ana, ana_sent = _reranked_for(ANA, "crédito Wara y ventas")

    assert other and not other & ana_sent
    assert "SYN-EXP-0004" not in json.dumps(ana.trace["egress"])  # never even a candidate


def test_an_assignment_revoked_before_the_send_is_honoured(pgvector, canonical, monkeypatch):
    """The authorisation is read again when the request is built, not only when it was searched."""
    file_0003 = _documents_of_file("SYN-APP-0003")
    release = Retriever._release

    def reassigned_first(self, *args):
        with _connect() as conn:
            conn.execute(
                "UPDATE public.applications SET assigned_analyst_id = 'ANL-DEMO-002' "
                "WHERE application_id = 'SYN-APP-0003'"
            )
        return release(self, *args)

    monkeypatch.setattr(Retriever, "_release", reassigned_first)

    outcome, sent = _reranked_for(ANA, "ventas netas")

    assert sent and not file_0003 & sent
    excluded = outcome.trace["egress"]["rerank"]["excluded"]
    assert excluded and all(e["reasons"] == ["NOT_AUTHORIZED_FOR_ANALYST"] for e in excluded)


def test_a_kept_release_cannot_send_again_after_the_access_is_revoked(pgvector, canonical):
    file_0003 = _documents_of_file("SYN-APP-0003")
    double = CohereDouble()
    reranker = cohere_reranker(double.client())
    kept = []
    release = reranker.boundary.release_rerank

    def keeping(*args):
        result = release(*args)
        kept.append(result[0])
        return result

    reranker.boundary.release_rerank = keeping
    _retriever(reranker=reranker).search(
        "ventas netas", context=ANA, strategy=Strategy.RERANK, temporal=NOW
    )
    [released] = kept
    assert file_0003 & set(released) and len(double.requests) == 1

    with _connect() as conn:
        conn.execute(
            "UPDATE public.applications SET assigned_analyst_id = 'ANL-DEMO-002' "
            "WHERE application_id = 'SYN-APP-0003'"
        )
    with pytest.raises(EgressDeniedError, match="sent only once"):
        bounded(lambda: reranker.rerank("ventas netas", released, top_n=len(released)))

    assert len(double.requests) == 1  # nothing left again


def test_embed_in_several_batches_sends_every_unit_once(pgvector, canonical):
    small = CONFIG.model_copy(
        update={"embedding": CONFIG.embedding.model_copy(update={"batch_size": 7})}
    )
    double = CohereDouble()

    with _connect() as conn:
        report = store.embed_index(
            conn, small, cohere_embeddings(double.client(), small), max_calls=None
        )

    assert report.calls == len(double.requests) > 1
    assert sorted(_sent(double)) == sorted(set(_units().values()))
    assert report.created == len(_sent(double)) == _cohere_vectors()


def test_unverified_figures_of_an_intact_document_are_sent(pgvector, canonical):
    double = CohereDouble()

    _embed(double)

    with _connect() as conn:
        unverified = {
            row[0]
            for row in conn.execute(
                "SELECT content FROM v2_ingestion.retrieval_units "
                "WHERE index_id = %s AND verification_status = 'NOT_VERIFIED'",
                (INDEX,),
            )
        }
    assert unverified and unverified <= set(_sent(double))


# --------------------------------------------------------------------------- privacy of queries

CANARY = "CANARY-PRIVATE-CUSTOMER-QUERY-938271"
# The other words are found in the documents and name dates, amounts and versions.
PRIVATE = f"{CANARY}: ventas netas y flujo de caja de julio de 2026 por S/ 90,000"
FRAGMENTS = ("canary", "938271", "julio", "ventas netas", '2026-07"', "90000", "pct:")


def _stored_everything() -> str:
    """Every row of every table of the database, as text."""
    with _connect() as conn:
        tables = conn.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_schema IN ('public', 'v2_ingestion') AND table_type = 'BASE TABLE'"
        ).fetchall()
        rows = [
            row[0]
            for schema, table in tables
            for row in conn.execute(f'SELECT t::text FROM "{schema}"."{table}" t')
        ]
    assert len(tables) > 5 and rows
    return "\n".join(rows)


def _clean(*texts: str) -> None:
    joined = " ".join(texts)
    # Tracebacks quote source lines: the name of the variable is not a leak, its value is.
    assert "private-customer" not in joined.lower() and "938271" not in joined


def _assert_nothing_of_the_query_was_kept() -> dict:
    trace = _last_run("SEARCH")[1]
    assert trace["query"] == {
        "sha256": hashlib.sha256(PRIVATE.encode()).hexdigest(),
        "characters": len(PRIVATE),
    }
    _clean(_stored_everything())
    kept = json.dumps(trace, ensure_ascii=False).lower()
    assert not [f for f in FRAGMENTS if f in kept]
    assert "matched_terms" not in kept and "matched_lexemes" not in kept
    return trace


def _everything_logged(caplog) -> str:
    return caplog.text + repr([record.__dict__ for record in caplog.records])


def test_a_lexical_search_keeps_a_hash_and_counts_not_the_words(canonical, caplog):
    caplog.set_level(logging.DEBUG)

    outcome = _retriever().search(PRIVATE, context=ANA, strategy=Strategy.LEXICAL, temporal=NOW)

    trace = _assert_nothing_of_the_query_was_kept()
    assert outcome.ranked[0].detail["matched_lexemes"]  # in memory, the search is unchanged
    assert trace["results"][0]["matched_lexeme_count"] > 0
    assert trace["request_id"] == outcome.run_id
    _clean(_everything_logged(caplog), json.dumps(outcome.trace), repr(outcome))


def test_an_authorised_query_leaves_alone_and_is_not_kept(pgvector, canonical, caplog):
    double = CohereDouble()
    _embed(double)
    double.requests.clear()
    caplog.set_level(logging.DEBUG)

    outcome = _retriever(
        embeddings=cohere_embeddings(double.client()), reranker=cohere_reranker(double.client())
    ).search(PRIVATE, context=ANA, strategy=Strategy.RERANK, temporal=NOW)

    [(_, embed), (_, rerank)] = double.requests
    assert embed["texts"] == [PRIVATE] and rerank["query"] == PRIVATE
    assert set(rerank) == {"model", "query", "documents", "top_n", "max_tokens_per_doc"}
    assert set(rerank["documents"]) <= set(_units().values())  # canonical units, nothing else
    for context_data in (ANA.analyst_id, str(outcome.run_id)):
        assert context_data not in json.dumps([embed, rerank])
    trace = _assert_nothing_of_the_query_was_kept()
    assert trace["egress"]["query"] == {
        "operation": "EMBED_QUERY",
        "provider": "cohere",
        "model": "embed-v5.0-fast",
        "decision": "ALLOWED",
        "authorization": "operator, synthetic data egress",
    }
    assert trace["egress"]["rerank"]["model"] == "rerank-v5.0-pro"
    _clean(_everything_logged(caplog), json.dumps(outcome.trace), repr(outcome))


def test_a_refused_query_is_not_kept_or_repeated(pgvector, canonical, caplog):
    double = CohereDouble()
    _embed(double)
    double.requests.clear()
    caplog.set_level(logging.DEBUG)
    search = _retriever(embeddings=cohere_embeddings(double.client(), authorized=False))

    with pytest.raises(EgressNotAuthorizedError) as refused:
        search.search(PRIVATE, context=ANA, strategy=Strategy.DENSE, temporal=NOW)

    assert double.requests == []
    trace = _assert_nothing_of_the_query_was_kept()
    assert trace["egress"]["query"]["decision"] == "REFUSED"
    assert trace["egress"]["refused"] == {"reason": "EGRESS_NOT_AUTHORIZED"}
    error = refused.value
    _clean(
        str(error),
        "".join(traceback.format_exception(error)),
        json.dumps(error.search_trace),
        _everything_logged(caplog),
    )


def test_the_command_line_output_and_json_trace_do_not_repeat_the_query(
    canonical, command_line, capsys, caplog
):
    caplog.set_level(logging.DEBUG)

    assert cli.main(["search", PRIVATE]) == 0
    assert cli.main(["search", "--json", PRIVATE]) == 0

    output = capsys.readouterr()
    assert "sha256" in output.out
    _clean(output.out, output.err, _everything_logged(caplog), _stored_everything())


# --------------------------------------------------------------------------- command line


@pytest.fixture
def command_line(monkeypatch):
    double = CohereDouble()
    client = double.client()
    clear_working_settings(monkeypatch, CONNINFO)
    monkeypatch.delenv(providers.ENDPOINT_VARIABLE, raising=False)
    monkeypatch.delenv(cli.ANALYST_VARIABLE, raising=False)
    monkeypatch.setattr(providers, "cohere_client", lambda **_: client)
    return double


def test_the_command_line_needs_the_egress_flag(pgvector, canonical, command_line, capsys):
    assert cli.main(["embed", "--allow-paid-api"]) == 4
    assert "PENDING_DATA_EGRESS_AUTHORIZATION" in capsys.readouterr().err
    assert command_line.requests == []

    assert cli.main(["embed", *EGRESS]) == 0
    assert "8 documentos elegibles, 0 rechazados" in capsys.readouterr().out
    assert command_line.requests


def test_the_command_line_says_what_was_rejected(pgvector, mixed, command_line, capsys):
    assert cli.main(["embed", *EGRESS]) == 3

    error = capsys.readouterr().err
    assert "SYN-EXP-0004/1.0 NOT_IN_ALLOWLIST" in error and "unidades: SYN-EXP-0004/" in error
    assert not [m for m in MARKERS_0004 if m in error]
    assert command_line.requests == []
