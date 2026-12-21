"""``PostgresRegulatoryRetriever`` against a real, ISOLATED PostgreSQL (SYNTHETIC corpus only).

Covers ``search`` (full-text, ranking, filters, limit, hostile text), ``get_by_provision_id``,
the conversion of rows to the domain, the real grounding gate over real rows, and the failure
modes. Runs only when ``TEST_DATABASE_URL`` points to the throwaway cluster
(``cluster_name=fac_isolated_test``); otherwise the module is skipped. Case ids (R1.., L1..) appear
in the test names. Expectations come from the synthetic registers; a difference between an
expectation and the observed behaviour is investigated, not adapted.
"""

from datetime import date

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

import pg_regulatory_support as support
from financial_ai_copilot import evidence as ev
from financial_ai_copilot.agent import run_agent
from financial_ai_copilot.regulatory_registry import REGULATORY_REFERENCE_DATE
from financial_ai_copilot.regulatory_retrieval import (
    _ELIGIBLE_PREDICATE,
    RESULT_LIMIT,
    PostgresRegulatoryRetriever,
    RetrievalUnavailableError,
    RetrievedProvision,
)
from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID
from financial_ai_copilot.tools import AnalystContext
from pg_isolation import clear_working_settings, verify_isolated_server
from synthetic_support import cite, retrieved

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

SNAPSHOT = support.canonical_snapshot()
ELIGIBLE = {c.provision_id for c in SNAPSHOT.chunks if c.grounding_eligible}
EXCLUDED = {c.provision_id for c in SNAPSHOT.chunks if not c.grounding_eligible}
ANALYST = AnalystContext(analyst_id=DEMO_ANALYST_ID)
EMPTY_SCHEMA = "fac_g135_empty"


@pytest.fixture(scope="module", autouse=True)
def database():
    verify_isolated_server(CONNINFO)
    patch = pytest.MonkeyPatch()
    clear_working_settings(patch, CONNINFO)
    support.reset_to(CONNINFO, SNAPSHOT)
    with psycopg.connect(CONNINFO) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {EMPTY_SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {EMPTY_SCHEMA}")
    yield
    with psycopg.connect(CONNINFO) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {EMPTY_SCHEMA} CASCADE")
    support.reset_to(CONNINFO, SNAPSHOT)
    patch.undo()


@pytest.fixture
def retriever():
    return PostgresRegulatoryRetriever(CONNINFO)


def ids(outcome) -> list[str]:
    return [r.provision_id for r in outcome.results]


def conninfo_with(**changes) -> str:
    return make_conninfo(CONNINFO, **changes)


# --- search -----------------------------------------------------------------------------------


def test_r1_a_query_with_matches_returns_exactly_the_eligible_matching_provisions(retriever):
    outcome = retriever.search("capacidad de pago")

    assert outcome.query_status == "OK"
    assert set(ids(outcome)) == {"PRV-SYN-E01", "PRV-SYN-PD1"}
    assert outcome.excluded_match_count == 0
    assert outcome.reference_date == REGULATORY_REFERENCE_DATE
    assert outcome.result_limit == RESULT_LIMIT
    assert all(r.rank is not None and r.rank > 0 for r in outcome.results)


def test_r2_a_query_without_matches_is_ok_and_empty(retriever):
    outcome = retriever.search("tasa máxima de interés")

    assert (outcome.query_status, outcome.results, outcome.excluded_match_count) == ("OK", (), 0)


def test_r3_matches_that_are_all_excluded_are_only_counted(retriever):
    outcome = retriever.search("pruebas de estrés")

    assert outcome.query_status == "OK"
    assert outcome.results == ()
    assert outcome.excluded_match_count == 2  # X01 (repealed source) and X02 (pending validity)
    assert "estrés" not in outcome.model_dump_json()  # the excluded text is never returned


def test_r4_the_result_limit_and_the_excluded_count_cover_every_match(retriever):
    outcome = retriever.search("sintético")  # every provision of the corpus matches

    assert len(outcome.results) == RESULT_LIMIT == 5
    assert outcome.excluded_match_count == len(EXCLUDED) == 9
    assert all(r.grounding_eligible and r.source_controls_passed for r in outcome.results)
    assert all(r.status_at_cutoff == "IN_FORCE" for r in outcome.results)
    assert set(ids(outcome)) <= ELIGIBLE


def test_r4_the_order_is_rank_descending_then_provision_id_in_byte_order(retriever):
    outcome = retriever.search("sintético")

    expected = sorted(outcome.results, key=lambda r: (-r.rank, r.provision_id.encode()))
    assert list(outcome.results) == expected


def test_r5_the_same_query_returns_the_same_ordered_outcome(retriever):
    first = retriever.search("sintético")

    assert [retriever.search("sintético") for _ in range(3)] == [first] * 3


def test_r6_the_sql_eligibility_predicate_agrees_with_the_register():
    with psycopg.connect(CONNINFO) as conn:
        stored = {
            row[0]
            for row in conn.execute(
                "SELECT c.provision_id FROM chunks AS c JOIN documents AS d "
                f"ON d.source_id = c.source_id WHERE {_ELIGIBLE_PREDICATE}",
                {"reference_date": REGULATORY_REFERENCE_DATE},
            )
        }

    assert stored == ELIGIBLE and len(stored) == 14
    assert not stored & EXCLUDED


def test_r7_the_predicate_still_excludes_when_stored_flags_are_tampered_with(retriever):
    try:
        with psycopg.connect(CONNINFO) as conn:
            # Allowed by the table's CHECKs, but the source of X07 does not pass the controls.
            conn.execute(
                "UPDATE chunks SET grounding_eligible = true, exclusion_reasons = '{}' "
                "WHERE provision_id = 'PRV-SYN-X07'"
            )
            # A reference date different from the server's fixed one.
            conn.execute(
                "UPDATE chunks SET reference_date = date '2026-12-17' "
                "WHERE provision_id = 'PRV-SYN-E01'"
            )
        tampered_source = retriever.get_by_provision_id("PRV-SYN-X07")
        other_reference = retriever.get_by_provision_id("PRV-SYN-E01")
        searched = retriever.search("fuente sin verificar")
    finally:
        support.reset_to(CONNINFO, SNAPSHOT)

    assert (tampered_source.results, tampered_source.excluded_match_count) == ((), 1)
    assert (other_reference.results, other_reference.excluded_match_count) == ((), 1)
    assert searched.results == ()
    assert retriever.get_by_provision_id("PRV-SYN-E01").results  # restored


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ("de la el", "NO_SEARCH_TERMS"),
        ("   ", "NO_SEARCH_TERMS"),
        ("", "NO_SEARCH_TERMS"),
        ("pago\x00", "QUERY_INVALID"),
        ("a" * 501, "QUERY_INVALID"),
        (None, "QUERY_INVALID"),
        (42, "QUERY_INVALID"),
    ],
)
def test_r8_queries_that_cannot_be_searched_are_reported_not_raised(retriever, query, status):
    outcome = retriever.search(query)

    assert (outcome.query_status, outcome.results, outcome.excluded_match_count) == (status, (), 0)


@pytest.mark.parametrize(
    "query",
    [
        "'; DROP TABLE chunks; --",
        "capacidad & !pago | (x)",
        "capacidad:* <-> pago",
        "\\' OR 1=1 --",
        "%s %(query)s {0}",
    ],
)
def test_r8_hostile_query_text_is_data_and_changes_nothing(retriever, query):
    before = support.table_fingerprint(CONNINFO)

    outcome = retriever.search(query)

    assert outcome.query_status in {"OK", "NO_SEARCH_TERMS"}
    assert set(ids(outcome)) <= ELIGIBLE
    assert support.table_fingerprint(CONNINFO) == before
    assert support.counts(CONNINFO) == {"documents": 5, "chunks": 23, "eligible": 14}


def test_r9_rows_are_converted_to_the_domain_model(retriever):
    result = retriever.search("umbrales de la tipificación").results[0]

    assert isinstance(result, RetrievedProvision)
    assert result.provision_id == "PRV-SYN-TYP-02" and result.source_id == "SRC-SYN-ALPHA"
    assert result.chunk_id == "CHK-PRV-SYN-TYP-02"
    assert isinstance(result.effective_from_date, date) and result.effective_to_date is None
    assert result.reference_date == REGULATORY_REFERENCE_DATE
    assert result.content_type == "registry_summary"
    assert result.is_registry_summary is True and result.is_verified_literal is False
    assert (result.grounding_eligible, result.used_as_grounding) == (True, True)
    assert (result.source_controls_passed, result.source_used_as_grounding) == (True, True)
    assert result.source_verification_status == "VERIFIED"
    assert result.rank is not None and result.rank == round(result.rank, 6)
    assert result.content.endswith("[SINTÉTICO: sin valor normativo]")


def test_r10_a_citation_of_a_retrieved_row_validates_and_the_others_do_not(retriever):
    outcome = retriever.search("capacidad de pago")
    e01 = next(r for r in outcome.results if r.provision_id == "PRV-SYN-E01")

    assert ev.validate_citation(cite(e01), outcome.results).valid
    cases = {
        "excluded and never retrieved": cite(retrieved("PRV-SYN-X01")),
        "invented identifier": cite(e01, provision_id="PRV-SYN-N99"),
        "literal quote of a summary": cite(e01, form=ev.CITATION_FORM_LITERAL_QUOTE),
        "altered fragment": cite(e01, fragment="un fragmento que no está en el registro"),
    }
    for label, citation in cases.items():
        assert not ev.validate_citation(citation, outcome.results).valid, label


def test_r10_the_real_gate_grounds_only_what_the_register_authorises(retriever):
    assessment = ev.assess_evidence("capacidad de pago", retriever.search("capacidad de pago"))

    assert assessment["decision"] == ev.REGULATORY_EVIDENCE
    assert [e["provision_id"] for e in assessment["evidence"]] == ["PRV-SYN-E01"]
    # PD1 was retrieved (eligible by the register) but its reservation is pending: not grounding.
    assert "PRV-SYN-PD1" not in str(assessment["evidence"])


@pytest.mark.parametrize(
    "topic",
    ["calendario de revisión", "régimen cooperativas", "excepciones información mínima"],
    ids=["context-only", "not-applicable", "human-review"],
)
def test_r10_provisions_that_cannot_ground_make_the_answer_abstain_without_them(topic):
    retriever = support.SpyRetriever(CONNINFO)
    state = run_agent(
        support.graph_over(retriever), f"Consulta normativa: {topic}", analyst=ANALYST
    )
    response = state["response"]

    assert retriever.searches and retriever.searches[0] == topic
    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert response["reason"] == ev.NO_ELIGIBLE_FOUNDATION
    assert response["evidence"] == response["context_sources"] == []
    assert response["applicability_limits"] == [] and response["citations"] == []


def test_r10_an_end_to_end_answer_over_postgres_cites_only_the_authorised_source():
    state = run_agent(
        support.graph_over(PostgresRegulatoryRetriever(CONNINFO)),
        "Consulta normativa: capacidad de pago",
        analyst=ANALYST,
    )
    response = state["response"]

    assert response["status"] == ev.REGULATORY_EVIDENCE
    assert [c["provision_id"] for c in response["citations"]] == ["PRV-SYN-E01"]


def test_r10_a_hostile_proposer_citing_an_excluded_provision_makes_the_answer_abstain():
    def hostile(request, candidates):
        return [cite(retrieved("PRV-SYN-X01"))]

    graph = support.graph_over(PostgresRegulatoryRetriever(CONNINFO), citation_proposer=hostile)
    response = run_agent(graph, "Consulta normativa: capacidad de pago", analyst=ANALYST)[
        "response"
    ]

    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert response["reason"] == ev.CITATION_VALIDATION_FAILED
    assert response["evidence"] == []


def test_r11_infrastructure_failures_raise_and_are_never_reported_as_no_evidence():
    secrets = [v for v in conninfo_to_dict(CONNINFO).values() if len(str(v)) > 1]
    failing = {
        "closed port": conninfo_with(port="1", connect_timeout="3"),
        "wrong password": conninfo_with(password="wrong-password-for-g135", connect_timeout="3"),
        "missing database": conninfo_with(dbname="fac_g135_missing_db", connect_timeout="3"),
        "no tables": conninfo_with(options=f"-c search_path={EMPTY_SCHEMA}", connect_timeout="3"),
    }
    for label, conninfo in failing.items():
        broken = PostgresRegulatoryRetriever(conninfo)
        for call in (
            lambda r: r.search("capacidad de pago"),
            lambda r: r.get_by_provision_id("PRV-SYN-TMP-01"),
        ):
            with pytest.raises(RetrievalUnavailableError) as raised:
                call(broken)
            message = str(raised.value)
            assert message.startswith("regulatory retrieval unavailable ("), label
            assert not any(str(secret) in message for secret in secrets), label
            assert "SELECT" not in message


def test_r12_searching_and_looking_up_never_write(retriever):
    before = support.row_versions(CONNINFO)
    fingerprint = support.table_fingerprint(CONNINFO)

    for query in ("capacidad de pago", "sintético", "pruebas de estrés", "tasa máxima"):
        retriever.search(query)
    for provision_id in ("PRV-SYN-TMP-01", "PRV-SYN-X01", "PRV-SYN-N99"):
        retriever.get_by_provision_id(provision_id)

    assert support.row_versions(CONNINFO) == before
    assert support.table_fingerprint(CONNINFO) == fingerprint


# --- exact lookup -----------------------------------------------------------------------------


def test_l1_the_temporal_provision_is_found_by_identifier(retriever):
    outcome = retriever.get_by_provision_id("PRV-SYN-TMP-01")

    assert outcome.query_status == "OK" and outcome.excluded_match_count == 0
    (result,) = outcome.results
    assert result.provision_id == "PRV-SYN-TMP-01" and result.source_id == "SRC-SYN-TEMPORAL"
    assert result.rank is None  # an exact lookup scores nothing
    assert result.effective_from == "2026-07-01"
    assert result.effective_from_date == date(2026, 7, 1) and result.effective_to_date is None
    assert result.effective_date_basis == "STATED_IN_SOURCE"
    assert result.content_type == "registry_summary" and result.is_verified_literal is False


@pytest.mark.parametrize("provision_id", sorted(c.provision_id for c in SNAPSHOT.chunks))
def test_l2_a_lookup_returns_a_row_exactly_when_the_register_makes_it_eligible(
    retriever, provision_id
):
    outcome = retriever.get_by_provision_id(provision_id)

    assert outcome.query_status == "OK"
    if provision_id in ELIGIBLE:
        assert ids(outcome) == [provision_id] and outcome.excluded_match_count == 0
    else:
        assert outcome.results == () and outcome.excluded_match_count == 1


@pytest.mark.parametrize("provision_id", ["PRV-SYN-N99", "PRV-OTHER-1", "PRV-SYN-TMP-99"])
def test_l3_a_well_formed_identifier_that_does_not_exist_is_ok_and_empty(retriever, provision_id):
    outcome = retriever.get_by_provision_id(provision_id)

    assert (outcome.query_status, outcome.results, outcome.excluded_match_count) == ("OK", (), 0)


@pytest.mark.parametrize(
    "provision_id",
    [
        "",
        "prv-syn-tmp-01",
        "PRV-",
        "PRV-SYN-TMP-01 ",
        "PRV-SYN-TMP-01'; --",
        "PRV-SYN-TMP-01 OR 1=1",
        "PRV-" + "A" * 101,
        None,
        123,
    ],
)
def test_l4_a_malformed_identifier_is_rejected_before_any_database_access(provision_id):
    closed_port = PostgresRegulatoryRetriever(conninfo_with(port="1", connect_timeout="2"))

    outcome = closed_port.get_by_provision_id(provision_id)  # would raise if it connected

    assert (outcome.query_status, outcome.results, outcome.excluded_match_count) == (
        "QUERY_INVALID",
        (),
        0,
    )


def test_l5_the_lookup_is_case_sensitive_on_the_stored_identifier(retriever):
    outcome = retriever.get_by_provision_id("PRV-SYN-tmp-01")  # well formed, but not stored

    assert (outcome.query_status, outcome.results, outcome.excluded_match_count) == ("OK", (), 0)


def test_l6_the_lookup_does_not_apply_the_claim_scope_the_gate_does(retriever):
    outcome = retriever.get_by_provision_id("PRV-SYN-TMP-01")
    assessment = ev.assess_evidence("", outcome)  # general scope (claim_scope=None)

    assert ids(outcome) == ["PRV-SYN-TMP-01"]  # retrieval only returns candidates
    assert assessment["decision"] == ev.INSUFFICIENT_EVIDENCE
    assert assessment["reason"] == ev.NO_ELIGIBLE_FOUNDATION
    scoped = ev.assess_evidence("", outcome, claim_scope="TEMPORAL_VALIDITY")
    assert scoped["decision"] == ev.REGULATORY_EVIDENCE
