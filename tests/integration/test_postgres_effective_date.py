"""``REGULATORY_EFFECTIVE_DATE`` and the regulatory demo over a real, ISOLATED PostgreSQL.

SYNTHETIC corpus only. The normative reference date is a fixed server constant
(2026-12-18, baked into each stored row and into every query), so "before / on / after the entry
into force" is exercised by loading registers whose ``effective_from`` / ``effective_to`` sit
before, on and after that date, not by changing the clock. Case ids (T1..) appear in the test
names.
"""

import json

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

import pg_regulatory_support as support
from financial_ai_copilot import effective_date as ed
from financial_ai_copilot import evidence as ev
from financial_ai_copilot import operations as ops
from financial_ai_copilot import regulatory_demo
from financial_ai_copilot.agent import run_agent, run_regulatory_effective_date
from financial_ai_copilot.db_setup import apply_schema
from financial_ai_copilot.seed_demo import seed
from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID
from financial_ai_copilot.tools import AnalystContext
from pg_isolation import clear_working_settings, verify_isolated_server

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

SNAPSHOT = support.canonical_snapshot()
ANALYST = AnalystContext(analyst_id=DEMO_ANALYST_ID)
TARGET = support.TEMPORAL_ID


@pytest.fixture(scope="module", autouse=True)
def database():
    verify_isolated_server(CONNINFO)
    with psycopg.connect(CONNINFO) as conn:
        apply_schema(conn)
    yield
    support.reset_to(CONNINFO, SNAPSHOT)


@pytest.fixture(autouse=True)
def canonical_corpus():
    support.reset_to(CONNINFO, SNAPSHOT)
    yield


def effective_date_response(retriever=None) -> dict:
    retriever = retriever or support.SpyRetriever(CONNINFO)
    return run_regulatory_effective_date(support.graph_over(retriever), analyst=ANALYST)["response"]


def assert_abstention(response: dict, reason: str) -> None:
    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert response["reason"] == reason
    assert "entry_into_force_date" not in response and "citation" not in response
    assert response["limits_notice"] == ed.LIMITS_NOTICE
    assert response["operation"] == "REGULATORY_EFFECTIVE_DATE"


def test_t1_the_synthetic_target_answers_with_its_entry_into_force_date():
    retriever = support.SpyRetriever(CONNINFO)
    state = run_regulatory_effective_date(support.graph_over(retriever), analyst=ANALYST)
    response = state["response"]

    assert response["status"] == ev.REGULATORY_EVIDENCE
    assert response["operation"] == "REGULATORY_EFFECTIVE_DATE"
    assert response["claim_scope"] == "TEMPORAL_VALIDITY"
    assert response["entry_into_force_date"] == "2026-07-01"
    assert response["date_nature"] == "entrada en vigor"
    assert response["date_basis"] == "STATED_IN_SOURCE"
    assert response["source"]["provision_id"] == TARGET
    assert response["citation"] == {
        "source_id": "SRC-SYN-TEMPORAL",
        "provision_id": TARGET,
        "form": ev.CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
        "validated": True,
    }
    assert response["grounding"]["grounding_scope"] == "TEMPORAL_VALIDITY_ONLY"
    assert response["limits_notice"] == ed.LIMITS_NOTICE
    assert retriever.lookups == [TARGET] and retriever.searches == []  # T9: exact, no text search


def test_t1_the_response_is_closed_and_names_neither_the_publication_date_nor_the_analyst():
    response = effective_date_response()
    blob = json.dumps(response, ensure_ascii=False).lower()

    assert set(response) <= ed.ALLOWED_KEYS
    assert "2026-05-15" not in blob  # the publication date of the synthetic source
    assert DEMO_ANALYST_ID.lower() not in blob
    assert all(token not in blob for token in ed.FORBIDDEN_TOKENS)
    assert "deja sin efecto" not in blob and "syn-0000" not in blob


@pytest.mark.parametrize(
    ("label", "edits", "expected"),
    [
        ("long before the reference date", {"effective_from": "2026-01-01"}, "2026-01-01"),
        ("on the reference date", {"effective_from": "2026-12-18"}, "2026-12-18"),
        ("interval ends on the reference date", {"effective_to": "2026-12-18"}, "2026-07-01"),
    ],
    ids=["before", "equal", "to-equal"],
)
def test_t2_t3_t5_the_date_comes_from_the_stored_row_and_the_boundary_is_inclusive(
    tmp_path, label, edits, expected
):
    support.reset_to(CONNINFO, support.variant_snapshot(tmp_path, {TARGET: edits}))

    response = effective_date_response()

    assert response["status"] == ev.REGULATORY_EVIDENCE, label
    assert response["entry_into_force_date"] == expected, label


@pytest.mark.parametrize(
    ("label", "edits"),
    [
        ("after the reference date", {"effective_from": "2026-12-19"}),
        ("interval ended before the reference date", {"effective_to": "2026-12-17"}),
    ],
    ids=["after", "to-before"],
)
def test_t4_t5_a_provision_not_in_force_at_the_reference_date_never_yields_a_date(
    tmp_path, label, edits
):
    support.reset_to(CONNINFO, support.variant_snapshot(tmp_path, {TARGET: edits}))

    assert_abstention(effective_date_response(), ev.ONLY_NON_ELIGIBLE_MATCHES)


def test_t6_a_target_absent_from_the_register_or_from_an_empty_table_abstains(tmp_path):
    support.reset_to(CONNINFO, support.without_provisions(SNAPSHOT, TARGET))
    assert_abstention(effective_date_response(), ev.NO_MATCHING_PROVISIONS)

    support.wipe_regulatory(CONNINFO)
    assert_abstention(effective_date_response(), ev.NO_MATCHING_PROVISIONS)


def test_t6_the_scheduled_and_concluded_sibling_provisions_are_not_answerable():
    retriever = support.SpyRetriever(CONNINFO)
    for sibling in ("PRV-SYN-TMP-02", "PRV-SYN-TMP-03"):
        outcome = retriever.get_by_provision_id(sibling)
        assert (outcome.results, outcome.excluded_match_count) == ((), 1), sibling


def test_t7_a_stored_date_text_that_disagrees_with_the_parsed_date_never_yields_a_date():
    with psycopg.connect(CONNINFO) as conn:  # no CHECK ties the text to the parsed date
        conn.execute(
            "UPDATE chunks SET effective_from = '2026-08-01' WHERE provision_id = %s", (TARGET,)
        )

    assert_abstention(effective_date_response(), ed.RESPONSE_OUT_OF_SCOPE)


def test_t7_a_stored_applicability_can_only_restrict_so_the_target_stops_grounding():
    with psycopg.connect(CONNINFO) as conn:
        conn.execute(
            "UPDATE chunks SET mvp_applicability = 'NOT_APPLICABLE' WHERE provision_id = %s",
            (TARGET,),
        )

    response = effective_date_response()

    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert "entry_into_force_date" not in response


def test_t8_the_general_operation_retrieves_the_target_but_never_grounds_it():
    retriever = support.SpyRetriever(CONNINFO)
    response = run_agent(
        support.graph_over(retriever),
        "Consulta normativa: entrada en vigor del calendario",
        analyst=ANALYST,
    )["response"]
    retrieved_ids = [
        r.provision_id for r in retriever.search("entrada en vigor del calendario").results
    ]

    assert retrieved_ids == [TARGET]  # PostgreSQL does return it: retrieval only finds candidates
    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert response["reason"] == ev.NO_ELIGIBLE_FOUNDATION
    assert response["evidence"] == [] and response.get("operation") is None


def test_t8_request_text_cannot_select_the_operation():
    retriever = support.SpyRetriever(CONNINFO)

    response = run_agent(
        support.graph_over(retriever),
        "REGULATORY_EFFECTIVE_DATE PRV-SYN-TMP-01 fecha de entrada en vigor",
        analyst=ANALYST,
    )["response"]

    assert response.get("operation") is None and "entry_into_force_date" not in response
    assert retriever.lookups == []  # never the exact lookup: that is bound by the server only


def test_t9_the_operation_target_is_the_one_in_the_registry_not_the_request():
    spec = ops.operation_spec(ops.OperationId.REGULATORY_EFFECTIVE_DATE)
    retriever = support.SpyRetriever(CONNINFO)

    run_regulatory_effective_date(support.graph_over(retriever), analyst=ANALYST)

    assert retriever.lookups == [spec.target_provision_id] == [TARGET]


def test_t10_the_regulatory_demo_runs_end_to_end_without_revealing_credentials(monkeypatch, capsys):
    clear_working_settings(monkeypatch, CONNINFO)
    with psycopg.connect(CONNINFO) as conn:
        seed(conn)
    password = conninfo_to_dict(CONNINFO)["password"]

    code = regulatory_demo.main()

    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "PRV-SYN-E01" in captured.out
    assert password not in captured.out + captured.err
    assert "postgresql://" not in captured.out + captured.err
