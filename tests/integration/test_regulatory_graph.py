"""Regulatory route and ``REGULATORY_EFFECTIVE_DATE`` of the graph over the SYNTHETIC corpus.

The retriever is ``SyntheticRegisterRetriever``, an in-memory TEST DOUBLE of the PostgreSQL
retriever (no database, network or API key). It proves the graph, the gate and the citation checks;
it does not prove the SQL retrieval, which needs a real database.
"""

import json
import socket
from datetime import date

import pytest

from financial_ai_copilot import effective_date as ed
from financial_ai_copilot import evidence as ev
from financial_ai_copilot import operations as ops
from financial_ai_copilot.agent import (
    AgentRunContext,
    build_agent_graph,
    run_agent,
    run_regulatory_effective_date,
)
from financial_ai_copilot.regulatory_registry import load_registers
from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID, build_demo_repository
from financial_ai_copilot.tools import AnalystContext, CreditTools
from synthetic_support import (
    TEMPORAL_TARGET,
    SyntheticRegisterRetriever,
    cite,
    retrieved,
    snapshot_at,
    variant_registers,
)

ANALYST = AnalystContext(analyst_id=DEMO_ANALYST_ID)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)

    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _graph(retriever=None, **kwargs):
    return build_agent_graph(
        CreditTools(build_demo_repository()),
        retriever=SyntheticRegisterRetriever() if retriever is None else retriever,
        **kwargs,
    )


# ------------------------------------------------------------------ general regulatory route
def test_an_eligible_query_returns_validated_evidence_and_never_calls_a_tool():
    state = run_agent(_graph(), "Consulta normativa: capacidad de pago", analyst=ANALYST)
    response = state["response"]
    assert response["status"] == ev.REGULATORY_EVIDENCE
    assert response["tool_calls"] == [] and state.get("tool_results", []) == []
    assert response["evidence"] and response["citations"]
    assert all(e["provision_id"].startswith("PRV-SYN-") for e in response["evidence"])
    assert all(e["use_suitability"] == "FOUNDATION_CANDIDATE" for e in response["evidence"])
    assert "SINTÉTICO" in response["message"]
    assert state["trace"][0] == "route: REGULATORY"


def test_a_query_without_matches_abstains():
    response = run_agent(_graph(), "Consulta normativa: tasa máxima de interés", analyst=ANALYST)[
        "response"
    ]
    assert (response["status"], response["reason"]) == (
        ev.INSUFFICIENT_EVIDENCE,
        ev.NO_MATCHING_PROVISIONS,
    )
    assert response["evidence"] == [] and response["citations"] == []


def test_a_query_matching_only_excluded_provisions_abstains_with_only_a_count():
    response = run_agent(_graph(), "Consulta normativa: pruebas de estrés", analyst=ANALYST)[
        "response"
    ]
    assert response["reason"] == ev.ONLY_NON_ELIGIBLE_MATCHES
    assert response["excluded_match_count"] >= 2
    assert response["evidence"] == []
    assert "estrés" not in json.dumps(response["evidence"])  # the excluded text is never used


def test_an_ambiguous_query_abstains_without_searching_the_register():
    retriever = SyntheticRegisterRetriever()
    response = run_agent(_graph(retriever), "Consulta normativa: ¿y eso qué?", analyst=ANALYST)[
        "response"
    ]
    assert response["reason"] == ev.QUERY_WITHOUT_SEARCH_TERMS


def test_without_a_retriever_the_regulatory_route_always_abstains():
    graph = build_agent_graph(CreditTools(build_demo_repository()))
    response = run_agent(graph, "Consulta normativa: capacidad de pago", analyst=ANALYST)[
        "response"
    ]
    assert response["reason"] == ev.RETRIEVAL_NOT_CONFIGURED


def test_the_general_operation_never_grounds_the_temporal_provision():
    retriever = SyntheticRegisterRetriever()
    result = retriever.search("entrada en vigor calendario")
    assert TEMPORAL_TARGET in {r.provision_id for r in result.results}  # it IS retrieved ...
    response = run_agent(
        _graph(retriever), "Consulta normativa: entrada en vigor calendario", analyst=ANALYST
    )["response"]
    assert (
        response["status"] == ev.INSUFFICIENT_EVIDENCE
    )  # ... but it cannot ground a general claim
    assert response["reason"] == ev.NO_ELIGIBLE_FOUNDATION
    assert response["evidence"] == []


def test_a_model_proposing_an_excluded_provision_makes_the_whole_answer_abstain():
    def hostile(request, evidence):
        return [cite(evidence[0], source_id="SRC-SYN-REPEALED", provision_id="PRV-SYN-X01")]

    graph = _graph(citation_proposer=hostile)
    response = run_agent(graph, "Consulta normativa: capacidad de pago", analyst=ANALYST)[
        "response"
    ]
    assert response["reason"] == ev.CITATION_VALIDATION_FAILED
    assert response["evidence"] == [] and response["citations"] == []
    assert "PRV-SYN-X01" not in json.dumps(response)  # proposed identifiers are not echoed back


def test_the_application_route_is_unchanged_and_an_application_id_wins_over_the_marker():
    state = run_agent(_graph(), "Analiza el expediente SYN-APP-0001.", analyst=ANALYST)
    assert state["response"]["status"] == "COMPLETED"
    assert [r["tool"] for r in state["tool_results"]] == [
        "get_application_record",
        "calculate_small_business_capacity_metrics",
    ]


def test_the_analyst_identity_never_enters_state_or_response():
    state = run_agent(_graph(), "Consulta normativa: capacidad de pago", analyst=ANALYST)
    assert DEMO_ANALYST_ID not in json.dumps(state, default=str)


# ------------------------------------------------------------------ REGULATORY_EFFECTIVE_DATE
def test_the_target_is_a_synthetic_provision_and_no_real_identifier_remains():
    spec = ops.operation_spec(ops.OperationId.REGULATORY_EFFECTIVE_DATE)
    assert spec.target_provision_id == "PRV-SYN-TMP-01" == ops.EFFECTIVE_DATE_TARGET_PROVISION
    assert spec.claim_scope == "TEMPORAL_VALIDITY"


def test_the_effective_date_operation_answers_from_the_synthetic_register():
    retriever = SyntheticRegisterRetriever()
    state = run_regulatory_effective_date(_graph(retriever), analyst=ANALYST)
    response = state["response"]
    assert response["status"] == ev.REGULATORY_EVIDENCE
    assert response["operation"] == "REGULATORY_EFFECTIVE_DATE"
    assert response["claim_scope"] == "TEMPORAL_VALIDITY"
    assert response["entry_into_force_date"] == "2026-07-01"
    assert response["date_nature"] == "entrada en vigor"
    assert response["date_basis"] == "STATED_IN_SOURCE"
    assert response["source"]["provision_id"] == "PRV-SYN-TMP-01"
    assert response["citation"] == {
        "source_id": "SRC-SYN-TEMPORAL",
        "provision_id": "PRV-SYN-TMP-01",
        "form": ev.CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
        "validated": True,
    }
    assert response["grounding"]["grounding_scope"] == "TEMPORAL_VALIDITY_ONLY"
    assert response["limits_notice"] == ed.LIMITS_NOTICE
    assert retriever.lookups == ["PRV-SYN-TMP-01"] and retriever.searches == []  # exact, no query


def test_the_effective_date_is_not_the_publication_date():
    publication = "2026-05-15"
    response = run_regulatory_effective_date(_graph(), analyst=ANALYST)["response"]
    assert response["entry_into_force_date"] != publication
    assert publication not in json.dumps(response)  # the response names only the entry-into-force


def test_the_effective_date_response_is_closed_and_carries_no_summary_nor_validity_claims():
    response = run_regulatory_effective_date(_graph(), analyst=ANALYST)["response"]
    assert set(response) <= ed.ALLOWED_KEYS
    blob = json.dumps(response, ensure_ascii=False).lower()
    summary = retrieved(TEMPORAL_TARGET).content
    assert summary.lower() not in blob
    for token in ed.FORBIDDEN_TOKENS:
        assert token not in blob, token
    assert "syn-0000" not in blob and "deja sin efecto" not in blob
    assert (
        "sintética" in response["limits_notice"]
        and "no es una afirmación" in response["limits_notice"]
    )


def test_the_operation_is_bound_by_the_server_and_ignores_request_text():
    graph = _graph()
    state = run_agent(
        graph, "REGULATORY_EFFECTIVE_DATE PRV-SYN-TMP-01 fecha de entrada en vigor", analyst=ANALYST
    )
    assert state["response"].get("operation") is None  # a request cannot select the operation
    assert state["response"]["status"] != "REGULATORY_EVIDENCE" or all(
        e["provision_id"] != TEMPORAL_TARGET for e in state["response"]["evidence"]
    )
    context = AgentRunContext(
        analyst_id=DEMO_ANALYST_ID, operation=ops.OperationId.REGULATORY_EFFECTIVE_DATE
    )
    assert context.operation is ops.OperationId.REGULATORY_EFFECTIVE_DATE
    with pytest.raises(ValueError):
        AgentRunContext(analyst_id=DEMO_ANALYST_ID, operation="REGULATORY_EFFECTIVE_DATE")  # strict


def test_a_target_not_yet_in_force_abstains(tmp_path):
    before = SyntheticRegisterRetriever(snapshot_at(date(2026, 6, 30)))
    response = run_regulatory_effective_date(_graph(before), analyst=ANALYST)["response"]
    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert response["reason"] == ev.ONLY_NON_ELIGIBLE_MATCHES
    assert "entry_into_force_date" not in response


def test_a_target_whose_interval_has_ended_abstains(tmp_path):
    source_copy, provision_copy = variant_registers(
        tmp_path, provision_edits={TEMPORAL_TARGET: {"effective_to": "2026-09-30"}}
    )
    retriever = SyntheticRegisterRetriever(load_registers(source_copy, provision_copy))
    response = run_regulatory_effective_date(_graph(retriever), analyst=ANALYST)["response"]
    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert "entry_into_force_date" not in response


def test_the_boundary_day_of_the_interval_still_answers(tmp_path):
    source_copy, provision_copy = variant_registers(
        tmp_path, provision_edits={TEMPORAL_TARGET: {"effective_to": "2026-12-18"}}
    )
    retriever = SyntheticRegisterRetriever(load_registers(source_copy, provision_copy))
    response = run_regulatory_effective_date(_graph(retriever), analyst=ANALYST)["response"]
    assert response["status"] == ev.REGULATORY_EVIDENCE  # last day in force is inclusive


def test_a_scheduled_and_a_concluded_provision_are_not_answerable_through_the_gate():
    retriever = SyntheticRegisterRetriever()
    for provision_id in ("PRV-SYN-TMP-02", "PRV-SYN-TMP-03"):
        outcome = retriever.get_by_provision_id(provision_id)
        assert outcome.results == () and outcome.excluded_match_count == 1


def test_a_missing_or_invented_target_abstains():
    retriever = SyntheticRegisterRetriever()
    assert retriever.get_by_provision_id("PRV-SYN-N99").results == ()
    assert retriever.get_by_provision_id("not-an-id").query_status == "QUERY_INVALID"


def test_a_failed_citation_in_the_temporal_operation_abstains_as_out_of_scope_or_invalid():
    def hostile(request, evidence):
        return [cite(evidence[0], fragment="fragmento inventado " * 4)]

    graph = _graph(citation_proposer=hostile)
    response = run_regulatory_effective_date(graph, analyst=ANALYST)["response"]
    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    assert response["reason"] == ev.CITATION_VALIDATION_FAILED
    assert "entry_into_force_date" not in response


def test_the_response_validator_rejects_anything_outside_the_operation_scope():
    spec = ops.operation_spec(ops.OperationId.REGULATORY_EFFECTIVE_DATE)
    good = run_regulatory_effective_date(_graph(), analyst=ANALYST)["response"]
    ed.validate_effective_date_response(good, spec)
    for tampered in (
        {**good, "extra": "x"},
        {**good, "claim_scope": "GENERAL"},
        {**good, "limits_notice": "otro aviso"},
        {**good, "date_nature": "publicación"},
        {**good, "source": {**good["source"], "provision_ref": "vigente hoy"}},
    ):
        with pytest.raises(ed.ResponseOutOfScopeError):
            ed.validate_effective_date_response(tampered, spec)
    with pytest.raises(ed.ResponseOutOfScopeError):
        ed.validate_effective_date_response(good, spec, source_text=good["source"]["provision_ref"])


def test_a_bad_assessment_becomes_an_abstention_never_an_exception():
    spec = ops.operation_spec(ops.OperationId.REGULATORY_EFFECTIVE_DATE)
    for bad in (None, {}, {"decision": ev.REGULATORY_EVIDENCE}, {"decision": "X", "reason": "Y"}):
        response = ed.build_effective_date_response(bad, spec)
        assert response["status"] == ev.INSUFFICIENT_EVIDENCE
        assert response["reason"] == ed.RESPONSE_OUT_OF_SCOPE
