"""Server-side plan validation: the calculation needs a previous query of the same record."""

from collections import UserDict
from types import MappingProxyType

import pytest

from financial_ai_copilot import agent
from financial_ai_copilot.agent import (
    _plan_rejection,
    build_agent_graph,
    run_agent,
    simulated_planner,
)
from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID, build_demo_repository
from financial_ai_copilot.tools import (
    CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS,
    GET_APPLICATION_RECORD,
    AnalystContext,
    CreditTools,
)

REJECTION = "CALCULATION_WITHOUT_RECORD_QUERY"


def get(application_id: str = "SYN-APP-0001") -> dict:
    return {"tool": GET_APPLICATION_RECORD, "arguments": {"application_id": application_id}}


def calc(application_id: str = "SYN-APP-0001") -> dict:
    return {
        "tool": CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS,
        "arguments": {"application_id": application_id},
    }


def plan(*calls: dict) -> dict:
    return {"status": "TOOLS_PLANNED", "calls": list(calls)}


VALID = {
    "record_only": plan(get()),
    "record_then_calculation": plan(get(), calc()),
    "record_twice": plan(get(), get()),
    # The identifier format stays a tool check (INVALID_ARGS), not a plan check.
    "same_malformed_identifier": plan(get("SYN-APP-ABC"), calc("SYN-APP-ABC")),
}
INVALID = {
    "calculation_only": plan(calc()),
    "calculation_then_record": plan(calc(), get()),
    "calculation_of_another_record": plan(get("SYN-APP-0001"), calc("SYN-APP-0002")),
    "calculation_without_identifier": plan(
        get(), {"tool": CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS, "arguments": {}}
    ),
    "calculation_twice_without_record": plan(calc(), calc()),
}


class NoTools:
    """Fails on any tool lookup, so a passing test proves that nothing was executed."""

    def __getattr__(self, name: str):
        raise AssertionError(f"a tool was executed: {name}")


@pytest.mark.parametrize("proposal", VALID.values(), ids=VALID.keys())
def test_plans_that_query_the_record_first_are_accepted(proposal):
    assert _plan_rejection(proposal) is None


@pytest.mark.parametrize("proposal", INVALID.values(), ids=INVALID.keys())
def test_a_calculation_without_a_previous_query_of_its_record_is_rejected(proposal):
    assert _plan_rejection(proposal) == REJECTION


@pytest.mark.parametrize("proposal", INVALID.values(), ids=INVALID.keys())
def test_the_rejection_happens_before_any_tool_runs(proposal, monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    graph = build_agent_graph(NoTools(), planner=lambda _: proposal)

    state = run_agent(graph, "x", analyst=AnalystContext(analyst_id=DEMO_ANALYST_ID))

    assert state["tool_results"] == []
    assert state["response"]["status"] == "PLAN_REJECTED"
    assert state["response"]["reason"] == REJECTION


# --- the plan status and its calls must agree -------------------------------------------------

CLARIFICATIONS = ("MISSING_APPLICATION_ID", "MULTIPLE_APPLICATION_IDS")


def clarification(status: str, *calls: dict) -> dict:
    return {"status": status, "calls": list(calls)}


INCOHERENT = {
    "tools_planned_without_calls": (plan(), "TOOLS_PLANNED_WITHOUT_CALLS"),
    "missing_id_with_query": (
        clarification("MISSING_APPLICATION_ID", get()),
        "CLARIFICATION_WITH_CALLS",
    ),
    "multiple_ids_with_query": (
        clarification("MULTIPLE_APPLICATION_IDS", get()),
        "CLARIFICATION_WITH_CALLS",
    ),
    "clarification_with_query_and_calculation": (
        clarification("MISSING_APPLICATION_ID", get(), calc()),
        "CLARIFICATION_WITH_CALLS",
    ),
    # A lone calculation is already rejected by the earlier check, which keeps its code.
    "clarification_with_calculation": (
        clarification("MISSING_APPLICATION_ID", calc()),
        REJECTION,
    ),
}


def run_plan(proposal: dict, monkeypatch) -> dict:
    """Run the whole graph over a proposed plan with tools that fail if they are used."""
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    graph = build_agent_graph(NoTools(), planner=lambda _: proposal)
    return run_agent(graph, "x", analyst=AnalystContext(analyst_id=DEMO_ANALYST_ID))


@pytest.mark.parametrize(("proposal", "reason"), INCOHERENT.values(), ids=INCOHERENT.keys())
def test_an_incoherent_plan_is_rejected_and_runs_no_tool(proposal, reason, monkeypatch):
    assert _plan_rejection(proposal) == reason

    state = run_plan(proposal, monkeypatch)

    assert state["tool_results"] == []
    assert state["trace"] == [
        f"plan: {proposal['status']}",
        f"validate_plan: {reason}",
        "synthesize: PLAN_REJECTED",
    ]
    assert state["response"]["reason"] == reason


@pytest.mark.parametrize("status", CLARIFICATIONS)
def test_a_clarification_without_calls_is_still_accepted(status, monkeypatch):
    proposal = clarification(status)
    assert _plan_rejection(proposal) is None

    response = run_plan(proposal, monkeypatch)["response"]

    assert response["status"] == "CLARIFICATION_NEEDED"
    assert response["reason"] == status


@pytest.mark.parametrize(
    "request_text",
    [
        "Muestra los datos de SYN-APP-0001.",
        "Analiza el expediente SYN-APP-0001.",
        "Analiza el expediente de la empresa.",
        "Analiza SYN-APP-0001 y SYN-APP-0002.",
    ],
)
def test_every_plan_of_the_simulated_planner_is_accepted(request_text):
    assert _plan_rejection(simulated_planner(request_text)) is None


def test_the_regulatory_route_needs_no_plan_and_no_tools(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)

    def no_planner(_):
        raise AssertionError("the regulatory route must not plan")

    graph = build_agent_graph(NoTools(), planner=no_planner)
    analyst = AnalystContext(analyst_id=DEMO_ANALYST_ID)

    state = run_agent(graph, "Consulta normativa: capacidad de pago", analyst=analyst)

    assert state["trace"][0] == "route: REGULATORY"
    assert "plan" not in state
    assert state["response"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert state["response"]["tool_calls"] == []


# --- only the three statuses of the planner contract are accepted -----------------------------

INVALID_STATUS = "INVALID_PLAN_STATUS"
UNKNOWN_STATUS = {
    "unknown_without_calls": ({"status": "OTHER", "calls": []}, INVALID_STATUS),
    "unknown_with_query": ({"status": "OTHER", "calls": [get()]}, INVALID_STATUS),
    "unknown_with_query_and_calculation": (
        {"status": "OTHER", "calls": [get(), calc()]},
        INVALID_STATUS,
    ),
    # A lone calculation is already rejected by the earlier check, which keeps its code.
    "unknown_with_calculation": ({"status": "OTHER", "calls": [calc()]}, REJECTION),
    "absent_without_calls": ({"calls": []}, INVALID_STATUS),
    "absent_with_query": ({"calls": [get()]}, INVALID_STATUS),
    "none": ({"status": None, "calls": [get()]}, INVALID_STATUS),
    "number": ({"status": 1, "calls": [get()]}, INVALID_STATUS),
    "list": ({"status": ["TOOLS_PLANNED"], "calls": [get()]}, INVALID_STATUS),
    "mapping": ({"status": {"TOOLS_PLANNED": True}, "calls": [get()]}, INVALID_STATUS),
    "wrong_case": ({"status": "tools_planned", "calls": [get()]}, INVALID_STATUS),
    "surrounding_space": ({"status": "TOOLS_PLANNED ", "calls": [get()]}, INVALID_STATUS),
}


@pytest.mark.parametrize(("proposal", "reason"), UNKNOWN_STATUS.values(), ids=UNKNOWN_STATUS.keys())
def test_a_plan_with_an_invalid_status_is_rejected_and_runs_no_tool(proposal, reason, monkeypatch):
    assert _plan_rejection(proposal) == reason

    state = run_plan(proposal, monkeypatch)

    assert state["tool_results"] == []
    assert state["trace"][1:] == [f"validate_plan: {reason}", "synthesize: PLAN_REJECTED"]
    assert state["response"]["status"] == "PLAN_REJECTED"
    assert state["response"]["reason"] == reason


@pytest.mark.parametrize(
    ("request_text", "plan_status", "response_status"),
    [
        ("Analiza el expediente SYN-APP-0001.", "TOOLS_PLANNED", "COMPLETED"),
        ("Analiza el expediente.", "MISSING_APPLICATION_ID", "CLARIFICATION_NEEDED"),
        (
            "Analiza SYN-APP-0001 y SYN-APP-0002.",
            "MULTIPLE_APPLICATION_IDS",
            "CLARIFICATION_NEEDED",
        ),
    ],
)
def test_the_three_planner_statuses_keep_their_behaviour(
    request_text, plan_status, response_status, monkeypatch
):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    graph = build_agent_graph(CreditTools(build_demo_repository()))

    state = run_agent(graph, request_text, analyst=AnalystContext(analyst_id=DEMO_ANALYST_ID))

    assert state["plan"]["status"] == plan_status
    assert state["plan_rejection"] is None
    assert state["response"]["status"] == response_status


def test_the_regulatory_route_never_reaches_the_plan_validation(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)

    def refuse(_):
        raise AssertionError("plan validation reached")

    monkeypatch.setattr(agent, "_plan_rejection", refuse)
    graph = build_agent_graph(NoTools())
    analyst = AnalystContext(analyst_id=DEMO_ANALYST_ID)

    state = run_agent(graph, "Consulta normativa: capacidad de pago", analyst=analyst)

    assert state["response"]["status"] == "INSUFFICIENT_EVIDENCE"
    with pytest.raises(AssertionError, match="plan validation reached"):
        run_agent(graph, "Analiza el expediente.", analyst=analyst)  # the patch is effective


# --- the arguments are read as the tools read them: any Mapping -------------------------------


def with_arguments(call: dict, arguments: object) -> dict:
    return {**call, "arguments": arguments}


def record_query(arguments: object) -> dict:
    return with_arguments(get(), arguments)


def calculation(arguments: object) -> dict:
    return with_arguments(calc(), arguments)


def own(application_id: object = "SYN-APP-0001") -> dict:
    return {"application_id": application_id}


OTHER_ID = "SYN-APP-0002"
MAPPING_PLANS = {
    "user_dict": plan(record_query(UserDict(own())), calculation(UserDict(own()))),
    "read_only": plan(record_query(MappingProxyType(own())), calculation(MappingProxyType(own()))),
    "mapping_then_dict": plan(record_query(UserDict(own())), calculation(own())),
    "dict_then_mapping": plan(record_query(own()), calculation(UserDict(own()))),
}
UNMATCHED = {
    "user_dict_other_record": (UserDict(own()), UserDict(own(OTHER_ID))),
    "read_only_other_record": (MappingProxyType(own()), MappingProxyType(own(OTHER_ID))),
    "mapping_then_dict_other_record": (UserDict(own()), own(OTHER_ID)),
    "dict_then_mapping_other_record": (own(), UserDict(own(OTHER_ID))),
    "both_keys_absent": ({}, {}),
    "both_keys_absent_mapping": (UserDict(), MappingProxyType({})),
    "both_identifiers_none": (own(None), own(None)),
    "both_identifiers_none_mapping": (UserDict(own(None)), UserDict(own(None))),
    "calculation_identifier_none": (own(), own(None)),
    "query_identifier_none": (own(None), own()),
}
NOT_A_MAPPING = {
    "none": None,
    "text": "SYN-APP-0001",
    "number": 1,
    "list_of_pairs": [("application_id", "SYN-APP-0001")],
    "tuple": ("application_id", "SYN-APP-0001"),
}


@pytest.mark.parametrize("proposal", MAPPING_PLANS.values(), ids=MAPPING_PLANS.keys())
def test_mapping_arguments_for_the_same_record_are_accepted_and_run(proposal, monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    assert _plan_rejection(proposal) is None
    graph = build_agent_graph(CreditTools(build_demo_repository()), planner=lambda _: proposal)

    state = run_agent(graph, "x", analyst=AnalystContext(analyst_id=DEMO_ANALYST_ID))

    assert state["response"]["status"] == "COMPLETED"
    assert state["response"]["application_id"] == "SYN-APP-0001"
    assert state["response"]["indicators"]["proposed_installment"]["value"] == "3200.54"


@pytest.mark.parametrize(("query", "calculated"), UNMATCHED.values(), ids=UNMATCHED.keys())
def test_identifiers_that_are_missing_or_differ_never_match(query, calculated, monkeypatch):
    proposal = plan(record_query(query), calculation(calculated))
    assert _plan_rejection(proposal) == REJECTION

    state = run_plan(proposal, monkeypatch)

    assert state["tool_results"] == []
    assert state["response"]["reason"] == REJECTION


@pytest.mark.parametrize("arguments", NOT_A_MAPPING.values(), ids=NOT_A_MAPPING.keys())
@pytest.mark.parametrize("make_call", [record_query, calculation])
def test_arguments_that_are_not_a_mapping_are_rejected(make_call, arguments, monkeypatch):
    proposal = plan(record_query(own()), make_call(arguments))
    assert _plan_rejection(proposal) == "MALFORMED_PLAN"

    state = run_plan(proposal, monkeypatch)

    assert state["tool_results"] == []
    assert state["response"]["reason"] == "MALFORMED_PLAN"


@pytest.mark.parametrize("wrap", [dict, UserDict], ids=["dict", "user_dict"])
def test_a_malformed_identifier_is_still_rejected_by_the_tool(wrap, monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    arguments = wrap(own("SYN-APP-ABC"))
    proposal = plan(record_query(arguments), calculation(arguments))
    assert _plan_rejection(proposal) is None
    graph = build_agent_graph(CreditTools(build_demo_repository()), planner=lambda _: proposal)

    state = run_agent(graph, "x", analyst=AnalystContext(analyst_id=DEMO_ANALYST_ID))

    assert [r["tool"] for r in state["tool_results"]] == [GET_APPLICATION_RECORD]
    assert state["response"]["status"] == "INVALID_ARGS"


# --- every record query needs an explicit identifier ------------------------------------------

ARGUMENT_TYPES = {"dict": dict, "user_dict": UserDict, "read_only": MappingProxyType}


@pytest.mark.parametrize("wrap", ARGUMENT_TYPES.values(), ids=ARGUMENT_TYPES.keys())
@pytest.mark.parametrize("arguments", [{}, {"application_id": None}], ids=["absent", "none"])
@pytest.mark.parametrize("valid_query_first", [False, True], ids=["alone", "after_valid_query"])
def test_a_record_query_without_identifier_is_rejected_and_runs_no_tool(
    valid_query_first, arguments, wrap, monkeypatch
):
    previous = [get()] if valid_query_first else []
    proposal = plan(*previous, record_query(wrap(arguments)))
    assert _plan_rejection(proposal) == "MALFORMED_PLAN"

    state = run_plan(proposal, monkeypatch)

    assert state["tool_results"] == []
    assert state["response"]["status"] == "PLAN_REJECTED"
    assert state["response"]["reason"] == "MALFORMED_PLAN"


@pytest.mark.parametrize("wrap", ARGUMENT_TYPES.values(), ids=ARGUMENT_TYPES.keys())
@pytest.mark.parametrize(
    ("application_id", "status"),
    [("SYN-APP-0001", "COMPLETED"), ("SYN-APP-ABC", "INVALID_ARGS")],
    ids=["valid", "malformed_text"],
)
def test_a_record_query_with_a_textual_identifier_reaches_the_tool(
    application_id, status, wrap, monkeypatch
):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    proposal = plan(record_query(wrap(own(application_id))))
    assert _plan_rejection(proposal) is None
    graph = build_agent_graph(CreditTools(build_demo_repository()), planner=lambda _: proposal)

    state = run_agent(graph, "x", analyst=AnalystContext(analyst_id=DEMO_ANALYST_ID))

    assert [r["tool"] for r in state["tool_results"]] == [GET_APPLICATION_RECORD]
    assert state["response"]["status"] == status
