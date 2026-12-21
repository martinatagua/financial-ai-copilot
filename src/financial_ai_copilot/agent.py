"""Minimal LangGraph orchestration of the two deterministic tools, driven by a SIMULATED model.

There is no real language model here. ``simulated_planner`` is a fixed, deterministic rule set
that stands in for the model so the orchestration and the tool-call mechanism can be tested.
It never computes financial figures: every number comes from the existing tools.

Flow (one ``StateGraph``, two routes chosen at ``START`` by ``simulated_intent_classifier``)::

    application: START -> plan -> validate_plan -> execute_tool (at most 2 calls) -> synthesize
    regulatory:  START -> retrieve_evidence -> validate_evidence -> synthesize_regulatory

The application route is unchanged. The regulatory route calls no tool: retrieval is a service
used by a node, its results are re-checked, filtered by the grounding gate (C-07/C-08: only
``FOUNDATION_CANDIDATE`` provisions without pending reservations can ground an answer) and every
citation is validated on the server; when evidence is missing or invalid the answer is
``INSUFFICIENT_EVIDENCE``. ``validate_evidence`` is the only way into ``synthesize_regulatory``.

* ``plan``: the simulated model reads only the request text and proposes tool calls.
* ``validate_plan``: server-side checks of the proposal (tool allowlist, call limit, shape, that
  a calculation is preceded by a query of the same record, and that status and calls agree).
* ``execute_tool``: runs the next call with the server-built ``AnalystContext`` taken from the
  graph's runtime context. It stops at the first result that is not ``OK``.
* ``synthesize``: deterministic structured response built from the tool results, unchanged.

The analyst identity travels only in the runtime context supplied by the server. It is never
part of the graph state, the planner never receives it, and tool arguments cannot carry it.

The same holds for the *operation* (``operations.py``, decisions D-01 to D-04). Only the
server's specific functions bind one to a run: ``run_agent`` is always ``REGULATORY_GENERAL`` and
``run_regulatory_effective_date`` is always ``REGULATORY_EFFECTIVE_DATE``. The operation lives in
the runtime context, not in the state; the claim scope the gate uses is derived from the registry,
never from the request, the retrieved text, the score or the simulated model, and no public
function takes an operation or a scope as a parameter. There is no claim classifier. An absent
operation is the general one, which never grounds a restricted provision; an unknown one is an
explicit error. Code running inside this process could still forge a context: that is outside the
trust model (see ``docs/CLAIM_SCOPE_TRUST_MODEL.md``).
"""

import operator
import os
import re
from collections.abc import Callable, Mapping
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import Field

from financial_ai_copilot.effective_date import build_effective_date_response
from financial_ai_copilot.evidence import (
    CitationProposer,
    assess_evidence,
    build_regulatory_response,
    simulated_citation_proposer,
)
from financial_ai_copilot.operations import (
    OperationId,
    OperationSpec,
    ResponseRenderer,
    RetrievalStrategy,
    operation_spec,
)
from financial_ai_copilot.regulatory_retrieval import RegulatoryRetriever, RetrievalOutcome
from financial_ai_copilot.repository import ApplicationRepository
from financial_ai_copilot.tools import (
    CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS,
    GET_APPLICATION_RECORD,
    AnalystContext,
    CreditTools,
    ToolStatus,
)

MAX_TOOL_CALLS = 2
ALLOWED_TOOLS = (GET_APPLICATION_RECORD, CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS)

SIMULATED_MODEL = {
    "kind": "SIMULATED",
    "name": "deterministic-rule-planner",
    "note": (
        "Modelo simulado: reglas fijas y deterministas para probar la orquestación. "
        "No es un modelo de lenguaje ni IA generativa."
    ),
}

DISCLAIMER = (
    "Resultados deterministas para apoyo del analista. El asistente no decide sobre el crédito; "
    "los controles de política interna son ficticios y no tienen umbrales definidos."
)

# Requests that ask for analysis get both tools; anything else only reads the record.
_ANALYSIS_KEYWORDS = (
    "analiz",
    "análisis",
    "analisis",
    "indicador",
    "métrica",
    "metrica",
    "capacidad",
    "tipific",
    "cobertura",
    "cuota",
)
_ID_CANDIDATE = re.compile(r"SYN-APP-\S*", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".,;:!?)]}\"'»"
_TRACING_ENV_VARS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")

APPLICATION_INTENT = "APPLICATION"
REGULATORY_INTENT = "REGULATORY"
# A request without an application identifier that mentions one of these goes to the
# regulatory route. A request with an identifier always keeps the application route.
_REGULATORY_MARKERS = (
    "consulta normativa",
    "normativ",
    "regulaci",
    "regulator",
    "sbs",
    "reglamento",
    "resolución",
    "resolucion",
    "disposición",
    "disposicion",
    "vigencia",
    "vigente",
)


class AgentRunContext(AnalystContext):
    """Server-built runtime context: the authenticated analyst plus the operation of this run.

    The operation is bound by the server's specific functions (``run_agent``,
    ``run_regulatory_effective_date``); ``None`` means it was not declared, which is the general
    operation. It is strict (an enum member, not a string) and never comes from the request, the
    graph state or the model. The claim scope is not a field: it is derived from the registry.
    """

    operation: OperationId | None = Field(default=None, strict=True)


def _operation_of(context: object) -> OperationSpec:
    """The registered operation of a run. An absent operation (a plain ``AnalystContext`` or no
    declaration) is the general one; an unknown or malformed one raises ``UnknownOperationError``
    and a context that is not an ``AnalystContext`` raises ``TypeError``: never a downgrade."""
    if not isinstance(context, AnalystContext):
        raise TypeError("the server must supply an AnalystContext as runtime context")
    return operation_spec(context.operation if isinstance(context, AgentRunContext) else None)


class IntentDecision(TypedDict):
    intent: str  # APPLICATION | REGULATORY
    search_query: str | None


IntentClassifier = Callable[[str], IntentDecision]


class PlannedCall(TypedDict):
    tool: str
    arguments: Any


class Plan(TypedDict):
    status: str  # TOOLS_PLANNED | MISSING_APPLICATION_ID | MULTIPLE_APPLICATION_IDS
    calls: list[PlannedCall]


Planner = Callable[[str], Plan]


class AgentState(TypedDict, total=False):
    request: str
    plan: Plan
    plan_rejection: str | None
    tool_results: Annotated[list[dict[str, Any]], operator.add]
    trace: Annotated[list[str], operator.add]
    response: dict[str, Any]
    retrieval: dict[str, Any] | None
    evidence_assessment: dict[str, Any]


def simulated_intent_classifier(request: str) -> IntentDecision:
    """Deterministic intent rules of the simulated model (not a language model).

    Any ``SYN-APP-…`` candidate keeps the application route, exactly as before. Otherwise a
    regulatory marker selects the regulatory route; the search text is what follows the first
    colon (``"Consulta normativa: <términos>"``) or, without a colon, the whole request.
    """
    if _ID_CANDIDATE.search(request):
        return {"intent": APPLICATION_INTENT, "search_query": None}
    if any(marker in request.lower() for marker in _REGULATORY_MARKERS):
        _, colon, after = request.partition(":")
        return {"intent": REGULATORY_INTENT, "search_query": (after if colon else request).strip()}
    return {"intent": APPLICATION_INTENT, "search_query": None}


def simulated_planner(request: str) -> Plan:
    """The simulated model. Input: the request text only. Output: proposed tool calls.

    It copies the identifier candidate verbatim (the tools validate it) and never builds any
    other argument, whatever the request says about amounts, rates or identities.
    """
    candidates = list(
        dict.fromkeys(m.rstrip(_TRAILING_PUNCTUATION) for m in _ID_CANDIDATE.findall(request))
    )
    if not candidates:
        return {"status": "MISSING_APPLICATION_ID", "calls": []}
    if len(candidates) > 1:
        return {"status": "MULTIPLE_APPLICATION_IDS", "calls": []}
    arguments = {"application_id": candidates[0]}
    calls: list[PlannedCall] = [{"tool": GET_APPLICATION_RECORD, "arguments": arguments}]
    if any(keyword in request.lower() for keyword in _ANALYSIS_KEYWORDS):
        calls.append({"tool": CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS, "arguments": arguments})
    return {"status": "TOOLS_PLANNED", "calls": calls}


def _plan_rejection(plan: object) -> str | None:
    """Server-side validation of the model's proposal; ``None`` when it can run."""
    if not isinstance(plan, dict) or not isinstance(plan.get("calls"), list):
        return "MALFORMED_PLAN"
    calls = plan["calls"]
    if len(calls) > MAX_TOOL_CALLS:
        return "TOO_MANY_TOOL_CALLS"
    queried: list[object] = []  # application_id of each record query planned so far
    for call in calls:
        if not isinstance(call, dict) or set(call) != {"tool", "arguments"}:
            return "MALFORMED_PLAN"
        if call["tool"] not in ALLOWED_TOOLS:
            return "TOOL_NOT_ALLOWED"
        arguments = call["arguments"]
        if not isinstance(arguments, Mapping):  # the same type the tools accept
            return "MALFORMED_PLAN"
        application_id = arguments.get("application_id")
        if call["tool"] == GET_APPLICATION_RECORD:
            queried.append(application_id)
        elif application_id is None or application_id not in queried:
            # The response is built on the queried record: never calculate without it, or
            # for a different one.
            return "CALCULATION_WITHOUT_RECORD_QUERY"
    if None in queried:  # a record query without an identifier (absent or None)
        return "MALFORMED_PLAN"
    status = plan.get("status")
    clarifications = ("MISSING_APPLICATION_ID", "MULTIPLE_APPLICATION_IDS")
    if status != "TOOLS_PLANNED" and status not in clarifications:
        return "INVALID_PLAN_STATUS"
    if status == "TOOLS_PLANNED" and not calls:
        return "TOOLS_PLANNED_WITHOUT_CALLS"
    if status in clarifications and calls:
        return "CLARIFICATION_WITH_CALLS"
    return None


def _ensure_tracing_disabled() -> None:
    # LangSmith tracing would send the graph state (record data) outside this machine.
    for name in _TRACING_ENV_VARS:
        if os.environ.get(name, "").strip().lower() not in {"", "0", "false"}:
            raise RuntimeError(f"{name} must not be enabled: graph state would leave the process")


def _synthesize_response(state: AgentState) -> dict[str, Any]:
    plan = state["plan"]
    results = state.get("tool_results", [])
    tool_calls = [{"tool": r["tool"], "status": r["status"]} for r in results]
    base: dict[str, Any] = {"model": SIMULATED_MODEL, "tool_calls": tool_calls}

    if state.get("plan_rejection"):
        return {**base, "status": "PLAN_REJECTED", "reason": state["plan_rejection"]}
    if plan.get("status") == "MISSING_APPLICATION_ID":
        return {
            **base,
            "status": "CLARIFICATION_NEEDED",
            "reason": "MISSING_APPLICATION_ID",
            "message": "Indique un identificador de expediente con el formato SYN-APP-NNNN.",
        }
    if plan.get("status") == "MULTIPLE_APPLICATION_IDS":
        return {
            **base,
            "status": "CLARIFICATION_NEEDED",
            "reason": "MULTIPLE_APPLICATION_IDS",
            "message": "Indique un único expediente por consulta.",
        }

    last = results[-1]
    if last["status"] != ToolStatus.OK:
        response = {**base, "status": last["status"], "errors": last["errors"]}
        if last["status"] == ToolStatus.NOT_FOUND_OR_DENIED:
            response["message"] = "El expediente no existe o no está asignado al analista."
        else:
            response["message"] = "Argumentos no válidos: el identificador debe ser SYN-APP-NNNN."
        return response

    record = next(r["data"] for r in results if r["tool"] == GET_APPLICATION_RECORD)
    response = {**base, "status": "COMPLETED", "application_id": record["application_id"]}
    metrics = next(
        (r["data"] for r in results if r["tool"] == CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS),
        None,
    )
    if metrics is None:
        return {**response, "record": record, "message": DISCLAIMER}

    typification = metrics["typification"]
    indicators = metrics["indicators"]
    return {
        **response,
        "typification": typification,
        "indicators": indicators,
        "internal_policy_checks": metrics["internal_policy_checks"],
        "computability": {
            m["code"]: {"status": m["status"], "reasons": m["reasons"]} for m in indicators.values()
        },
        "warnings": list(
            dict.fromkeys(
                [
                    *typification["warnings"],
                    *(w for m in indicators.values() for w in m["warnings"]),
                ]
            )
        ),
        "missing_fields": list(
            dict.fromkeys(
                [
                    *typification["missing_fields"],
                    *(f for m in indicators.values() for f in m["missing_fields"]),
                ]
            )
        ),
        "message": DISCLAIMER,
    }


def build_agent_graph(
    tools: CreditTools,
    *,
    planner: Planner = simulated_planner,
    retriever: RegulatoryRetriever | None = None,
    intent_classifier: IntentClassifier = simulated_intent_classifier,
    citation_proposer: CitationProposer = simulated_citation_proposer,
):
    """Compile the graph. ``planner``, ``intent_classifier`` and ``citation_proposer`` are
    injectable only to test hostile proposals. Without ``retriever`` the regulatory route always
    abstains (``RETRIEVAL_NOT_CONFIGURED``)."""

    def route_request(state: AgentState, runtime: Runtime[AnalystContext]) -> str:
        if _operation_of(runtime.context).operation_id is not OperationId.REGULATORY_GENERAL:
            return "retrieve_evidence"  # chosen by the server's operation, never by the text
        decision = intent_classifier(state["request"])
        is_regulatory = isinstance(decision, dict) and decision.get("intent") == REGULATORY_INTENT
        return "retrieve_evidence" if is_regulatory else "plan"

    def retrieve_evidence(state: AgentState, runtime: Runtime[AnalystContext]) -> AgentState:
        spec = _operation_of(runtime.context)
        exact = spec.retrieval is RetrievalStrategy.EXACT_PROVISION_ID
        route = [f"route: {REGULATORY_INTENT}"] + (
            [f"operation: {spec.operation_id.value}"] if exact else []
        )
        if retriever is None:
            return {"retrieval": None, "trace": [*route, "retrieve_evidence: NOT_CONFIGURED"]}
        if exact:
            # The identifier comes from the operation registry; no user text reaches the lookup.
            lookup = getattr(retriever, "get_by_provision_id", None)
            if not callable(lookup):
                raise TypeError("the configured retriever cannot look up a provision by identifier")
            outcome = lookup(spec.target_provision_id)
        else:
            outcome = retriever.search(intent_classifier(state["request"]).get("search_query"))
        return {
            "retrieval": outcome.model_dump(mode="json"),
            "trace": [
                *route,
                f"retrieve_evidence: {outcome.query_status} eligible={len(outcome.results)} "
                f"excluded_matches={outcome.excluded_match_count}",
            ],
        }

    def validate_evidence(state: AgentState, runtime: Runtime[AnalystContext]) -> AgentState:
        retrieval = state.get("retrieval")
        outcome = None if retrieval is None else RetrievalOutcome.model_validate(retrieval)
        spec = _operation_of(runtime.context)  # the claim scope is derived from the registry
        assessment = assess_evidence(
            state["request"], outcome, proposer=citation_proposer, claim_scope=spec.claim_scope
        )
        label = assessment.get("reason", assessment["decision"])
        return {"evidence_assessment": assessment, "trace": [f"validate_evidence: {label}"]}

    def synthesize_regulatory(state: AgentState, runtime: Runtime[AnalystContext]) -> AgentState:
        spec = _operation_of(runtime.context)
        if spec.renderer is ResponseRenderer.EFFECTIVE_DATE_STRUCTURED:
            response = build_effective_date_response(state["evidence_assessment"], spec)
        else:
            response = {
                "model": SIMULATED_MODEL,
                "tool_calls": [],
                **build_regulatory_response(state["evidence_assessment"]),
            }
        return {"response": response, "trace": [f"synthesize_regulatory: {response['status']}"]}

    def plan(state: AgentState) -> AgentState:
        proposal = planner(state["request"])
        status = proposal.get("status") if isinstance(proposal, dict) else None
        return {"plan": proposal, "trace": [f"plan: {status}"]}

    def validate_plan(state: AgentState) -> AgentState:
        rejection = _plan_rejection(state["plan"])
        return {"plan_rejection": rejection, "trace": [f"validate_plan: {rejection or 'OK'}"]}

    def execute_tool(state: AgentState, runtime: Runtime[AnalystContext]) -> AgentState:
        if not isinstance(runtime.context, AnalystContext):
            raise TypeError("the server must supply an AnalystContext as runtime context")
        call = state["plan"]["calls"][len(state.get("tool_results", []))]
        result = getattr(tools, call["tool"])(call["arguments"], context=runtime.context)
        return {
            "tool_results": [result.model_dump(mode="json")],
            "trace": [f"execute_tool: {call['tool']} -> {result.status}"],
        }

    def synthesize(state: AgentState) -> AgentState:
        response = _synthesize_response(state)
        return {"response": response, "trace": [f"synthesize: {response['status']}"]}

    def after_validation(state: AgentState) -> str:
        if state["plan_rejection"] or not state["plan"]["calls"]:
            return "synthesize"
        return "execute_tool"

    def after_tool(state: AgentState) -> str:
        results = state["tool_results"]
        more_planned = len(results) < len(state["plan"]["calls"])
        if (
            results[-1]["status"] == ToolStatus.OK
            and more_planned
            and len(results) < MAX_TOOL_CALLS
        ):
            return "execute_tool"
        return "synthesize"

    graph = StateGraph(AgentState, context_schema=AnalystContext)
    graph.add_node("plan", plan)
    graph.add_node("validate_plan", validate_plan)
    graph.add_node("execute_tool", execute_tool)
    graph.add_node("synthesize", synthesize)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("validate_evidence", validate_evidence)
    graph.add_node("synthesize_regulatory", synthesize_regulatory)
    graph.add_conditional_edges(START, route_request, ["plan", "retrieve_evidence"])
    graph.add_edge("plan", "validate_plan")
    graph.add_conditional_edges("validate_plan", after_validation, ["execute_tool", "synthesize"])
    graph.add_conditional_edges("execute_tool", after_tool, ["execute_tool", "synthesize"])
    graph.add_edge("synthesize", END)
    graph.add_edge("retrieve_evidence", "validate_evidence")
    graph.add_edge("validate_evidence", "synthesize_regulatory")
    graph.add_edge("synthesize_regulatory", END)
    return graph.compile()


def build_agent_graph_for_repository(
    repository: ApplicationRepository,
    *,
    planner: Planner = simulated_planner,
    retriever: RegulatoryRetriever | None = None,
):
    """Server-side composition: the caller configures the repository (in-memory or PostgreSQL,
    with its connection settings) and, optionally, the regulatory retriever before building
    the graph. The graph only receives the two tools and the retriever; it never sees
    credentials nor opens connections by itself."""
    return build_agent_graph(CreditTools(repository), planner=planner, retriever=retriever)


def _run(graph, request: str, analyst: AnalystContext, operation: OperationId) -> AgentState:
    """Shared orchestration. Private on purpose: the public functions below bind the operation."""
    if not isinstance(analyst, AnalystContext):
        raise TypeError("analyst must be the server-built AnalystContext")
    _ensure_tracing_disabled()
    context = AgentRunContext(analyst_id=analyst.analyst_id, operation=operation)
    return graph.invoke({"request": request, "tool_results": [], "trace": []}, context=context)


def run_agent(graph, request: str, *, analyst: AnalystContext) -> AgentState:
    """One interaction, always ``REGULATORY_GENERAL`` (it accepts no operation and no scope).

    ``analyst`` comes from the server's authentication, never the request. The general operation
    never grounds a provision whose register row restricts its scope.
    """
    return _run(graph, request, analyst, OperationId.REGULATORY_GENERAL)


def run_regulatory_effective_date(graph, *, analyst: AnalystContext) -> AgentState:
    """The server's ``REGULATORY_EFFECTIVE_DATE`` operation. It takes no request text: the target
    provision comes from the operation registry and the answer is the closed structured response of
    ``effective_date.py`` (the date of entry into force, nothing else)."""
    return _run(graph, "", analyst, OperationId.REGULATORY_EFFECTIVE_DATE)
