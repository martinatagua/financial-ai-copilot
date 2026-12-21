"""Server-side operation registry: structure, defaults and the absence of caller-chosen scope."""

import inspect
from dataclasses import replace
from types import MappingProxyType

import pytest

from financial_ai_copilot import agent
from financial_ai_copilot import operations as ops
from financial_ai_copilot.grounding_policy import CLAIM_SCOPE_GENERAL, CLAIM_SCOPE_TEMPORAL_VALIDITY

GENERAL, TEMPORAL = ops.OperationId.REGULATORY_GENERAL, ops.OperationId.REGULATORY_EFFECTIVE_DATE


def _table():
    return dict(ops._default_table())


def test_the_registry_is_exactly_the_two_approved_operations():
    assert set(ops.OPERATIONS) == {GENERAL, TEMPORAL}
    assert isinstance(ops.OPERATIONS, MappingProxyType)
    ops.validate_operation_registry(ops.OPERATIONS)
    with pytest.raises(TypeError):
        ops.OPERATIONS[GENERAL] = ops.OPERATIONS[TEMPORAL]  # read-only


def test_each_operation_derives_its_claim_scope_from_the_registry():
    assert ops.operation_spec(GENERAL).claim_scope == CLAIM_SCOPE_GENERAL
    assert ops.operation_spec(TEMPORAL).claim_scope == CLAIM_SCOPE_TEMPORAL_VALIDITY
    assert ops.operation_spec(TEMPORAL).target_provision_id == "PRV-SYN-TMP-01"
    assert ops.operation_spec(GENERAL).target_provision_id is None


def test_an_absent_operation_is_general_and_anything_else_is_an_error_never_a_downgrade():
    assert ops.operation_spec(None).operation_id is GENERAL
    for bad in ("REGULATORY_EFFECTIVE_DATE", "REGULATORY_GENERAL", "", 1, object()):
        with pytest.raises(ops.UnknownOperationError):
            ops.operation_spec(bad)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t.pop(TEMPORAL),
        lambda t: t.update({"EXTRA": t[GENERAL]}),
        lambda t: t.update(
            {GENERAL: replace(t[GENERAL], claim_scope=CLAIM_SCOPE_TEMPORAL_VALIDITY)}
        ),
        lambda t: t.update({TEMPORAL: replace(t[TEMPORAL], claim_scope=CLAIM_SCOPE_GENERAL)}),
        lambda t: t.update({TEMPORAL: replace(t[TEMPORAL], target_provision_id=None)}),
        lambda t: t.update({GENERAL: replace(t[GENERAL], target_provision_id="PRV-SYN-E01")}),
        lambda t: t.update({TEMPORAL: replace(t[TEMPORAL], claim_scope="ANY")}),
        lambda t: t.update({TEMPORAL: replace(t[TEMPORAL], allowed_claim_types=frozenset())}),
        lambda t: t.update(
            {TEMPORAL: replace(t[TEMPORAL], retrieval=ops.RetrievalStrategy.LEXICAL_SEARCH)}
        ),
        lambda t: t.update(
            {GENERAL: replace(t[GENERAL], renderer=ops.ResponseRenderer.EFFECTIVE_DATE_STRUCTURED)}
        ),
    ],
)
def test_an_inconsistent_registry_is_rejected(mutate):
    table = _table()
    mutate(table)
    with pytest.raises(ops.OperationRegistryError):
        ops.validate_operation_registry(table)


def test_the_validator_rejects_a_non_mapping():
    with pytest.raises(ops.OperationRegistryError):
        ops.validate_operation_registry([GENERAL, TEMPORAL])


def test_no_public_function_takes_an_operation_or_a_claim_scope():
    for function in (agent.run_agent, agent.run_regulatory_effective_date, agent.build_agent_graph):
        names = set(inspect.signature(function).parameters)
        assert not names & {"operation", "operation_id", "claim_scope", "scope"}, function


def test_the_target_provision_is_not_a_request_parameter():
    assert "request" not in inspect.signature(agent.run_regulatory_effective_date).parameters
