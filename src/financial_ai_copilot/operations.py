"""Static, typed registry of the regulatory operations the server can run (decisions D-01 to D-04).

An *operation* is chosen by server code only: ``run_agent`` is always ``REGULATORY_GENERAL`` and
``run_regulatory_effective_date`` is always ``REGULATORY_EFFECTIVE_DATE``. No request, graph state,
tool result, model output, retrieved document or retrieval score selects an operation or a claim
scope, and no public function takes one as a parameter. The claim scope that reaches the grounding
gate is *derived* from the registry here; it is never an input.

Being an enum, ``OperationId`` is a typing convenience and **not** an authorisation: whoever can
write the privileged value into a context could use it. The barrier is that only the server's
specific application functions bind an operation to a run (see ``agent.py``). Code running inside
the same Python process is outside this model: a context could be forged there.

The registry is code, not data: there is no CSV, hash or digest of it. Its integrity is structural
(``validate_operation_registry``, run when this module is imported) and behavioural (tests).
Anything unknown or inconsistent raises an explicit error; nothing is ever downgraded to the
general operation. Only a *missing* operation means ``REGULATORY_GENERAL`` (decision D-03), and
that default grants nothing: restricted sources stay excluded.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from financial_ai_copilot.grounding_policy import (
    CLAIM_SCOPE_GENERAL,
    CLAIM_SCOPE_TEMPORAL_VALIDITY,
    CLAIM_SCOPES,
)

CLAIM_TYPE_ENTRY_INTO_FORCE_DATE = "REGULATION_ENTRY_INTO_FORCE_DATE"
CLAIM_TYPE_GENERAL_REGULATORY = "GENERAL_REGULATORY_EVIDENCE"
CLAIM_TYPES = frozenset({CLAIM_TYPE_GENERAL_REGULATORY, CLAIM_TYPE_ENTRY_INTO_FORCE_DATE})

# The one provision the effective-date operation targets: a SYNTHETIC provision of the demonstration
# corpus (fixed in the registry, never supplied by a request). The canonical suitability register
# keeps the authority over whether it is admissible.
EFFECTIVE_DATE_TARGET_PROVISION = "PRV-SYN-TMP-01"


class OperationId(StrEnum):
    REGULATORY_GENERAL = "REGULATORY_GENERAL"
    REGULATORY_EFFECTIVE_DATE = "REGULATORY_EFFECTIVE_DATE"


class RetrievalStrategy(StrEnum):
    LEXICAL_SEARCH = "LEXICAL_SEARCH"  # the request text is the search query (as before)
    EXACT_PROVISION_ID = "EXACT_PROVISION_ID"  # the registry's target provision, no user text


class ResponseRenderer(StrEnum):
    GENERAL_REGULATORY = "GENERAL_REGULATORY"  # build_regulatory_response (unchanged)
    EFFECTIVE_DATE_STRUCTURED = "EFFECTIVE_DATE_STRUCTURED"  # closed contract, no free text


class OperationRegistryError(ValueError):
    """The operation registry is inconsistent: a configuration error, never a downgrade."""


class UnknownOperationError(ValueError):
    """An operation that is not in the registry (or is not even an ``OperationId``)."""


@dataclass(frozen=True)
class OperationSpec:
    operation_id: OperationId
    claim_scope: str
    allowed_claim_types: frozenset[str]
    target_provision_id: str | None
    retrieval: RetrievalStrategy
    renderer: ResponseRenderer


# The only associations the registry may hold. ``validate_operation_registry`` compares the table
# with this fixed mapping, so no further operation can grant ``TEMPORAL_VALIDITY``.
_EXPECTED_SCOPE = {
    OperationId.REGULATORY_GENERAL: CLAIM_SCOPE_GENERAL,
    OperationId.REGULATORY_EFFECTIVE_DATE: CLAIM_SCOPE_TEMPORAL_VALIDITY,
}


def _default_table() -> dict[OperationId, OperationSpec]:
    return {
        OperationId.REGULATORY_GENERAL: OperationSpec(
            operation_id=OperationId.REGULATORY_GENERAL,
            claim_scope=CLAIM_SCOPE_GENERAL,
            allowed_claim_types=frozenset({CLAIM_TYPE_GENERAL_REGULATORY}),
            target_provision_id=None,
            retrieval=RetrievalStrategy.LEXICAL_SEARCH,
            renderer=ResponseRenderer.GENERAL_REGULATORY,
        ),
        OperationId.REGULATORY_EFFECTIVE_DATE: OperationSpec(
            operation_id=OperationId.REGULATORY_EFFECTIVE_DATE,
            claim_scope=CLAIM_SCOPE_TEMPORAL_VALIDITY,
            allowed_claim_types=frozenset({CLAIM_TYPE_ENTRY_INTO_FORCE_DATE}),
            target_provision_id=EFFECTIVE_DATE_TARGET_PROVISION,
            retrieval=RetrievalStrategy.EXACT_PROVISION_ID,
            renderer=ResponseRenderer.EFFECTIVE_DATE_STRUCTURED,
        ),
    }


def validate_operation_registry(table: Mapping[object, object]) -> None:
    """Raise ``OperationRegistryError`` unless the table is exactly the approved structure."""

    def fail(message: str) -> OperationRegistryError:
        return OperationRegistryError(f"operation registry is inconsistent: {message}")

    if not isinstance(table, Mapping):
        raise fail("not a mapping")
    if set(table) != set(OperationId):
        raise fail("the operations are not exactly the approved ones")
    for key, spec in table.items():
        if not isinstance(spec, OperationSpec):
            raise fail(f"{key}: not an OperationSpec")
        if spec.operation_id != key or not isinstance(spec.operation_id, OperationId):
            raise fail(f"{key}: identifier does not match its key")  # also rules out duplicates
        if spec.claim_scope not in CLAIM_SCOPES:
            raise fail(f"{key}: unknown claim scope")
        if spec.claim_scope != _EXPECTED_SCOPE[spec.operation_id]:
            raise fail(f"{key}: the claim scope is not the approved association")
        if not spec.allowed_claim_types or not spec.allowed_claim_types <= CLAIM_TYPES:
            raise fail(f"{key}: invalid claim types")
        if not isinstance(spec.retrieval, RetrievalStrategy):
            raise fail(f"{key}: unknown retrieval strategy")
        if not isinstance(spec.renderer, ResponseRenderer):
            raise fail(f"{key}: unknown renderer")
    holders = [k for k, s in table.items() if s.claim_scope == CLAIM_SCOPE_TEMPORAL_VALIDITY]
    if holders != [OperationId.REGULATORY_EFFECTIVE_DATE]:
        raise fail("only REGULATORY_EFFECTIVE_DATE may grant TEMPORAL_VALIDITY")
    general = table[OperationId.REGULATORY_GENERAL]
    temporal = table[OperationId.REGULATORY_EFFECTIVE_DATE]
    if (general.target_provision_id, general.retrieval, general.renderer) != (
        None,
        RetrievalStrategy.LEXICAL_SEARCH,
        ResponseRenderer.GENERAL_REGULATORY,
    ):
        raise fail("the general operation must use lexical search without a target")
    if not (
        temporal.target_provision_id
        and temporal.retrieval is RetrievalStrategy.EXACT_PROVISION_ID
        and temporal.renderer is ResponseRenderer.EFFECTIVE_DATE_STRUCTURED
        and temporal.allowed_claim_types == {CLAIM_TYPE_ENTRY_INTO_FORCE_DATE}
    ):
        raise fail("the effective-date operation needs its target, exact retrieval and renderer")


def _build_registry() -> Mapping[OperationId, OperationSpec]:
    table = _default_table()
    validate_operation_registry(table)
    return MappingProxyType(table)


OPERATIONS: Mapping[OperationId, OperationSpec] = _build_registry()


def operation_spec(operation: object) -> OperationSpec:
    """The registered operation. ``None`` (absent) is the general operation; anything that is not a
    registered ``OperationId`` raises ``UnknownOperationError`` and is never downgraded."""
    if operation is None:
        return OPERATIONS[OperationId.REGULATORY_GENERAL]
    if not isinstance(operation, OperationId) or operation not in OPERATIONS:
        raise UnknownOperationError("the operation is not a registered OperationId")
    return OPERATIONS[operation]
