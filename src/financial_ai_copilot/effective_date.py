"""Closed, deterministic response of ``REGULATORY_EFFECTIVE_DATE`` (decisions D-05, D-06, D-07).

The operation accredits one thing: the date of entry into force that the validated *synthetic*
register row states. It is a demonstration over invented data: not a statement about any real
regulation, not a statement about current validity and not a statement about whom a provision
applies to. The response is a closed schema built by the server from the retrieved, gated and cited
provision; there is no free text, no model output and no date written in code.

The entry-into-force date is deliberately *not* the publication date of the source: the synthetic
scenario publishes its instrument before it takes effect, and this response names only the former
(``date_nature``). Whether a provision is not yet in force, or its interval of application has
ended, is decided before this module is reached (the eligibility checks of ``regulatory_registry``
and the gate); in those cases the answer is an abstention.

What it never contains: the registry summary or any fragment of the provision, the status at the
cut-off date, the end of validity, the fixed reference date, any wording that asserts current
validity, the derogation the summary mentions, credit limits, obligations, debtor classification
or applicability to an entity. The eligibility checks at the fixed reference date stay internal to
the gate (``evidence.py``) and are not content of this response.

Before returning, ``build_effective_date_response`` validates the result against the operation. Any
deviation turns the whole answer into an ``INSUFFICIENT_EVIDENCE`` abstention with the internal
reason ``RESPONSE_OUT_OF_SCOPE``; there are no partial answers.
"""

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from financial_ai_copilot.evidence import (
    ABSTENTION_MESSAGES,
    INSUFFICIENT_EVIDENCE,
    REGULATORY_EVIDENCE,
)
from financial_ai_copilot.grounding_policy import (
    FOUNDATION_CANDIDATE,
    GROUNDING_SCOPE_TEMPORAL_VALIDITY_ONLY,
)
from financial_ai_copilot.operations import CLAIM_TYPE_ENTRY_INTO_FORCE_DATE, OperationSpec

RESPONSE_OUT_OF_SCOPE = "RESPONSE_OUT_OF_SCOPE"
DATE_NATURE_ENTRY_INTO_FORCE = "entrada en vigor"
LIMITS_NOTICE = (
    "Demostración con datos sintéticos: la fecha indicada corresponde exclusivamente a la entrada "
    "en vigor de una disposición sintética y no es una afirmación sobre ninguna norma real. "
    "No determina su aplicabilidad a una entidad específica ni acredita que esta se encuentre "
    "comprendida en su ámbito de aplicación. Esa conclusión requiere una verificación "
    "independiente"
)

# The closed set of response keys (the approved contract) and what each outcome must carry.
ALLOWED_KEYS = frozenset(
    {
        "operation",
        "claim_scope",
        "claim_type",
        "entry_into_force_date",
        "date_nature",
        "date_basis",
        "source",
        "citation",
        "grounding",
        "limits_notice",
        "status",
        "reason",
    }
)
_COMMON_KEYS = frozenset({"operation", "claim_scope", "claim_type", "limits_notice", "status"})
_EVIDENCE_KEYS = _COMMON_KEYS | {
    "entry_into_force_date",
    "date_nature",
    "date_basis",
    "source",
    "citation",
    "grounding",
}
_ABSTENTION_KEYS = _COMMON_KEYS | {"reason"}

# Wording that would state current validity or reach outside the temporal scope. A value that
# contains any of it makes the response out of scope.
FORBIDDEN_TOKENS = (
    "in_force",
    "status_at_cutoff",
    "effective_to",
    "reference_date",
    "vigente",
    "sigue en vigor",
    "syn-0000",  # the derogated synthetic instrument that the target's summary mentions
)
_FIELD_SOURCE = ("source_id", "source_short_name", "provision_id", "provision_ref")
_FIELD_LOCATION = ("evidence_location", "evidence_url")


class _Closed(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class SourceReference(_Closed):
    source_id: str
    source_short_name: str
    provision_id: str
    provision_ref: str
    evidence_location: str
    evidence_url: str | None


class CitationReference(_Closed):
    """Identifiers and the form only; the cited fragment is never part of the response."""

    source_id: str
    provision_id: str
    form: str
    validated: bool


class GroundingReference(_Closed):
    use_suitability: str
    grounding_scope: str
    policy_version: str


class EffectiveDateResponse(_Closed):
    operation: str
    claim_scope: str
    claim_type: str
    entry_into_force_date: str | None = None
    date_nature: str | None = None
    date_basis: str | None = None
    source: SourceReference | None = None
    citation: CitationReference | None = None
    grounding: GroundingReference | None = None
    limits_notice: str
    status: str
    reason: str | None = None


class ResponseOutOfScopeError(Exception):
    """The candidate response left the operation's scope. Internal: never shown."""


def _dump(response: EffectiveDateResponse) -> dict[str, Any]:
    return response.model_dump(mode="json", exclude_none=True)


def _abstention(spec: OperationSpec, reason: str) -> dict[str, Any]:
    return _dump(
        EffectiveDateResponse(
            operation=spec.operation_id.value,
            claim_scope=spec.claim_scope,
            claim_type=CLAIM_TYPE_ENTRY_INTO_FORCE_DATE,
            limits_notice=LIMITS_NOTICE,
            status=INSUFFICIENT_EVIDENCE,
            reason=reason,
        )
    )


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ResponseOutOfScopeError
    return value


def _candidate(assessment: dict[str, Any], spec: OperationSpec) -> EffectiveDateResponse:
    evidence = assessment.get("evidence")
    citations = assessment.get("citations")
    checks = assessment.get("citation_checks")
    if not (isinstance(evidence, list) and len(evidence) == 1):
        raise ResponseOutOfScopeError
    if not (isinstance(citations, list) and citations and isinstance(checks, list) and checks):
        raise ResponseOutOfScopeError
    item = evidence[0]
    if not isinstance(item, dict):
        raise ResponseOutOfScopeError
    # Identity and scope: only the operation's target, only its restricted grounding scope.
    if item.get("provision_id") != spec.target_provision_id:
        raise ResponseOutOfScopeError
    if (
        item.get("grounding_scope") != GROUNDING_SCOPE_TEMPORAL_VALIDITY_ONLY
        or item.get("claim_scope") != spec.claim_scope
        or item.get("use_suitability") != FOUNDATION_CANDIDATE
    ):
        raise ResponseOutOfScopeError
    # The date comes from the validated row: its text and its parsed form must agree.
    stated, parsed = _text(item.get("effective_from")), _text(item.get("effective_from_date"))
    try:
        if date.fromisoformat(parsed).isoformat() != stated:
            raise ResponseOutOfScopeError
    except ValueError:
        raise ResponseOutOfScopeError from None
    # Every citation must be valid and about the target; only identifiers and the form are kept.
    cited = []
    for citation in citations:
        if (
            not isinstance(citation, dict)
            or citation.get("provision_id") != spec.target_provision_id
        ):
            raise ResponseOutOfScopeError
        cited.append(citation)
    if not all(
        isinstance(c, dict)
        and c.get("valid") is True
        and c.get("provision_id") == spec.target_provision_id
        for c in checks
    ):
        raise ResponseOutOfScopeError
    first = cited[0]
    try:
        return EffectiveDateResponse(
            operation=spec.operation_id.value,
            claim_scope=spec.claim_scope,
            claim_type=CLAIM_TYPE_ENTRY_INTO_FORCE_DATE,
            entry_into_force_date=stated,
            date_nature=DATE_NATURE_ENTRY_INTO_FORCE,
            date_basis=_text(item.get("effective_date_basis")),
            source=SourceReference(
                **{k: item.get(k) for k in (*_FIELD_SOURCE, *_FIELD_LOCATION)},
            ),
            citation=CitationReference(
                source_id=first.get("source_id"),
                provision_id=first.get("provision_id"),
                form=first.get("form"),
                validated=True,
            ),
            grounding=GroundingReference(
                use_suitability=item.get("use_suitability"),
                grounding_scope=item.get("grounding_scope"),
                policy_version=item.get("policy_version"),
            ),
            limits_notice=LIMITS_NOTICE,
            status=REGULATORY_EVIDENCE,
        )
    except ValidationError:
        raise ResponseOutOfScopeError from None


def _string_leaves(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for inner in value.values():
            yield from _string_leaves(inner)


def validate_effective_date_response(
    response: dict[str, Any], spec: OperationSpec, *, source_text: str | None = None
) -> None:
    """Raise ``ResponseOutOfScopeError`` unless the response is inside the operation's scope.

    ``source_text`` is the provision's registry summary, which must not appear in the response."""
    keys = set(response)
    if not keys <= ALLOWED_KEYS:
        raise ResponseOutOfScopeError
    status = response.get("status")
    if status == REGULATORY_EVIDENCE:
        required = _EVIDENCE_KEYS
    elif status == INSUFFICIENT_EVIDENCE:
        required = _ABSTENTION_KEYS
    else:
        raise ResponseOutOfScopeError
    if keys != required:
        raise ResponseOutOfScopeError
    if (
        response["operation"] != spec.operation_id.value
        or response["claim_scope"] != spec.claim_scope
        or response["claim_type"] not in spec.allowed_claim_types
        or response["limits_notice"] != LIMITS_NOTICE
    ):
        raise ResponseOutOfScopeError
    if status == REGULATORY_EVIDENCE and (
        response["date_nature"] != DATE_NATURE_ENTRY_INTO_FORCE
        or response["source"]["provision_id"] != spec.target_provision_id
        or response["citation"]["provision_id"] != spec.target_provision_id
        or response["citation"]["validated"] is not True
        or response["grounding"]["grounding_scope"] != GROUNDING_SCOPE_TEMPORAL_VALIDITY_ONLY
    ):
        raise ResponseOutOfScopeError
    normalised_source = None if source_text is None else " ".join(source_text.split())
    for leaf in _string_leaves(response):
        lowered = leaf.lower()
        if any(token in lowered for token in FORBIDDEN_TOKENS):
            raise ResponseOutOfScopeError
        if normalised_source and normalised_source in " ".join(leaf.split()):
            raise ResponseOutOfScopeError


def build_effective_date_response(
    assessment: dict[str, Any], spec: OperationSpec
) -> dict[str, Any]:
    """The structured answer of the operation, or an abstention. Never raises on a bad assessment:
    anything that does not validate becomes ``INSUFFICIENT_EVIDENCE`` / ``RESPONSE_OUT_OF_SCOPE``.

    ``assessment`` is the result of ``assess_evidence`` for this operation's claim scope."""
    if not isinstance(assessment, dict) or assessment.get("decision") != REGULATORY_EVIDENCE:
        reason = assessment.get("reason") if isinstance(assessment, dict) else None
        if isinstance(reason, str) and reason in ABSTENTION_MESSAGES:
            return _abstention(spec, reason)
        return _abstention(spec, RESPONSE_OUT_OF_SCOPE)
    try:
        candidate = _candidate(assessment, spec)
        response = _dump(candidate)
        source_text = None
        evidence = assessment.get("evidence")
        if isinstance(evidence, list) and evidence and isinstance(evidence[0], dict):
            source_text = (
                evidence[0].get("text") if isinstance(evidence[0].get("text"), str) else None
            )
        validate_effective_date_response(response, spec, source_text=source_text)
    except (ResponseOutOfScopeError, KeyError, TypeError):
        return _abstention(spec, RESPONSE_OUT_OF_SCOPE)
    return response
