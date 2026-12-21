"""Server-side evidence checks, citation validation and abstention (deterministic, no I/O).

A citation is valid only if all of these hold:

1. its ``source_id`` and ``provision_id`` match a result retrieved for the current query;
2. that provision is eligible as grounding;
3. it is in force at ``REGULATORY_REFERENCE_DATE``;
4. the cited fragment appears in the retrieved content (whitespace-normalised, minimum length);
5. the content type allows the citation form: a ``literal_quote`` needs ``verified_literal``
   content, and a ``registry_summary_excerpt`` needs ``registry_summary`` content;
6. its source passes the regulatory controls.

Identifiers proposed by the request, by the simulated model or by a future language model are
never trusted: they are only accepted when they match a retrieved, eligible result.

A provision's register row states its grounding scope (``grounding_scope``, the temporal-scope
rule) and it is a candidate only for the matching ``claim_scope`` of the operation the server
runs (decisions D-01 to D-04; ``None`` is the general scope). This module never infers that scope
from the request, the retrieved text or the score, and it never receives it from a user or a
model.

A valid citation is necessary but not sufficient to ground an answer. Before any citation is
proposed, the grounding gate (``grounding_policy``, decisions C-07 and C-08) narrows the retrieved
results to the provisions that may ground a conclusion: only ``FOUNDATION_CANDIDATE`` provisions
without pending reservations and with a verifiable identity. A citation to anything else is
rejected, whatever the retrieval score.

When evidence is missing or does not validate, the answer is ``INSUFFICIENT_EVIDENCE``. The
abstention never turns the lack of evidence into a favourable or unfavourable reading.
"""

from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from financial_ai_copilot.grounding_policy import (
    GROUNDING_SCOPE_UNRESTRICTED,
    POLICY_ID,
    GroundingDecision,
    assess_grounding_candidate,
    authorize_grounding,
    grounding_record,
    non_grounding_source_counts,
    support_role,
)
from financial_ai_copilot.regulatory_registry import (
    CONTENT_TYPE_REGISTRY_SUMMARY,
    CONTENT_TYPE_VERIFIED_LITERAL,
    GROUNDING_SOURCE_VERIFICATION,
    REGULATORY_REFERENCE_DATE,
)
from financial_ai_copilot.regulatory_retrieval import RetrievalOutcome, RetrievedProvision

CITATION_FORM_REGISTRY_SUMMARY_EXCERPT = "registry_summary_excerpt"
CITATION_FORM_LITERAL_QUOTE = "literal_quote"
_FORM_REQUIRES_CONTENT_TYPE = {
    CITATION_FORM_REGISTRY_SUMMARY_EXCERPT: CONTENT_TYPE_REGISTRY_SUMMARY,
    CITATION_FORM_LITERAL_QUOTE: CONTENT_TYPE_VERIFIED_LITERAL,
}
# Technical guard so a citation cannot "match" with a few letters; not a regulatory value.
MIN_FRAGMENT_CHARS = 20

INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
REGULATORY_EVIDENCE = "REGULATORY_EVIDENCE"

# Citation rejection reasons.
MALFORMED_CITATION = "MALFORMED_CITATION"
NOT_RETRIEVED = "NOT_RETRIEVED"
NOT_ELIGIBLE = "NOT_ELIGIBLE"
NOT_IN_FORCE_AT_REFERENCE_DATE = "NOT_IN_FORCE_AT_REFERENCE_DATE"
FRAGMENT_MISMATCH = "FRAGMENT_MISMATCH"
FORM_NOT_ALLOWED_FOR_CONTENT_TYPE = "FORM_NOT_ALLOWED_FOR_CONTENT_TYPE"
SOURCE_CONTROLS_FAILED = "SOURCE_CONTROLS_FAILED"
GROUNDING_NOT_AUTHORIZED = "GROUNDING_NOT_AUTHORIZED"  # valid citation, but not a grounding source

# Abstention reasons (response "reason" when status is INSUFFICIENT_EVIDENCE).
RETRIEVAL_NOT_CONFIGURED = "RETRIEVAL_NOT_CONFIGURED"
QUERY_INVALID = "QUERY_INVALID"
QUERY_WITHOUT_SEARCH_TERMS = "QUERY_WITHOUT_SEARCH_TERMS"  # ambiguous: nothing to search for
NO_MATCHING_PROVISIONS = "NO_MATCHING_PROVISIONS"
ONLY_NON_ELIGIBLE_MATCHES = "ONLY_NON_ELIGIBLE_MATCHES"
VALIDITY_NOT_VERIFIABLE = "VALIDITY_NOT_VERIFIABLE"
SOURCES_CANNOT_SUPPORT = "SOURCES_CANNOT_SUPPORT"
CITATION_VALIDATION_FAILED = "CITATION_VALIDATION_FAILED"
NO_ELIGIBLE_FOUNDATION = "NO_ELIGIBLE_FOUNDATION"  # C-07: ABSTAIN_WITHOUT_ELIGIBLE_FOUNDATION

ABSTENTION_MESSAGES = {
    RETRIEVAL_NOT_CONFIGURED: "La recuperación normativa no está configurada en este servidor.",
    QUERY_INVALID: "La consulta normativa no es válida (vacía, demasiado larga o con caracteres "
    "no admitidos).",
    QUERY_WITHOUT_SEARCH_TERMS: "La consulta es ambigua: no contiene términos que se puedan "
    "buscar en el registro normativo. Indique el tema concreto.",
    NO_MATCHING_PROVISIONS: "Ninguna disposición del registro normativo coincide con la consulta.",
    ONLY_NON_ELIGIBLE_MATCHES: "Solo coinciden disposiciones que el registro no habilita como "
    "fundamento a la fecha de referencia (pendientes, bloqueadas, programadas, derogadas o sin "
    "vigencia verificable); no se usan.",
    VALIDITY_NOT_VERIFIABLE: "No se pudo verificar la vigencia de la evidencia recuperada a la "
    "fecha de referencia.",
    SOURCES_CANNOT_SUPPORT: "Las fuentes recuperadas no superan los controles necesarios para "
    "sustentar una respuesta.",
    CITATION_VALIDATION_FAILED: "Al menos una cita no superó la validación del servidor.",
    NO_ELIGIBLE_FOUNDATION: "Ninguna de las disposiciones recuperadas puede fundamentar una "
    "respuesta (solo contexto, no aplicables, pendientes de revisión o sin clasificación "
    "aprobada); no se usan como fundamento ni se resumen.",
}
ABSTENTION_NOTE = (
    "Sin evidencia habilitada no se extrae ninguna conclusión, ni en un sentido ni en otro. "
    "Se requiere revisión humana."
)
EVIDENCE_NOTE = (
    "Resúmenes del registro SINTÉTICO de la demostración (registry_summary): no son citas "
    "literales de ninguna norma real ni tienen valor normativo. Información de demostración, no "
    "asesoría legal; el asistente no decide sobre el crédito."
)


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    source_id: str
    provision_id: str
    fragment: str
    form: str


class CitationCheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str | None
    provision_id: str | None
    form: str | None
    valid: bool
    reasons: tuple[str, ...]


CitationProposer = Callable[[str, Sequence[RetrievedProvision]], Sequence[object]]


def _normalise(text: str) -> str:
    return " ".join(text.split())


def evidence_failures(
    result: RetrievedProvision, reference_date: date = REGULATORY_REFERENCE_DATE
) -> tuple[str, ...]:
    """Re-check a retrieved result in Python, independently of the SQL filter."""
    reasons = []
    if not (result.grounding_eligible and result.used_as_grounding):
        reasons.append(NOT_ELIGIBLE)
    in_force = (
        result.status_at_cutoff == "IN_FORCE"
        and result.reference_date == reference_date
        and result.effective_from_date is not None
        and result.effective_from_date <= reference_date
        and (result.effective_to_date is None or result.effective_to_date >= reference_date)
    )
    if not in_force:
        reasons.append(NOT_IN_FORCE_AT_REFERENCE_DATE)
    if not (
        result.source_controls_passed
        and result.source_used_as_grounding
        and result.source_verification_status in GROUNDING_SOURCE_VERIFICATION
    ):
        reasons.append(SOURCE_CONTROLS_FAILED)
    return tuple(reasons)


def validate_citation(
    citation: object,
    retrieved: Sequence[RetrievedProvision],
    *,
    reference_date: date = REGULATORY_REFERENCE_DATE,
) -> CitationCheck:
    try:
        parsed = citation if isinstance(citation, Citation) else Citation.model_validate(citation)
    except ValidationError:
        return CitationCheck(
            source_id=None, provision_id=None, form=None, valid=False, reasons=(MALFORMED_CITATION,)
        )
    matches = [
        r
        for r in retrieved
        if r.provision_id == parsed.provision_id and r.source_id == parsed.source_id
    ]
    if len(matches) != 1:
        return CitationCheck(
            source_id=parsed.source_id,
            provision_id=parsed.provision_id,
            form=parsed.form,
            valid=False,
            reasons=(NOT_RETRIEVED,),
        )
    result = matches[0]
    reasons = list(evidence_failures(result, reference_date))
    fragment = _normalise(parsed.fragment)
    if len(fragment) < MIN_FRAGMENT_CHARS or fragment not in _normalise(result.content):
        reasons.append(FRAGMENT_MISMATCH)
    if _FORM_REQUIRES_CONTENT_TYPE.get(parsed.form) != result.content_type:
        reasons.append(FORM_NOT_ALLOWED_FOR_CONTENT_TYPE)
    ordered = (
        NOT_ELIGIBLE,
        NOT_IN_FORCE_AT_REFERENCE_DATE,
        FRAGMENT_MISMATCH,
        FORM_NOT_ALLOWED_FOR_CONTENT_TYPE,
        SOURCE_CONTROLS_FAILED,
    )
    return CitationCheck(
        source_id=parsed.source_id,
        provision_id=parsed.provision_id,
        form=parsed.form,
        valid=not reasons,
        reasons=tuple(r for r in ordered if r in reasons),
    )


def simulated_citation_proposer(
    request: str, evidence: Sequence[RetrievedProvision]
) -> list[Citation]:
    """The simulated model's citations: each retrieved summary, cited as a registry summary.

    It never writes a literal quote nor an identifier of its own: everything comes from the
    retrieved results, and the server validates it anyway.
    """
    return [
        Citation(
            source_id=r.source_id,
            provision_id=r.provision_id,
            fragment=r.content,
            form=CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
        )
        for r in evidence
    ]


def _evidence_item(result: RetrievedProvision, decision: GroundingDecision) -> dict[str, Any]:
    return {
        "provision_id": result.provision_id,
        "source_id": result.source_id,
        "provision_ref": result.provision_ref,
        "source_short_name": result.source_short_name,
        "text": result.content,
        "content_type": result.content_type,
        "is_registry_summary": result.is_registry_summary,
        "is_literal_quote": result.is_verified_literal,
        "status_at_cutoff": result.status_at_cutoff,
        "effective_from": result.effective_from,
        "effective_from_date": (
            None if result.effective_from_date is None else result.effective_from_date.isoformat()
        ),
        "effective_to": result.effective_to,
        "effective_date_basis": result.effective_date_basis,
        "mvp_applicability": result.mvp_applicability,
        "subject_scope": result.subject_scope,
        "regulatory_role": result.regulatory_role,
        "text_verification": result.text_verification,
        "source_verification_status": result.source_verification_status,
        "evidence_url": result.evidence_url,
        "evidence_location": result.evidence_location,
        "rank": result.rank,
        "role": "GROUNDING",
        "use_suitability": decision.category,
        "policy_version": decision.policy_version,
        "reservation_status": decision.reservation_status,
        "reserve_type": decision.reserve_type,
        "grounding_conditions": list(decision.conditions),
        "grounding_scope": decision.grounding_scope,
        "claim_scope": decision.claim_scope,
    }


SUPPORT_NOTES = {
    "CONTEXT_ONLY": "Contexto: no fundamenta ninguna conclusión (C-08).",
    "APPLICABILITY_LIMIT_ONLY": "Límite de aplicación: no es norma aplicable al caso ni "
    "fundamento (C-08).",
}


def _support_item(result: RetrievedProvision, decision: GroundingDecision, role: str):
    """A source that cannot ground an answer, shown apart and labelled (never as evidence)."""
    return {
        "provision_id": result.provision_id,
        "source_id": result.source_id,
        "provision_ref": result.provision_ref,
        "source_short_name": result.source_short_name,
        "text": result.content,
        "content_type": result.content_type,
        "is_registry_summary": result.is_registry_summary,
        "status_at_cutoff": result.status_at_cutoff,
        "effective_from": result.effective_from,
        "mvp_applicability": result.mvp_applicability,
        "use_suitability": decision.category,
        "role": role,
        "grounding": False,
        "note": SUPPORT_NOTES[role],
    }


def assess_evidence(
    request: str,
    retrieval: RetrievalOutcome | None,
    *,
    proposer: CitationProposer = simulated_citation_proposer,
    reference_date: date = REGULATORY_REFERENCE_DATE,
    claim_scope: str | None = None,
) -> dict[str, Any]:
    """Decide between grounded evidence and abstention. Fails closed on any doubt.

    ``claim_scope`` is the scope of the operation, derived by the server from the operation
    registry (never from the request nor from a model). ``None`` is the general scope, under which
    provisions with a restricted grounding scope do not ground; it is not derived from ``request``.
    """
    if retrieval is None:
        return {"decision": INSUFFICIENT_EVIDENCE, "reason": RETRIEVAL_NOT_CONFIGURED}
    base = {"excluded_match_count": retrieval.excluded_match_count}
    if retrieval.query_status == "QUERY_INVALID":
        return {**base, "decision": INSUFFICIENT_EVIDENCE, "reason": QUERY_INVALID}
    if retrieval.query_status == "NO_SEARCH_TERMS":
        return {**base, "decision": INSUFFICIENT_EVIDENCE, "reason": QUERY_WITHOUT_SEARCH_TERMS}
    if not retrieval.results:
        reason = (
            ONLY_NON_ELIGIBLE_MATCHES
            if retrieval.excluded_match_count
            else (NO_MATCHING_PROVISIONS)
        )
        return {**base, "decision": INSUFFICIENT_EVIDENCE, "reason": reason}

    failures = {r.provision_id: evidence_failures(r, reference_date) for r in retrieval.results}
    failing = {pid: reasons for pid, reasons in failures.items() if reasons}
    if failing:
        validity = any(NOT_IN_FORCE_AT_REFERENCE_DATE in reasons for reasons in failing.values())
        return {
            **base,
            "decision": INSUFFICIENT_EVIDENCE,
            "reason": VALIDITY_NOT_VERIFIABLE if validity else SOURCES_CANNOT_SUPPORT,
            "evidence_failures": {pid: list(reasons) for pid, reasons in failing.items()},
        }

    # CLASSIFICATION + ELIGIBILITY: which retrieved results may ground a conclusion (C-07/C-08).
    results = list(retrieval.results)
    keys = [(r.source_id, r.provision_id) for r in results]
    decisions = [
        assess_grounding_candidate(
            r, evidence_failures=failures[r.provision_id], claim_scope=claim_scope
        )
        for r in results
    ]

    def abstain(reason: str, **extra: Any) -> dict[str, Any]:
        return {
            **base,
            "decision": INSUFFICIENT_EVIDENCE,
            "reason": reason,
            "grounding": grounding_record(decisions, abstention_reason=reason),
            **extra,
        }

    if len(set(keys)) != len(keys):  # the same provision twice: identity not verifiable
        return abstain(SOURCES_CANNOT_SUPPORT)
    candidates = [r for r, d in zip(results, decisions, strict=True) if d.candidate]
    if not candidates:
        return abstain(NO_ELIGIBLE_FOUNDATION)

    # CITATION_VALIDATION: the proposer only ever sees the candidates; whatever it cites is still
    # checked against everything retrieved and then against the gate.
    proposed = list(proposer(request, candidates))
    checks = [validate_citation(c, results, reference_date=reference_date) for c in proposed]
    if not checks:
        return abstain(SOURCES_CANNOT_SUPPORT)
    by_key = dict(zip(keys, decisions, strict=True))
    final: dict[tuple[str, str], GroundingDecision] = {}
    gated = []
    for check in checks:
        decision = by_key.get((check.source_id, check.provision_id))
        if decision is None or not check.valid:
            gated.append(check)
            continue
        authorised = authorize_grounding(decision, citation_valid=True)
        if not authorised.authorized:  # valid citation of something that cannot ground
            gated.append(
                check.model_copy(
                    update={"valid": False, "reasons": (*check.reasons, GROUNDING_NOT_AUTHORIZED)}
                )
            )
            continue
        final[(check.source_id, check.provision_id)] = authorised
        gated.append(check)
    if not all(check.valid for check in gated):
        return abstain(
            CITATION_VALIDATION_FAILED,
            citation_checks=[check.model_dump(mode="json") for check in gated],
        )

    # GROUNDING_DECISION: only candidates with a valid citation become evidence.
    decisions = [final.get(k, d) for k, d in zip(keys, decisions, strict=True)]
    citations = [c if isinstance(c, Citation) else Citation.model_validate(c) for c in proposed]
    # Only now, with at least one authorised source, may C-08 context and limits be shown, and
    # always apart from the evidence (without grounding, C-07 shows nothing of them).
    support = [
        (r, d, support_role(d)) for r, d in zip(results, decisions, strict=True) if not d.authorized
    ]
    return {
        **base,
        "decision": REGULATORY_EVIDENCE,
        "evidence": [
            _evidence_item(r, d) for r, d in zip(results, decisions, strict=True) if d.authorized
        ],
        "context_sources": [
            _support_item(r, d, role) for r, d, role in support if role == "CONTEXT_ONLY"
        ],
        "applicability_limits": [
            _support_item(r, d, role)
            for r, d, role in support
            if role == "APPLICABILITY_LIMIT_ONLY"
        ],
        "citations": [c.model_dump(mode="json") for c in citations],
        "citation_checks": [check.model_dump(mode="json") for check in gated],
        "grounding": grounding_record(decisions, abstention_reason=None),
    }


SCOPE_MESSAGE = (
    " Las fuentes con alcance restringido (grounding_scope) fundamentan únicamente el alcance "
    "indicado; no fundamentan conclusiones sustantivas fuera de él."
)
SUPPORT_MESSAGE = (
    " Las secciones context_sources y applicability_limits no fundamentan ninguna conclusión."
)


def _has_support(assessment: dict[str, Any]) -> bool:
    return bool(assessment.get("context_sources") or assessment.get("applicability_limits"))


def _has_restricted_scope(assessment: dict[str, Any]) -> bool:
    return any(
        item.get("grounding_scope") != GROUNDING_SCOPE_UNRESTRICTED
        for item in assessment.get("evidence", ())
    )


def build_regulatory_response(assessment: dict[str, Any]) -> dict[str, Any]:
    """Deterministic synthesis: only register data, never invented text, dates or URLs."""
    common = {
        "intent": "REGULATORY",
        "reference_date": REGULATORY_REFERENCE_DATE.isoformat(),
        "excluded_match_count": assessment.get("excluded_match_count", 0),
        "grounding_policy": POLICY_ID,
        # Counts only, by category: retrieved but not authorised as grounding.
        "non_grounding_source_counts": non_grounding_source_counts(assessment.get("grounding")),
    }
    if assessment["decision"] != REGULATORY_EVIDENCE:
        reason = assessment["reason"]
        response = {
            **common,
            "status": INSUFFICIENT_EVIDENCE,
            "reason": reason,
            "evidence": [],
            "citations": [],
            "context_sources": [],
            "applicability_limits": [],
            "message": f"{ABSTENTION_MESSAGES[reason]} {ABSTENTION_NOTE}",
        }
        if "citation_checks" in assessment:
            # Only the rejection reasons: identifiers proposed by a model are not echoed back.
            response["rejected_citation_reasons"] = sorted(
                {r for check in assessment["citation_checks"] for r in check["reasons"]}
            )
        return response
    return {
        **common,
        "status": REGULATORY_EVIDENCE,
        "evidence": assessment["evidence"],
        "citations": assessment["citations"],
        "context_sources": assessment.get("context_sources", []),
        "applicability_limits": assessment.get("applicability_limits", []),
        "message": EVIDENCE_NOTE
        + (SUPPORT_MESSAGE if _has_support(assessment) else "")
        + (SCOPE_MESSAGE if _has_restricted_scope(assessment) else ""),
    }
