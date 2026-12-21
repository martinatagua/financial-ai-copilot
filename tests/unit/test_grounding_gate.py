"""Grounding gate, evidence checks, citation validation and abstention over the synthetic corpus."""

import pytest

from financial_ai_copilot import evidence as ev
from financial_ai_copilot import grounding_policy as gp
from financial_ai_copilot.regulatory_retrieval import RetrievalOutcome
from synthetic_support import (
    CONDITIONAL,
    CONTEXT_ONLY,
    FOUNDATION,
    HUMAN_REVIEW,
    INVENTED,
    NOT_APPLICABLE,
    PENDING_RESERVATION,
    TEMPORAL,
    TEMPORAL_TARGET,
    UNRESTRICTED_AUTHORISED,
    cite,
    outcome,
    retrieved,
)


def _assess(*results, proposer=ev.simulated_citation_proposer, claim_scope=None, **kwargs):
    return ev.assess_evidence(
        "consulta", outcome(*results, **kwargs), proposer=proposer, claim_scope=claim_scope
    )


def _decision(provision_id, claim_scope=None, **changes):
    return gp.assess_grounding_candidate(
        retrieved(provision_id, **changes), claim_scope=claim_scope
    )


# ------------------------------------------------------------------ eligibility by class
@pytest.mark.parametrize("provision_id", UNRESTRICTED_AUTHORISED)
def test_every_unrestricted_foundation_provision_is_a_candidate(provision_id):
    decision = _decision(provision_id)
    assert decision.candidate and decision.category == gp.FOUNDATION_CANDIDATE
    assert decision.reasons == ()


@pytest.mark.parametrize(
    ("provision_id", "category", "reason"),
    [
        (HUMAN_REVIEW, gp.HUMAN_REVIEW_REQUIRED, gp.SUITABILITY_HUMAN_REVIEW_REQUIRED),
        (CONTEXT_ONLY, gp.CONTEXT_ONLY, gp.SUITABILITY_CONTEXT_ONLY),
        (NOT_APPLICABLE, gp.NOT_APPLICABLE, gp.SUITABILITY_NOT_APPLICABLE),
    ],
)
def test_review_context_and_not_applicable_never_become_candidates(provision_id, category, reason):
    decision = _decision(provision_id)
    assert not decision.candidate
    assert decision.category == category
    assert reason in decision.reasons


def test_a_pending_reservation_blocks_grounding_even_for_a_foundation_provision():
    decision = _decision(PENDING_RESERVATION)
    assert decision.category == gp.FOUNDATION_CANDIDATE
    assert not decision.candidate
    assert gp.RESERVATION_PENDING in decision.reasons


def test_an_accepted_conditional_reservation_grounds_with_its_condition_visible():
    decision = _decision(CONDITIONAL)
    assert decision.candidate
    assert decision.conditions == (gp.CONDITION_RESERVATION_ACCEPTED_CONDITIONAL,)
    result = _assess(retrieved(CONDITIONAL))
    assert result["evidence"][0]["grounding_conditions"] == [
        gp.CONDITION_RESERVATION_ACCEPTED_CONDITIONAL
    ]


def test_an_unclassified_provision_never_grounds():
    unknown = retrieved(FOUNDATION, provision_id="PRV-SYN-E99", chunk_id="CHK-PRV-SYN-E99")
    decision = gp.assess_grounding_candidate(unknown)
    assert not decision.candidate
    assert decision.category == gp.UNCLASSIFIED
    assert gp.CLASSIFICATION_MISSING in decision.reasons
    assert not gp.assess_grounding_candidate(retrieved(FOUNDATION), classification={}).candidate


def test_the_stored_applicability_can_only_restrict_never_grant():
    for stored, expected in (
        ("BLOCKED", gp.BLOCKED),
        ("CONTEXT_ONLY", gp.CONTEXT_ONLY),
        ("NOT_APPLICABLE", gp.NOT_APPLICABLE),
    ):
        decision = _decision(FOUNDATION, mvp_applicability=stored)
        assert (decision.category, decision.candidate) == (expected, False)
    # ... and a context-only row cannot be promoted by a permissive stored value either
    decision = _decision(CONTEXT_ONLY, mvp_applicability="APPLICABLE")
    assert decision.category == gp.CONTEXT_ONLY and not decision.candidate
    assert _decision(FOUNDATION, mvp_applicability="WHATEVER").category == gp.UNCLASSIFIED


def test_the_retrieval_score_never_decides():
    low = _decision(FOUNDATION, rank=0.0001)
    high = _decision(HUMAN_REVIEW, rank=999.0)
    assert low.candidate and not high.candidate


def test_identity_must_be_verifiable():
    broken = _decision(FOUNDATION, chunk_id="CHK-OTHER")
    assert not broken.candidate and gp.IDENTITY_NOT_VERIFIABLE in broken.reasons


# ------------------------------------------------------------------ claim scope (strict both ways)
def test_the_temporal_provision_grounds_only_for_the_temporal_scope():
    assert _decision(TEMPORAL_TARGET, claim_scope=TEMPORAL).candidate
    for general in (None, gp.CLAIM_SCOPE_GENERAL):
        decision = _decision(TEMPORAL_TARGET, claim_scope=general)
        assert not decision.candidate and gp.GROUNDING_SCOPE_NOT_MATCHED in decision.reasons


def test_the_temporal_scope_never_unlocks_an_unrestricted_provision():
    decision = _decision(FOUNDATION, claim_scope=TEMPORAL)
    assert not decision.candidate and gp.GROUNDING_SCOPE_NOT_MATCHED in decision.reasons


@pytest.mark.parametrize("scope", ["", "temporal_validity", "ANY", 1, ["GENERAL"]])
def test_an_unknown_claim_scope_fails_closed(scope):
    assert not _decision(FOUNDATION, claim_scope=scope).candidate
    assert not _decision(TEMPORAL_TARGET, claim_scope=scope).candidate


# ------------------------------------------------------------------ evidence and citations
def test_a_validated_foundation_produces_evidence_and_valid_citations():
    result = _assess(retrieved(FOUNDATION))
    assert result["decision"] == ev.REGULATORY_EVIDENCE
    assert [e["provision_id"] for e in result["evidence"]] == [FOUNDATION]
    assert all(check["valid"] for check in result["citation_checks"])
    assert result["evidence"][0]["is_registry_summary"] is True
    assert result["evidence"][0]["is_literal_quote"] is False
    assert result["grounding"]["validated_grounding_sources"] == [FOUNDATION]


def test_a_literal_quote_is_rejected_because_only_summaries_exist():
    item = retrieved(FOUNDATION)
    check = ev.validate_citation(cite(item, form=ev.CITATION_FORM_LITERAL_QUOTE), [item])
    assert not check.valid and ev.FORM_NOT_ALLOWED_FOR_CONTENT_TYPE in check.reasons


def test_a_fragment_that_is_not_in_the_retrieved_text_is_rejected():
    item = retrieved(FOUNDATION)
    check = ev.validate_citation(cite(item, fragment="texto que no está en la disposición"), [item])
    assert ev.FRAGMENT_MISMATCH in check.reasons
    short = ev.validate_citation(cite(item, fragment=item.content[:10]), [item])
    assert ev.FRAGMENT_MISMATCH in short.reasons  # below the minimum length


def test_identifiers_not_retrieved_in_the_current_query_are_rejected():
    item = retrieved(FOUNDATION)
    source_id, provision_id = INVENTED
    invented = ev.validate_citation(
        cite(item, source_id=source_id, provision_id=provision_id), [item]
    )
    assert invented.reasons == (ev.NOT_RETRIEVED,)
    not_retrieved = ev.validate_citation(cite(retrieved("PRV-SYN-E03")), [item])
    assert not_retrieved.reasons == (ev.NOT_RETRIEVED,)
    malformed = ev.validate_citation({"source_id": "x"}, [item])
    assert malformed.reasons == (ev.MALFORMED_CITATION,)


def test_a_valid_citation_of_a_non_grounding_source_is_not_authorised():
    review, ok = retrieved(HUMAN_REVIEW), retrieved(FOUNDATION)

    def hostile(request, evidence):
        return [cite(review)]

    result = _assess(ok, review, proposer=hostile)
    assert result["decision"] == ev.INSUFFICIENT_EVIDENCE
    assert result["reason"] == ev.CITATION_VALIDATION_FAILED
    reasons = {r for c in result["citation_checks"] for r in c["reasons"]}
    assert ev.GROUNDING_NOT_AUTHORIZED in reasons
    assert "evidence" not in result  # global abstention: nothing is grounded


def test_one_invalid_citation_makes_the_whole_answer_abstain():
    first, second = retrieved(FOUNDATION), retrieved("PRV-SYN-E03")

    def mixed(request, evidence):
        return [cite(first), cite(second, fragment="invent" + "ado " * 10)]

    result = _assess(first, second, proposer=mixed)
    assert result["reason"] == ev.CITATION_VALIDATION_FAILED
    assert "evidence" not in result and "citations" not in result


def test_a_proposer_that_cites_an_excluded_or_invented_provision_is_rejected():
    ok = retrieved(FOUNDATION)
    for source_id, provision_id in (("SRC-SYN-REPEALED", "PRV-SYN-X01"), INVENTED):

        def hostile(request, evidence, s=source_id, p=provision_id):
            return [cite(ok, source_id=s, provision_id=p)]

        result = _assess(ok, proposer=hostile)
        assert result["reason"] == ev.CITATION_VALIDATION_FAILED


def test_the_proposer_only_sees_candidates():
    seen = []

    def spy(request, evidence):
        seen.extend(r.provision_id for r in evidence)
        return [cite(r) for r in evidence]

    _assess(retrieved(FOUNDATION), retrieved(HUMAN_REVIEW), retrieved(CONTEXT_ONLY), proposer=spy)
    assert seen == [FOUNDATION]


def test_a_proposer_that_proposes_nothing_abstains():
    result = _assess(retrieved(FOUNDATION), proposer=lambda request, evidence: [])
    assert result["decision"] == ev.INSUFFICIENT_EVIDENCE
    assert result["reason"] == ev.SOURCES_CANNOT_SUPPORT


# ------------------------------------------------------------------ abstention (C-07)
@pytest.mark.parametrize(
    "ids",
    [
        (HUMAN_REVIEW,),
        (PENDING_RESERVATION,),
        (CONTEXT_ONLY,),
        (NOT_APPLICABLE,),
        (CONTEXT_ONLY, NOT_APPLICABLE),
    ],
)
def test_without_an_eligible_foundation_the_answer_abstains_and_shows_nothing_else(ids):
    result = _assess(*(retrieved(i) for i in ids))
    assert result["decision"] == ev.INSUFFICIENT_EVIDENCE
    assert result["reason"] == ev.NO_ELIGIBLE_FOUNDATION
    response = ev.build_regulatory_response(result)
    assert response["status"] == ev.INSUFFICIENT_EVIDENCE
    for key in ("evidence", "citations", "context_sources", "applicability_limits"):
        assert response[key] == []
    assert sum(response["non_grounding_source_counts"].values()) == len(ids)
    text = str(response)
    assert all(retrieved(i).content not in text for i in ids)  # no restricted content is shown


def test_context_and_limits_appear_apart_only_next_to_a_valid_foundation():
    result = _assess(
        retrieved(FOUNDATION), retrieved(CONTEXT_ONLY), retrieved(NOT_APPLICABLE),
        retrieved(HUMAN_REVIEW), retrieved(PENDING_RESERVATION),
    )  # fmt: skip
    assert [e["provision_id"] for e in result["evidence"]] == [FOUNDATION]
    assert [c["provision_id"] for c in result["context_sources"]] == [CONTEXT_ONLY]
    assert [c["provision_id"] for c in result["applicability_limits"]] == [NOT_APPLICABLE]
    assert all(c["grounding"] is False for c in result["context_sources"])
    shown = str(result["evidence"] + result["context_sources"] + result["applicability_limits"])
    assert HUMAN_REVIEW not in shown and PENDING_RESERVATION not in shown
    counts = ev.build_regulatory_response(result)["non_grounding_source_counts"]
    assert counts["REVIEW_REQUIRED"] == 2


def test_the_cooperative_regime_scenario_is_a_limit_never_a_foundation():
    result = _assess(retrieved(FOUNDATION), retrieved(NOT_APPLICABLE))
    assert NOT_APPLICABLE not in {e["provision_id"] for e in result["evidence"]}
    assert result["applicability_limits"][0]["note"].startswith("Límite de aplicación")


@pytest.mark.parametrize(
    ("retrieval", "reason"),
    [
        (None, ev.RETRIEVAL_NOT_CONFIGURED),
        (RetrievalOutcome(query_status="QUERY_INVALID"), ev.QUERY_INVALID),
        (RetrievalOutcome(query_status="NO_SEARCH_TERMS"), ev.QUERY_WITHOUT_SEARCH_TERMS),
        (RetrievalOutcome(query_status="OK"), ev.NO_MATCHING_PROVISIONS),
        (RetrievalOutcome(query_status="OK", excluded_match_count=2), ev.ONLY_NON_ELIGIBLE_MATCHES),
    ],
)
def test_retrieval_outcomes_without_results_abstain_with_a_specific_reason(retrieval, reason):
    result = ev.assess_evidence("consulta", retrieval)
    assert (result["decision"], result["reason"]) == (ev.INSUFFICIENT_EVIDENCE, reason)
    response = ev.build_regulatory_response(result)
    assert response["evidence"] == [] and response["reason"] == reason


def test_a_result_the_registry_did_not_enable_is_never_used():
    for changes in (
        {"grounding_eligible": False},
        {"used_as_grounding": False},
        {"source_controls_passed": False},
        {"source_verification_status": "PENDING_VERIFICATION"},
        {"status_at_cutoff": "REPEALED"},
    ):
        result = _assess(retrieved(FOUNDATION, **changes))
        assert result["decision"] == ev.INSUFFICIENT_EVIDENCE, changes


def test_a_result_computed_for_another_reference_date_is_not_in_force():
    from datetime import date

    result = _assess(retrieved(FOUNDATION, reference_date=date(2026, 12, 19)))
    assert result["reason"] == ev.VALIDITY_NOT_VERIFIABLE


def test_the_same_provision_twice_is_an_identity_failure():
    item = retrieved(FOUNDATION)
    assert _assess(item, item)["reason"] == ev.SOURCES_CANNOT_SUPPORT


def test_the_abstention_never_states_a_favourable_or_unfavourable_reading():
    response = ev.build_regulatory_response(_assess(retrieved(CONTEXT_ONLY)))
    assert "ninguna conclusión" in response["message"]
