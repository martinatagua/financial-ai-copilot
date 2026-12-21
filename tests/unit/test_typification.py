from decimal import Decimal

import pytest

from financial_ai_copilot.domain.models import ApplicationRecord, BorrowerKind, RccMonth
from financial_ai_copilot.domain.typification import (
    HUMAN_REVIEW_REQUIRED,
    TYPIFICATION_PROVISIONS,
    RccEvidence,
    TypificationStatus,
    classify_rcc_month,
    typify,
)
from financial_ai_copilot.grounding_policy import FOUNDATION_CANDIDATE, default_classification
from financial_ai_copilot.regulatory_registry import load_registers

S = TypificationStatus
UNKNOWN_FIRST = [None, "10000", "10000", "10000", "10000", "10000"]


def variant(make_record, *, rcc_totals=None, rcc_mortgages=None, **overrides) -> ApplicationRecord:
    """Alternative record built from a dump of the valid fixture.

    ``rcc_totals`` / ``rcc_mortgages`` replace the six RCC values (strings or ``None``); the
    remaining keyword arguments replace top-level fields of the record.
    """
    payload = make_record().model_dump()
    months = [dict(m) for m in payload["rcc_months"]]
    for index, month in enumerate(months):
        if rcc_totals is not None:
            total = rcc_totals[index]
            month["total_debt_pen"] = None if total is None else Decimal(total)
        if rcc_mortgages is not None:
            mortgage = rcc_mortgages[index]
            month["mortgage_housing_debt_pen"] = None if mortgage is None else Decimal(mortgage)
    payload["rcc_months"] = months
    payload.update(overrides)
    return ApplicationRecord.model_validate(payload)


def loan(principal):
    return {"principal_pen": principal, "tea": "0.3", "term_months": "12"}


def month(total, mortgage=None) -> RccMonth:
    return RccMonth(period="2026-12", total_debt_pen=total, mortgage_housing_debt_pen=mortgage)


# --- classification of one RCC month --------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "total", "mortgage", "expected"),
    [
        # legal person: the total is what counts; boundary at S/ 20 000
        (BorrowerKind.LEGAL_PERSON, "20000", None, RccEvidence.KNOWN_NOT_ABOVE),
        (BorrowerKind.LEGAL_PERSON, "20000.01", None, RccEvidence.KNOWN_ABOVE),
        (BorrowerKind.LEGAL_PERSON, "0", None, RccEvidence.KNOWN_NOT_ABOVE),
        (BorrowerKind.LEGAL_PERSON, None, None, RccEvidence.UNKNOWN),
        # natural person, mortgage known: it is subtracted
        (BorrowerKind.NATURAL_PERSON, "25000", "5000", RccEvidence.KNOWN_NOT_ABOVE),
        (BorrowerKind.NATURAL_PERSON, "25000", "4999.99", RccEvidence.KNOWN_ABOVE),
        (BorrowerKind.NATURAL_PERSON, "25000", "0", RccEvidence.KNOWN_ABOVE),
        # natural person, mortgage unknown: only a total <= 20 000 is conclusive
        (BorrowerKind.NATURAL_PERSON, "20000", None, RccEvidence.KNOWN_NOT_ABOVE),
        (BorrowerKind.NATURAL_PERSON, "20000.01", None, RccEvidence.UNKNOWN),
        (BorrowerKind.NATURAL_PERSON, None, "100", RccEvidence.UNKNOWN),
    ],
)
def test_classify_rcc_month(kind, total, mortgage, expected):
    total = None if total is None else Decimal(total)
    mortgage = None if mortgage is None else Decimal(mortgage)
    evidence, _ = classify_rcc_month(month(total, mortgage), kind)
    assert evidence is expected


def test_classify_reports_the_regulatory_debt_after_the_mortgage():
    _, observed = classify_rcc_month(
        month(Decimal("25000"), Decimal("10000")), BorrowerKind.NATURAL_PERSON
    )
    assert observed == Decimal("15000")


# --- annual sales (rule 4) ------------------------------------------------------------------


def test_sales_exactly_at_the_limit_still_qualify(make_record):
    record = variant(
        make_record,
        annual_sales_pen="5000000",
        rcc_totals=["20000.01"] * 6,
        rcc_mortgages=["0"] * 6,
    )
    assert typify(record).status is S.SMALL_BUSINESS_CONFIRMED


def test_sales_above_the_limit_are_not_small_business(make_record):
    record = variant(make_record, annual_sales_pen="5000000.01", rcc_totals=["50000"] * 6)
    result = typify(record)
    assert result.status is S.NOT_SMALL_BUSINESS
    assert result.reasons == ("ANNUAL_SALES_ABOVE_LIMIT",)


# --- exclusions and ordering (rules 1-4) ----------------------------------------------------


def test_non_business_purpose(make_record):
    result = typify(variant(make_record, credit_purpose="OTHER"))
    assert (result.status, result.reasons) == (S.NOT_SMALL_BUSINESS, ("NON_BUSINESS_PURPOSE",))


def test_ente_juridico_is_excluded(make_record):
    record = variant(make_record, borrower_kind="ENTE_JURIDICO", rcc_totals=["90000"] * 6)
    result = typify(record)
    assert (result.status, result.reasons) == (S.NOT_SMALL_BUSINESS, ("EXCLUDED_ENTE_JURIDICO",))


def test_project_finance_is_excluded(make_record):
    record = variant(make_record, is_project_finance=True, rcc_totals=["90000"] * 6)
    result = typify(record)
    assert (result.status, result.reasons) == (S.NOT_SMALL_BUSINESS, ("EXCLUDED_PROJECT_FINANCE",))


def test_rule_order_exclusion_comes_before_sales(make_record):
    record = variant(make_record, borrower_kind="ENTE_JURIDICO", annual_sales_pen="9000000")
    assert typify(record).reasons == ("EXCLUDED_ENTE_JURIDICO",)


def test_rule_order_purpose_comes_before_exclusions(make_record):
    record = variant(make_record, credit_purpose="OTHER", is_project_finance=True)
    assert typify(record).reasons == ("NON_BUSINESS_PURPOSE",)


@pytest.mark.parametrize(
    "field",
    [
        "borrower_kind",
        "credit_purpose",
        "is_project_finance",
        "annual_sales_pen",
        "operation_status",
    ],
)
def test_missing_required_field_is_insufficient_data(make_record, field):
    result = typify(variant(make_record, **{field: None}))
    assert result.status is S.INSUFFICIENT_DATA
    assert result.missing_fields == (field,)


def test_missing_data_takes_precedence_over_exclusions(make_record):
    result = typify(variant(make_record, credit_purpose="OTHER", annual_sales_pen=None))
    assert result.status is S.INSUFFICIENT_DATA
    assert result.missing_fields == ("annual_sales_pen",)


def test_missing_sales_source_does_not_block_a_known_amount(make_record):
    record = variant(
        make_record,
        sales_source=None,
        rcc_totals=["30000"] * 6,
        rcc_mortgages=["0"] * 6,
    )
    result = typify(record)
    assert result.status is S.SMALL_BUSINESS_CONFIRMED
    assert result.warnings == ()


def test_field_estimate_adds_human_review_warning_to_any_outcome(make_record):
    confirmed = typify(
        variant(
            make_record,
            sales_source="FIELD_ESTIMATE",
            rcc_totals=["30000"] * 6,
            rcc_mortgages=["0"] * 6,
        )
    )
    excluded = typify(variant(make_record, sales_source="FIELD_ESTIMATE", credit_purpose="OTHER"))
    assert confirmed.warnings == (HUMAN_REVIEW_REQUIRED,)
    assert excluded.warnings == (HUMAN_REVIEW_REQUIRED,)
    assert typify(make_record()).warnings == ()


# --- RCC evidence (rule 5) ------------------------------------------------------------------


def test_one_month_above_confirms(make_record):
    record = variant(
        make_record,
        rcc_totals=["0", "0", "0", "20000.01", "0", "0"],
        rcc_mortgages=[None, None, None, "0", None, None],
    )
    result = typify(record)
    assert result.status is S.SMALL_BUSINESS_CONFIRMED
    assert result.reasons == ("RCC_DEBT_ABOVE_THRESHOLD_IN_A_MONTH",)


def test_month_exactly_at_threshold_is_not_above(make_record):
    result = typify(variant(make_record, rcc_totals=["20000"] * 6))
    assert result.status is S.CONDITIONAL_PENDING_DISBURSEMENT  # decided by the new credit


def test_known_above_month_confirms_even_with_unknown_months(make_record):
    record = variant(
        make_record,
        rcc_totals=[None, None, "30000", None, "5", None],
        rcc_mortgages=[None, None, "0", None, None, None],
    )
    assert typify(record).status is S.SMALL_BUSINESS_CONFIRMED


def test_natural_person_mortgage_known_removes_the_excess(make_record):
    """Total 25 000 but 10 000 is housing mortgage: regulatory debt 15 000, not above."""
    record = variant(
        make_record,
        rcc_totals=["25000"] * 6,
        rcc_mortgages=["10000"] * 6,
        proposed_loan=loan("10000"),
    )
    assert typify(record).status is S.NOT_SMALL_BUSINESS


def test_natural_person_over_threshold_only_with_mortgage_is_conditional(make_record):
    """Over S/ 20 000 only if the mortgage were counted: the new credit decides (35 000)."""
    record = variant(make_record, rcc_totals=["25000"] * 6, rcc_mortgages=["10000"] * 6)
    assert typify(record).status is S.CONDITIONAL_PENDING_DISBURSEMENT


def test_natural_person_unknown_mortgage_leaves_the_month_unknown(make_record):
    result = typify(variant(make_record, rcc_totals=["25000"] * 6))
    assert result.status is S.INSUFFICIENT_DATA
    assert len(result.missing_fields) == 6


def test_legal_person_total_is_not_reduced_by_a_mortgage(make_record):
    record = variant(make_record, borrower_kind="LEGAL_PERSON", rcc_totals=["25000"] * 6)
    assert typify(record).status is S.SMALL_BUSINESS_CONFIRMED


# --- new credit: requested vs disbursed (rule 6) --------------------------------------------


def test_requested_above_threshold_is_conditional_not_confirmed(make_record):
    result = typify(variant(make_record, proposed_loan=loan("20000.01")))
    assert result.status is S.CONDITIONAL_PENDING_DISBURSEMENT


def test_requested_exactly_at_threshold_is_not_small_business(make_record):
    assert typify(variant(make_record, proposed_loan=loan("20000"))).status is S.NOT_SMALL_BUSINESS


def test_missing_requested_amount_is_insufficient(make_record):
    result = typify(variant(make_record, proposed_loan=loan(None)))
    assert result.status is S.INSUFFICIENT_DATA
    assert result.missing_fields == ("proposed_loan.principal_pen",)


def test_disbursed_above_threshold_confirms(make_record):
    record = variant(make_record, operation_status="DISBURSED", disbursed_amount_pen="20000.01")
    assert typify(record).status is S.SMALL_BUSINESS_CONFIRMED


def test_disbursed_exactly_at_threshold_does_not_confirm(make_record):
    record = variant(make_record, operation_status="DISBURSED", disbursed_amount_pen="20000")
    assert typify(record).status is S.NOT_SMALL_BUSINESS


def test_the_disbursed_amount_counts_not_the_requested_one(make_record):
    """Requested 35 000 but only 15 000 was actually disbursed."""
    record = variant(make_record, operation_status="DISBURSED", disbursed_amount_pen="15000")
    assert typify(record).status is S.NOT_SMALL_BUSINESS


# --- OD-11: unknown months (rule 7) ---------------------------------------------------------


def test_unknown_month_without_disbursement_is_insufficient(make_record):
    result = typify(variant(make_record, rcc_totals=UNKNOWN_FIRST))
    assert result.status is S.INSUFFICIENT_DATA
    assert result.missing_fields == ("rcc_months[2026-07]",)


def test_od11_verified_disbursement_above_threshold_confirms_with_unknown_months(make_record):
    record = variant(
        make_record,
        rcc_totals=[None] * 6,
        operation_status="DISBURSED",
        disbursed_amount_pen="30000",
    )
    result = typify(record)
    assert result.status is S.SMALL_BUSINESS_CONFIRMED
    assert result.reasons == ("OD11_VERIFIED_DISBURSEMENT_ABOVE_THRESHOLD_WITH_UNKNOWN_RCC",)


def test_od11_exactly_at_threshold_does_not_apply(make_record):
    record = variant(
        make_record,
        rcc_totals=UNKNOWN_FIRST,
        operation_status="DISBURSED",
        disbursed_amount_pen="20000",
    )
    assert typify(record).status is S.INSUFFICIENT_DATA


def test_od11_never_applies_to_an_undisbursed_application(make_record):
    record = variant(make_record, rcc_totals=[None] * 6, proposed_loan=loan("500000"))
    result = typify(record)
    assert result.status is S.INSUFFICIENT_DATA
    assert len(result.missing_fields) == 6


@pytest.mark.parametrize(
    "exclusion",
    [
        {"annual_sales_pen": "5000000.01"},
        {"credit_purpose": "OTHER"},
        {"is_project_finance": True},
        {"borrower_kind": "ENTE_JURIDICO"},
    ],
)
def test_od11_does_not_override_the_mandatory_rules(make_record, exclusion):
    record = variant(
        make_record,
        rcc_totals=[None] * 6,
        operation_status="DISBURSED",
        disbursed_amount_pen="900000",
        **exclusion,
    )
    assert typify(record).status is S.NOT_SMALL_BUSINESS


def test_od11_does_not_override_missing_required_data(make_record):
    record = variant(
        make_record,
        rcc_totals=[None] * 6,
        operation_status="DISBURSED",
        disbursed_amount_pen="900000",
        annual_sales_pen=None,
    )
    assert typify(record).status is S.INSUFFICIENT_DATA


# --- output contract ------------------------------------------------------------------------


def test_criteria_trace_each_rcc_month_to_a_provision(make_record):
    result = typify(variant(make_record, rcc_totals=UNKNOWN_FIRST))
    rcc_criteria = [c for c in result.criteria if c.criterion.startswith("RCC_DEBT")]
    assert len(rcc_criteria) == 6
    assert rcc_criteria[0].evidence_state is RccEvidence.UNKNOWN
    assert rcc_criteria[0].met is None
    assert rcc_criteria[0].observed is None
    assert rcc_criteria[1].evidence_state is RccEvidence.KNOWN_NOT_ABOVE
    assert rcc_criteria[1].met is False
    assert rcc_criteria[1].threshold == Decimal("20000")
    assert {c.provision_id for c in result.criteria} <= set(TYPIFICATION_PROVISIONS)


def test_typification_is_independent_of_the_indicators(make_record):
    """Negative cash flow or an invalid loan must not change the regulatory typification."""
    flow = {
        "reference_month": "2026-11",
        "sales_pen": "1",
        "cost_of_sales_pen": "9",
        "operating_expenses_pen": "9",
        "taxes_pen": "9",
        "other_net_family_income_pen": "0",
        "family_expenses_pen": "9",
    }
    bad_loan = {"principal_pen": "35000", "tea": "-1", "term_months": "0"}
    record = variant(make_record, monthly_cash_flow=flow, proposed_loan=bad_loan)
    assert typify(record).status is S.CONDITIONAL_PENDING_DISBURSEMENT


def test_cited_provisions_exist_in_the_synthetic_corpus_and_are_usable_as_grounding():
    """The provenance of every criterion is a provision of the SYNTHETIC corpus, never a real id."""
    snapshot = load_registers()
    classification = default_classification()
    for provision_id in TYPIFICATION_PROVISIONS:
        assert provision_id.startswith("PRV-SYN-"), provision_id
        matches = [c for c in snapshot.chunks if c.provision_id == provision_id]
        assert len(matches) == 1, provision_id
        chunk = matches[0]
        assert chunk.row["used_as_grounding"] == "true", provision_id
        assert chunk.row["status_at_cutoff"] == "IN_FORCE", provision_id
        assert chunk.grounding_eligible, provision_id
        assert classification[provision_id].suitability == FOUNDATION_CANDIDATE, provision_id


def test_every_criterion_cites_a_typification_provision(make_record):
    result = typify(make_record())
    assert result.criteria
    assert {c.provision_id for c in result.criteria} <= set(TYPIFICATION_PROVISIONS)
