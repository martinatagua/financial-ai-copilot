from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from financial_ai_copilot.domain.models import ApplicationRecord, OperationStatus


def dump(make_record):
    """Mutable copy of the valid fixture record, ready to be altered and re-validated."""
    payload = make_record().model_dump()
    payload["rcc_months"] = [dict(m) for m in payload["rcc_months"]]
    payload["existing_obligations"] = [dict(o) for o in payload["existing_obligations"]]
    return payload


def test_valid_record_loads_with_decimal_amounts(make_record):
    record = make_record()
    assert record.application_period == "2026-12"
    assert record.annual_sales_pen == Decimal("1200000")
    assert isinstance(record.proposed_loan.tea, Decimal)


def test_record_survives_a_dump_and_validate_round_trip(make_record):
    record = make_record()
    assert ApplicationRecord.model_validate(record.model_dump()) == record


def test_record_is_immutable(make_record):
    record = make_record()
    with pytest.raises(ValidationError):
        record.application_id = "SYN-APP-0002"


def test_unknown_field_is_rejected(make_record):
    payload = dump(make_record)
    payload["dni"] = "12345678"
    with pytest.raises(ValidationError):
        ApplicationRecord.model_validate(payload)


@pytest.mark.parametrize("bad_id", ["SYN-APP-001", "SYN-APP-00001", "APP-0001", "syn-app-0001", ""])
def test_application_id_pattern(make_record, bad_id):
    with pytest.raises(ValidationError):
        make_record(application_id=bad_id)


def test_only_pen_is_accepted(make_record):
    with pytest.raises(ValidationError):
        make_record(currency="USD")


def test_negative_amount_is_rejected(make_record):
    with pytest.raises(ValidationError):
        make_record(annual_sales_pen="-1")


def test_non_finite_amount_is_rejected(make_record):
    with pytest.raises(ValidationError):
        make_record(annual_sales_pen="NaN")


def test_rcc_requires_exactly_six_months(make_record):
    payload = dump(make_record)
    assert len(payload["rcc_months"]) == 6
    payload["rcc_months"] = payload["rcc_months"][:5]
    with pytest.raises(ValidationError):
        ApplicationRecord.model_validate(payload)


def test_rcc_months_must_be_consecutive(make_record):
    payload = dump(make_record)
    payload["rcc_months"][3]["period"] = "2026-12"
    with pytest.raises(ValidationError, match="consecutive"):
        ApplicationRecord.model_validate(payload)


def test_last_rcc_month_cannot_be_after_the_application(make_record):
    payload = dump(make_record)
    payload["application_date"] = date(2026, 11, 30)
    with pytest.raises(ValidationError, match="later than the application"):
        ApplicationRecord.model_validate(payload)


def test_cash_flow_month_cannot_be_after_the_application(make_record):
    payload = dump(make_record)
    payload["monthly_cash_flow"]["reference_month"] = "2027-01"
    with pytest.raises(ValidationError, match="cash flow reference_month"):
        ApplicationRecord.model_validate(payload)


def test_mortgage_cannot_exceed_total(make_record):
    payload = dump(make_record)
    payload["rcc_months"][0]["total_debt_pen"] = Decimal("100")
    payload["rcc_months"][0]["mortgage_housing_debt_pen"] = Decimal("101")
    with pytest.raises(ValidationError, match="mortgage debt exceeds"):
        ApplicationRecord.model_validate(payload)


def test_mortgage_equal_to_total_is_accepted(make_record):
    payload = dump(make_record)
    payload["rcc_months"][0]["total_debt_pen"] = Decimal("100")
    payload["rcc_months"][0]["mortgage_housing_debt_pen"] = Decimal("100")
    assert ApplicationRecord.model_validate(payload) is not None


def test_mortgage_only_for_natural_persons(make_record):
    payload = dump(make_record)
    payload["borrower_kind"] = "LEGAL_PERSON"
    payload["rcc_months"][0]["mortgage_housing_debt_pen"] = Decimal("10")
    with pytest.raises(ValidationError, match="natural persons only"):
        ApplicationRecord.model_validate(payload)


def test_disbursed_operation_requires_a_positive_amount(make_record):
    with pytest.raises(ValidationError, match="positive disbursed_amount_pen"):
        make_record(operation_status="DISBURSED")
    with pytest.raises(ValidationError, match="positive disbursed_amount_pen"):
        make_record(operation_status="DISBURSED", disbursed_amount_pen="0")
    record = make_record(operation_status="DISBURSED", disbursed_amount_pen="25000")
    assert record.operation_status is OperationStatus.DISBURSED


def test_disbursed_amount_not_allowed_without_disbursement(make_record):
    with pytest.raises(ValidationError, match="only allowed for a DISBURSED"):
        make_record(disbursed_amount_pen="25000")


def test_obligation_ids_must_be_unique(make_record):
    payload = dump(make_record)
    payload["existing_obligations"] = [payload["existing_obligations"][0]] * 2
    with pytest.raises(ValidationError, match="unique"):
        ApplicationRecord.model_validate(payload)


def test_known_installment_requires_a_source(make_record):
    payload = dump(make_record)
    payload["existing_obligations"][0]["source_reference"] = None
    with pytest.raises(ValidationError, match="requires source_reference"):
        ApplicationRecord.model_validate(payload)


def test_unknown_installment_needs_no_source(make_record):
    obligation = {
        "obligation_id": "OBL-9",
        "obligor": "BORROWER",
        "monthly_installment_pen": None,
    }
    record = make_record(existing_obligations=[obligation])
    assert record.existing_obligations[0].monthly_installment_pen is None


def test_obligor_is_mandatory(make_record):
    obligation = {"obligation_id": "OBL-9", "monthly_installment_pen": None}
    with pytest.raises(ValidationError):
        make_record(existing_obligations=[obligation])


def test_sales_and_source_are_independent(make_record):
    only_amount = make_record(sales_source=None)
    only_source = make_record(annual_sales_pen=None)
    assert only_amount.annual_sales_pen == Decimal("1200000")
    assert only_source.annual_sales_pen is None


@pytest.mark.parametrize(
    "loan",
    [
        {"principal_pen": None, "tea": "0.3", "term_months": "12"},
        {"principal_pen": "0", "tea": "0.3", "term_months": "12"},
        {"principal_pen": "-5", "tea": "0.3", "term_months": "12"},
        {"principal_pen": "1000", "tea": None, "term_months": "12"},
        {"principal_pen": "1000", "tea": "-0.1", "term_months": "12"},
        {"principal_pen": "1000", "tea": "0", "term_months": "12.5"},
        {"principal_pen": "1000", "tea": "0.3", "term_months": "0"},
        {"principal_pen": "1000", "tea": "0.3", "term_months": None},
    ],
)
def test_dirty_loan_terms_reach_the_calculation(make_record, loan):
    """Invalid proposed-loan values must load: metrics classifies them as INVALID_PARAMETERS."""
    assert make_record(proposed_loan=loan).proposed_loan is not None


def test_non_finite_loan_terms_are_rejected(make_record):
    with pytest.raises(ValidationError):
        make_record(proposed_loan={"principal_pen": "Infinity", "tea": "0.3", "term_months": "12"})
