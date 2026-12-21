from decimal import Decimal

import pytest

from financial_ai_copilot.domain.metrics import (
    INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE,
    MONTHLY_AVAILABLE_CASH_FLOW,
    POLICY_MARK,
    PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT,
    PROPOSED_INSTALLMENT_M,
    TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY,
    TOTAL_MONTHLY_DEBT_SERVICE,
    WARNING_ANNUALIZATION,
    WARNING_EXCLUDES_OTHER_DEBT,
    WARNING_INTERNAL_PROXY,
    MetricResult,
    MetricStatus,
    PolicyCheckStatus,
    compute_indicators,
    existing_monthly_debt_service,
    french_installment,
    internal_policy_checks,
    internal_total_debt_service_coverage,
    monthly_available_cash_flow,
    proposed_installment_coverage_excl_other_debt,
    quantize_amount,
    quantize_ratio,
    total_debt_to_annualized_net_business_income_proxy,
    total_monthly_debt_service,
)
from financial_ai_copilot.domain.models import ApplicationRecord, ExistingObligation

M = MetricStatus
D = Decimal


def variant(make_record, *, flow=None, loan=None, obligations=None, last_rcc_total="keep"):
    """Alternative record built from a dump of the valid fixture.

    ``flow`` / ``loan`` update the cash-flow and loan dicts; ``obligations`` replaces the list;
    ``last_rcc_total`` replaces the total of the last RCC month (``None`` = unknown).
    """
    payload = make_record().model_dump()
    payload["monthly_cash_flow"] = {**payload["monthly_cash_flow"], **(flow or {})}
    payload["proposed_loan"] = {**payload["proposed_loan"], **(loan or {})}
    if obligations is not None:
        payload["existing_obligations"] = obligations
    months = [dict(m) for m in payload["rcc_months"]]
    if last_rcc_total != "keep":
        months[-1]["total_debt_pen"] = None if last_rcc_total is None else D(last_rcc_total)
    payload["rcc_months"] = months
    return ApplicationRecord.model_validate(payload)


def obligation(obligation_id, installment, *, obligor="BORROWER", repaid=False):
    return {
        "obligation_id": obligation_id,
        "obligor": obligor,
        "monthly_installment_pen": None if installment is None else D(installment),
        "source_reference": None if installment is None else "SYN-DOC-0001",
        "to_be_repaid_by_new_loan": repaid,
    }


def parsed(*items) -> tuple[ExistingObligation, ...]:
    return tuple(ExistingObligation.model_validate(item) for item in items)


def metric(code, value) -> MetricResult:
    """An upstream metric that is already computed (``OK``)."""
    return MetricResult(code=code, status=M.OK, value=D(value))


# --- Quantization ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.005", "0.00"), ("0.015", "0.02"), ("0.025", "0.02"), ("1.005", "1.00"), ("2.675", "2.68")],
)
def test_amounts_round_half_even_to_two_decimals(raw, expected):
    assert quantize_amount(D(raw)) == D(expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0.00005", "0.0000"),
        ("0.00015", "0.0002"),
        ("0.03125", "0.0312"),
        ("0.09375", "0.0938"),
        ("2.04089205", "2.0409"),
    ],
)
def test_ratios_round_half_even_to_four_decimals(raw, expected):
    assert quantize_ratio(D(raw)) == D(expected)


# --- French installment: reference values ---------------------------------------------------
# Expected values were computed independently with floating point (``math``) and rounded to
# 2 decimals; the implementation under test uses Decimal.


@pytest.mark.parametrize(
    ("principal", "tea", "term", "expected"),
    [
        ("10000", "0.24", 12, "934.53"),
        ("35000", "0.30", 24, "1894.90"),
        ("20000", "0.18", 36, "709.74"),
        ("50000", "0.12", 48, "1301.68"),
        ("10000", "0", 3, "3333.33"),  # TEA = 0: P / n
        ("35000", "0", 24, "1458.33"),
    ],
)
def test_french_installment_reference_values(principal, tea, term, expected):
    result = french_installment(D(principal), D(tea), term)
    assert result.code == PROPOSED_INSTALLMENT_M
    assert result.status is M.OK
    assert result.value == D(expected)
    assert result.reasons == ()


def test_installment_rounding_is_half_even():
    # 5 / 8 = 0.625 exactly: banker's rounding gives 0.62, not 0.63
    assert french_installment(D("5"), D("0"), 8).value == D("0.62")


@pytest.mark.parametrize("tea", ["0.01", "0.30", "0.85"])
@pytest.mark.parametrize(
    ("principal", "term"), [("1000", 6), ("25000", 24), ("80000", 60), ("100000", 360)]
)
def test_french_installment_matches_a_float_reference(principal, tea, term):
    monthly_rate = (1 + float(tea)) ** (1 / 12) - 1
    reference = float(principal) * monthly_rate / (1 - (1 + monthly_rate) ** (-term))
    result = french_installment(D(principal), D(tea), term)
    assert float(result.value) == pytest.approx(reference, abs=0.0051)


def test_tea_zero_is_valid_and_continuous_with_a_tiny_positive_tea():
    zero = french_installment(D("12000"), D("0"), 12)
    tiny = french_installment(D("12000"), D("0.000001"), 12)
    assert zero.status is M.OK
    assert zero.value == D("1000.00")
    assert tiny.status is M.OK
    assert abs(tiny.value - zero.value) < D("0.01")


def test_tea_zero_is_not_the_same_as_tea_missing():
    assert french_installment(D("1000"), D("0"), 10).status is M.OK
    missing = french_installment(D("1000"), None, 10)
    assert missing.status is M.INVALID_PARAMETERS
    assert missing.value is None
    assert "TEA_MISSING" in missing.reasons


def test_negative_tea_is_invalid_not_clamped():
    result = french_installment(D("1000"), D("-0.01"), 10)
    assert result.status is M.INVALID_PARAMETERS
    assert result.reasons == ("TEA_NEGATIVE",)
    assert result.value is None


def test_integer_and_integral_decimal_terms_are_accepted():
    assert french_installment(D("1200"), D("0"), 12).value == D("100.00")
    assert french_installment(D("1200"), D("0"), D("12")).value == D("100.00")
    assert french_installment(D("1200"), D("0"), D("12.0")).value == D("100.00")


@pytest.mark.parametrize(
    ("principal", "tea", "term", "reason"),
    [
        (None, D("0.3"), 12, "PRINCIPAL_MISSING"),
        (D("0"), D("0.3"), 12, "PRINCIPAL_NOT_POSITIVE"),
        (D("-1"), D("0.3"), 12, "PRINCIPAL_NOT_POSITIVE"),
        (D("NaN"), D("0.3"), 12, "PRINCIPAL_NOT_POSITIVE"),
        (D("Infinity"), D("0.3"), 12, "PRINCIPAL_NOT_POSITIVE"),
        (D("1000"), D("NaN"), 12, "TEA_NOT_FINITE"),
        (D("1000"), D("0.3"), None, "TERM_MISSING"),
        (D("1000"), D("0.3"), D("12.5"), "TERM_NOT_INTEGER"),
        (D("1000"), D("0.3"), D("NaN"), "TERM_NOT_INTEGER"),
        (D("1000"), D("0.3"), 0, "TERM_NOT_POSITIVE"),
        (D("1000"), D("0.3"), -6, "TERM_NOT_POSITIVE"),
    ],
)
def test_invalid_parameters_are_reported_without_calculating(principal, tea, term, reason):
    result = french_installment(principal, tea, term)
    assert result.status is M.INVALID_PARAMETERS
    assert result.value is None
    assert reason in result.reasons


def test_every_invalid_parameter_is_reported_at_once():
    result = french_installment(D("-1"), None, D("0.5"))
    assert result.status is M.INVALID_PARAMETERS
    assert set(result.reasons) == {"PRINCIPAL_NOT_POSITIVE", "TEA_MISSING", "TERM_NOT_INTEGER"}


def test_grace_period_or_irregular_schedule_is_not_computable():
    result = french_installment(D("1000"), D("0.3"), 12, regular_schedule=False)
    assert result.status is M.NOT_COMPUTABLE
    assert result.value is None
    assert result.reasons == ("GRACE_PERIOD_OR_IRREGULAR_SCHEDULE",)


def test_invalid_parameters_take_precedence_over_an_irregular_schedule():
    result = french_installment(D("1000"), None, 12, regular_schedule=False)
    assert result.status is M.INVALID_PARAMETERS


def test_tea_sanity_range_is_configurable_and_has_no_default():
    huge = D("9.99")
    assert french_installment(D("1000"), huge, 12).status is M.OK  # no range: not checked
    bounded = french_installment(D("1000"), huge, 12, tea_sanity_range=(D("0"), D("1")))
    assert bounded.status is M.INVALID_PARAMETERS
    assert bounded.reasons == ("TEA_OUT_OF_SANITY_RANGE",)


@pytest.mark.parametrize("edge", ["0", "1"])
def test_tea_sanity_range_bounds_are_inclusive(edge):
    result = french_installment(D("1000"), D(edge), 12, tea_sanity_range=(D("0"), D("1")))
    assert result.status is M.OK


def test_a_degenerate_rate_is_not_computable_instead_of_dividing_by_zero():
    """A positive TEA too small for the working precision cannot be annuitized."""
    result = french_installment(D("1000"), D("1E-60"), 12)
    assert result.status is M.NOT_COMPUTABLE
    assert result.reasons == ("NUMERICALLY_DEGENERATE_RATE",)
    assert result.value is None


# --- Monthly available cash flow ------------------------------------------------------------


def test_cash_flow_positive_follows_the_approved_formula(make_record):
    # 20000 - 8000 - 4000 - 500 + 1000 - 3000
    result = monthly_available_cash_flow(make_record().monthly_cash_flow)
    assert result.code == MONTHLY_AVAILABLE_CASH_FLOW
    assert result.status is M.OK
    assert result.value == D("5500.00")
    assert result.missing_fields == ()


@pytest.mark.parametrize(("family_expenses", "expected"), [("8500", "0.00"), ("9000", "-500.00")])
def test_cash_flow_zero_and_negative_are_reported_as_they_are(
    make_record, family_expenses, expected
):
    record = variant(make_record, flow={"family_expenses_pen": D(family_expenses)})
    result = monthly_available_cash_flow(record.monthly_cash_flow)
    assert result.status is M.OK
    assert result.value == D(expected)


@pytest.mark.parametrize(
    "component",
    [
        "sales_pen",
        "cost_of_sales_pen",
        "operating_expenses_pen",
        "taxes_pen",
        "other_net_family_income_pen",
        "family_expenses_pen",
    ],
)
def test_cash_flow_missing_component_is_insufficient_data(make_record, component):
    record = variant(make_record, flow={component: None})
    result = monthly_available_cash_flow(record.monthly_cash_flow)
    assert result.status is M.INSUFFICIENT_DATA
    assert result.value is None
    assert result.missing_fields == (f"monthly_cash_flow.{component}",)


def test_cash_flow_lists_every_missing_component(make_record):
    record = variant(make_record, flow={"sales_pen": None, "taxes_pen": None})
    result = monthly_available_cash_flow(record.monthly_cash_flow)
    assert result.missing_fields == ("monthly_cash_flow.sales_pen", "monthly_cash_flow.taxes_pen")


def test_cash_flow_missing_is_not_zero(make_record):
    explicit_zero = variant(make_record, flow={"other_net_family_income_pen": D("0")})
    assert monthly_available_cash_flow(explicit_zero.monthly_cash_flow).value == D("4500.00")


def test_cash_flow_rounds_half_even_to_two_decimals(make_record):
    zeros = {
        "cost_of_sales_pen": D("0"),
        "operating_expenses_pen": D("0"),
        "taxes_pen": D("0"),
        "other_net_family_income_pen": D("0"),
        "family_expenses_pen": D("0"),
    }
    low = variant(make_record, flow={**zeros, "sales_pen": D("100.005")})
    high = variant(make_record, flow={**zeros, "sales_pen": D("100.015")})
    assert monthly_available_cash_flow(low.monthly_cash_flow).value == D("100.00")
    assert monthly_available_cash_flow(high.monthly_cash_flow).value == D("100.02")


# --- Existing debt service and spouse obligations -------------------------------------------


def test_existing_debt_service_is_the_sum_of_known_installments():
    items = parsed(obligation("A", "800"), obligation("B", "250.50"))
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert result.status is M.OK
    assert result.value == D("1050.50")


def test_existing_debt_service_is_rounded_to_two_decimals():
    items = parsed(obligation("A", "100.005"))
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert result.value == D("100.00")


def test_no_existing_obligations_means_zero_service():
    result = existing_monthly_debt_service((), spouse_income_included=False)
    assert (result.status, result.value) == (M.OK, D("0.00"))


def test_obligations_repaid_by_the_new_loan_are_excluded_even_if_unknown():
    items = parsed(obligation("A", "800"), obligation("B", None, repaid=True))
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert (result.status, result.value) == (M.OK, D("800.00"))


def test_unknown_installment_makes_the_service_not_computable():
    items = parsed(obligation("A", "800"), obligation("OBL-9", None))
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert result.status is M.NOT_COMPUTABLE
    assert result.value is None
    assert result.reasons == ("UNKNOWN_INSTALLMENT:OBL-9",)


def test_every_unknown_installment_is_listed():
    items = parsed(obligation("X", None), obligation("A", "800"), obligation("Y", None))
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert result.reasons == ("UNKNOWN_INSTALLMENT:X", "UNKNOWN_INSTALLMENT:Y")


def test_a_known_zero_installment_is_not_unknown():
    items = parsed(obligation("A", "0"))
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert (result.status, result.value) == (M.OK, D("0.00"))


def test_spouse_obligation_is_excluded_when_spouse_income_is_not_included():
    items = parsed(obligation("A", "800"), obligation("S", "300", obligor="SPOUSE"))
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert result.value == D("800.00")
    assert result.warnings == ("SPOUSE_OBLIGATION_EXCLUDED:S",)


def test_spouse_obligation_is_included_when_spouse_income_is_included():
    items = parsed(obligation("A", "800"), obligation("S", "300", obligor="SPOUSE"))
    result = existing_monthly_debt_service(items, spouse_income_included=True)
    assert result.value == D("1100.00")
    assert result.warnings == ()


def test_unknown_spouse_installment_matters_only_when_the_spouse_is_included():
    items = parsed(obligation("A", "800"), obligation("S", None, obligor="SPOUSE"))
    excluded = existing_monthly_debt_service(items, spouse_income_included=False)
    included = existing_monthly_debt_service(items, spouse_income_included=True)
    assert (excluded.status, excluded.value) == (M.OK, D("800.00"))
    assert included.status is M.NOT_COMPUTABLE
    assert included.reasons == ("UNKNOWN_INSTALLMENT:S",)


def test_spouse_exclusion_warning_survives_a_not_computable_result():
    items = parsed(
        obligation("A", None), obligation("S", "300", obligor="SPOUSE"), obligation("B", "100")
    )
    result = existing_monthly_debt_service(items, spouse_income_included=False)
    assert result.status is M.NOT_COMPUTABLE
    assert result.warnings == ("SPOUSE_OBLIGATION_EXCLUDED:S",)


# --- Total debt service ---------------------------------------------------------------------


def test_total_service_adds_existing_and_proposed():
    existing = metric("EXISTING_MONTHLY_DEBT_SERVICE", "800.00")
    proposed = metric(PROPOSED_INSTALLMENT_M, "1894.90")
    result = total_monthly_debt_service(existing, proposed)
    assert result.code == TOTAL_MONTHLY_DEBT_SERVICE
    assert (result.status, result.value) == (M.OK, D("2694.90"))


def test_total_service_keeps_the_spouse_exclusion_warning():
    items = parsed(obligation("A", "800"), obligation("S", "300", obligor="SPOUSE"))
    existing = existing_monthly_debt_service(items, spouse_income_included=False)
    proposed = metric(PROPOSED_INSTALLMENT_M, "1894.90")
    result = total_monthly_debt_service(existing, proposed)
    assert result.value == D("2694.90")
    assert result.warnings == ("SPOUSE_OBLIGATION_EXCLUDED:S",)


def test_total_service_is_not_computable_when_existing_is():
    existing = existing_monthly_debt_service(
        parsed(obligation("X", None)), spouse_income_included=False
    )
    result = total_monthly_debt_service(existing, metric(PROPOSED_INSTALLMENT_M, "1894.90"))
    assert result.status is M.NOT_COMPUTABLE
    assert result.value is None
    assert "UPSTREAM:EXISTING_MONTHLY_DEBT_SERVICE:NOT_COMPUTABLE" in result.reasons


def test_total_service_is_invalid_when_the_installment_parameters_are_invalid():
    existing = metric("EXISTING_MONTHLY_DEBT_SERVICE", "800.00")
    proposed = french_installment(D("1000"), None, 12)
    result = total_monthly_debt_service(existing, proposed)
    assert result.status is M.INVALID_PARAMETERS
    assert "TEA_MISSING" in result.reasons


def test_invalid_parameters_outrank_not_computable_when_both_upstreams_fail():
    existing = existing_monthly_debt_service(
        parsed(obligation("X", None)), spouse_income_included=False
    )
    proposed = french_installment(D("1000"), D("-1"), 12)
    result = total_monthly_debt_service(existing, proposed)
    assert result.status is M.INVALID_PARAMETERS
    assert "UPSTREAM:EXISTING_MONTHLY_DEBT_SERVICE:NOT_COMPUTABLE" in result.reasons
    assert f"UPSTREAM:{PROPOSED_INSTALLMENT_M}:INVALID_PARAMETERS" in result.reasons


def test_total_service_is_not_computable_with_a_grace_period():
    existing = metric("EXISTING_MONTHLY_DEBT_SERVICE", "800.00")
    proposed = french_installment(D("1000"), D("0.3"), 12, regular_schedule=False)
    assert total_monthly_debt_service(existing, proposed).status is M.NOT_COMPUTABLE


# --- Coverage functions ---------------------------------------------------------------------


def test_total_coverage_divides_cash_flow_by_total_service():
    result = internal_total_debt_service_coverage(
        metric(MONTHLY_AVAILABLE_CASH_FLOW, "5500.00"),
        metric(TOTAL_MONTHLY_DEBT_SERVICE, "2694.90"),
    )
    assert result.code == INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE
    assert (result.status, result.value) == (M.OK, D("2.0409"))
    assert result.warnings == ()


def test_installment_coverage_divides_cash_flow_by_the_installment_and_warns():
    result = proposed_installment_coverage_excl_other_debt(
        metric(MONTHLY_AVAILABLE_CASH_FLOW, "5500.00"), metric(PROPOSED_INSTALLMENT_M, "1894.90")
    )
    assert result.code == PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT
    assert (result.status, result.value) == (M.OK, D("2.9025"))
    assert result.warnings == (WARNING_EXCLUDES_OTHER_DEBT,)


@pytest.mark.parametrize(
    ("cash", "denominator", "expected"), [("1", "32", "0.0312"), ("3", "32", "0.0938")]
)
def test_coverage_ratios_round_half_even_to_four_decimals(cash, denominator, expected):
    result = internal_total_debt_service_coverage(
        metric(MONTHLY_AVAILABLE_CASH_FLOW, cash), metric(TOTAL_MONTHLY_DEBT_SERVICE, denominator)
    )
    assert result.value == D(expected)


@pytest.mark.parametrize("denominator", ["0.00", "-10.00"])
def test_a_non_positive_denominator_is_invalid_and_never_infinite(denominator):
    result = proposed_installment_coverage_excl_other_debt(
        metric(MONTHLY_AVAILABLE_CASH_FLOW, "5500.00"), metric(PROPOSED_INSTALLMENT_M, denominator)
    )
    assert result.status is M.INVALID_DENOMINATOR
    assert result.value is None
    assert result.warnings == (WARNING_EXCLUDES_OTHER_DEBT,)


def test_the_denominator_is_checked_before_the_cash_flow():
    result = internal_total_debt_service_coverage(
        metric(MONTHLY_AVAILABLE_CASH_FLOW, "-100.00"), metric(TOTAL_MONTHLY_DEBT_SERVICE, "0.00")
    )
    assert result.status is M.INVALID_DENOMINATOR


@pytest.mark.parametrize("cash", ["0.00", "-0.01", "-500.00"])
def test_a_non_positive_cash_flow_has_its_own_status(cash):
    result = internal_total_debt_service_coverage(
        metric(MONTHLY_AVAILABLE_CASH_FLOW, cash), metric(TOTAL_MONTHLY_DEBT_SERVICE, "100.00")
    )
    assert result.status is M.NON_POSITIVE_CASH_FLOW
    assert result.value is None


def test_a_failed_upstream_blocks_the_coverage_and_is_traceable():
    cash = MetricResult(
        code=MONTHLY_AVAILABLE_CASH_FLOW,
        status=M.INSUFFICIENT_DATA,
        missing_fields=("monthly_cash_flow.taxes_pen",),
    )
    result = internal_total_debt_service_coverage(
        cash, metric(TOTAL_MONTHLY_DEBT_SERVICE, "100.00")
    )
    assert result.status is M.INSUFFICIENT_DATA
    assert result.missing_fields == ("monthly_cash_flow.taxes_pen",)
    assert result.reasons[0] == f"UPSTREAM:{MONTHLY_AVAILABLE_CASH_FLOW}:INSUFFICIENT_DATA"


def test_insufficient_data_outranks_not_computable_in_the_coverage():
    cash = MetricResult(code=MONTHLY_AVAILABLE_CASH_FLOW, status=M.INSUFFICIENT_DATA)
    total = MetricResult(code=TOTAL_MONTHLY_DEBT_SERVICE, status=M.NOT_COMPUTABLE)
    assert internal_total_debt_service_coverage(cash, total).status is M.INSUFFICIENT_DATA


def test_the_installment_coverage_warning_is_kept_when_it_fails():
    cash = MetricResult(code=MONTHLY_AVAILABLE_CASH_FLOW, status=M.INSUFFICIENT_DATA)
    result = proposed_installment_coverage_excl_other_debt(
        cash, metric(PROPOSED_INSTALLMENT_M, "1.00")
    )
    assert result.warnings == (WARNING_EXCLUDES_OTHER_DEBT,)


# --- Debt proxy -----------------------------------------------------------------------------


def test_proxy_uses_the_last_rcc_month_and_net_business_income(make_record):
    # last RCC 45000; net monthly income 20000 - 8000 - 4000 - 500 = 7500; annual 90000
    result = compute_indicators(variant(make_record, last_rcc_total="45000")).debt_proxy
    assert result.code == TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY
    assert result.status is M.OK
    assert result.value == D("0.5000")
    assert result.warnings == (WARNING_ANNUALIZATION, WARNING_INTERNAL_PROXY)


def test_proxy_ignores_family_income_and_expenses(make_record):
    changed = variant(
        make_record,
        flow={"other_net_family_income_pen": D("99999"), "family_expenses_pen": D("1")},
    )
    assert compute_indicators(changed).debt_proxy.value == D("0.1111")


def test_proxy_with_zero_debt_is_zero_not_an_error(make_record):
    result = compute_indicators(variant(make_record, last_rcc_total="0")).debt_proxy
    assert (result.status, result.value) == (M.OK, D("0.0000"))


@pytest.mark.parametrize(("debt", "expected"), [("4.5", "0.0000"), ("13.5", "0.0002")])
def test_proxy_rounds_half_even(make_record, debt, expected):
    result = compute_indicators(variant(make_record, last_rcc_total=debt)).debt_proxy
    assert result.value == D(expected)


def test_proxy_unknown_last_rcc_month_is_insufficient_data(make_record):
    result = compute_indicators(variant(make_record, last_rcc_total=None)).debt_proxy
    assert result.status is M.INSUFFICIENT_DATA
    assert result.missing_fields == ("rcc_months[last].total_debt_pen",)
    assert result.value is None


def test_proxy_missing_business_component_is_insufficient_data(make_record):
    result = compute_indicators(variant(make_record, flow={"sales_pen": None})).debt_proxy
    assert result.status is M.INSUFFICIENT_DATA
    assert result.missing_fields == ("monthly_cash_flow.sales_pen",)


def test_proxy_lists_every_missing_input(make_record):
    record = variant(make_record, flow={"taxes_pen": None}, last_rcc_total=None)
    result = compute_indicators(record).debt_proxy
    assert result.missing_fields == (
        "rcc_months[last].total_debt_pen",
        "monthly_cash_flow.taxes_pen",
    )


def test_proxy_failures_keep_the_internal_approximation_warnings(make_record):
    result = compute_indicators(variant(make_record, last_rcc_total=None)).debt_proxy
    assert result.warnings == (WARNING_ANNUALIZATION, WARNING_INTERNAL_PROXY)


@pytest.mark.parametrize("sales", ["12500", "10000"])  # net income exactly 0 / negative
def test_proxy_non_positive_income_is_an_invalid_denominator(make_record, sales):
    result = compute_indicators(variant(make_record, flow={"sales_pen": D(sales)})).debt_proxy
    assert result.status is M.INVALID_DENOMINATOR
    assert result.value is None


def test_proxy_function_accepts_a_plain_cash_flow(make_record):
    flow = make_record().monthly_cash_flow
    assert total_debt_to_annualized_net_business_income_proxy(D("90000"), flow).value == D("1.0000")


# --- compute_indicators: the whole record ---------------------------------------------------


def test_indicators_for_the_valid_record_match_independent_values(make_record):
    # cash flow 5500; installment 1894.90; existing 800; total 2694.90
    # 5500 / 2694.90 = 2.0409 ; 5500 / 1894.90 = 2.9025 (checked with exact fractions)
    result = compute_indicators(make_record())
    assert result.cash_flow.value == D("5500.00")
    assert result.proposed_installment.value == D("1894.90")
    assert result.existing_debt_service.value == D("800.00")
    assert result.total_debt_service.value == D("2694.90")
    assert result.total_coverage.value == D("2.0409")
    assert result.installment_coverage.value == D("2.9025")
    assert result.debt_proxy.value == D("0.1111")


def test_every_reported_value_is_a_decimal(make_record):
    result = compute_indicators(make_record())
    for name in type(result).model_fields:
        value = getattr(result, name).value
        assert isinstance(value, Decimal), name
        assert value.is_finite(), name


def test_indicator_codes_use_the_approved_names_only(make_record):
    result = compute_indicators(make_record())
    codes = {getattr(result, name).code for name in type(result).model_fields}
    assert codes == {
        "MONTHLY_AVAILABLE_CASH_FLOW",
        "PROPOSED_INSTALLMENT_M",
        "EXISTING_MONTHLY_DEBT_SERVICE",
        "TOTAL_MONTHLY_DEBT_SERVICE",
        "INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE",
        "PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT",
        "TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY",
    }
    assert not any("DSCR" in c or "CFADS" in c for c in codes)


def test_installment_coverage_warns_and_total_coverage_does_not(make_record):
    result = compute_indicators(make_record())
    assert WARNING_EXCLUDES_OTHER_DEBT in result.installment_coverage.warnings
    assert WARNING_EXCLUDES_OTHER_DEBT not in result.total_coverage.warnings


def test_the_installment_coverage_overstates_when_other_debt_exists(make_record):
    result = compute_indicators(make_record())
    assert result.installment_coverage.value > result.total_coverage.value


def test_the_two_coverages_coincide_when_there_is_no_other_debt(make_record):
    result = compute_indicators(variant(make_record, obligations=[]))
    assert result.total_coverage.value == result.installment_coverage.value


def test_unknown_existing_installment_blocks_the_total_coverage_only(make_record):
    record = variant(make_record, obligations=[obligation("A", "800"), obligation("X", None)])
    result = compute_indicators(record)
    assert result.existing_debt_service.status is M.NOT_COMPUTABLE
    assert result.total_debt_service.status is M.NOT_COMPUTABLE
    assert result.total_coverage.status is M.NOT_COMPUTABLE
    assert result.total_coverage.value is None
    assert any(r.startswith("UPSTREAM:") for r in result.total_coverage.reasons)
    assert result.installment_coverage.status is M.OK  # the alternative still works
    assert result.installment_coverage.value == D("2.9025")


def test_obligation_repaid_by_the_new_loan_does_not_count_through_the_record(make_record):
    record = variant(
        make_record, obligations=[obligation("A", "800"), obligation("B", "500", repaid=True)]
    )
    result = compute_indicators(record)
    assert result.existing_debt_service.value == D("800.00")
    assert result.total_coverage.value == D("2.0409")


def test_tea_zero_flows_through_the_indicators(make_record):
    result = compute_indicators(variant(make_record, loan={"tea": D("0")}))
    assert result.proposed_installment.value == D("1458.33")  # 35000 / 24
    assert result.total_debt_service.value == D("2258.33")


def test_missing_tea_invalidates_every_dependent_indicator(make_record):
    result = compute_indicators(variant(make_record, loan={"tea": None}))
    assert result.cash_flow.status is M.OK
    assert result.proposed_installment.status is M.INVALID_PARAMETERS
    for dependent in (
        result.total_debt_service,
        result.total_coverage,
        result.installment_coverage,
    ):
        assert dependent.status is M.INVALID_PARAMETERS
        assert dependent.value is None
    assert "TEA_MISSING" in result.installment_coverage.reasons


@pytest.mark.parametrize(
    "bad_loan",
    [
        {"tea": D("-0.1")},
        {"term_months": D("12.5")},
        {"term_months": D("0")},
        {"principal_pen": D("0")},
    ],
)
def test_invalid_loan_parameters_through_the_record(make_record, bad_loan):
    result = compute_indicators(variant(make_record, loan=bad_loan))
    assert result.proposed_installment.status is M.INVALID_PARAMETERS
    assert result.total_coverage.status is M.INVALID_PARAMETERS
    assert result.cash_flow.status is M.OK


def test_missing_principal_through_the_record(make_record):
    result = compute_indicators(variant(make_record, loan={"principal_pen": None}))
    assert result.proposed_installment.status is M.INVALID_PARAMETERS
    assert "PRINCIPAL_MISSING" in result.proposed_installment.reasons


def test_grace_period_flag_makes_the_installment_not_computable(make_record):
    record = variant(make_record, loan={"has_grace_or_irregular_schedule": True})
    result = compute_indicators(record)
    assert result.proposed_installment.status is M.NOT_COMPUTABLE
    assert result.total_coverage.status is M.NOT_COMPUTABLE
    assert result.installment_coverage.status is M.NOT_COMPUTABLE


def test_tea_sanity_range_is_forwarded_by_compute_indicators(make_record):
    record = variant(make_record, loan={"tea": D("2.5")})
    assert compute_indicators(record).proposed_installment.status is M.OK
    bounded = compute_indicators(record, tea_sanity_range=(D("0"), D("1")))
    assert bounded.proposed_installment.status is M.INVALID_PARAMETERS


@pytest.mark.parametrize("family_expenses", ["8500", "9000"])  # cash flow zero / negative
def test_non_positive_cash_flow_blocks_the_coverage_ratios(make_record, family_expenses):
    record = variant(make_record, flow={"family_expenses_pen": D(family_expenses)})
    result = compute_indicators(record)
    assert result.cash_flow.status is M.OK  # the amount itself is still reported
    assert result.total_coverage.status is M.NON_POSITIVE_CASH_FLOW
    assert result.installment_coverage.status is M.NON_POSITIVE_CASH_FLOW
    assert result.total_coverage.value is None
    assert result.installment_coverage.value is None
    assert result.debt_proxy.status is M.OK  # the proxy does not use family flows


def test_missing_cash_flow_component_propagates_with_its_name(make_record):
    result = compute_indicators(variant(make_record, flow={"taxes_pen": None}))
    assert result.cash_flow.status is M.INSUFFICIENT_DATA
    assert result.total_coverage.status is M.INSUFFICIENT_DATA
    assert result.installment_coverage.status is M.INSUFFICIENT_DATA
    assert "monthly_cash_flow.taxes_pen" in result.total_coverage.missing_fields
    assert result.proposed_installment.status is M.OK  # unrelated indicator is unaffected


def test_a_known_missing_component_outranks_an_unknown_installment(make_record):
    record = variant(make_record, flow={"taxes_pen": None}, obligations=[obligation("X", None)])
    result = compute_indicators(record)
    assert result.total_coverage.status is M.INSUFFICIENT_DATA


def test_a_zero_total_service_is_an_invalid_denominator_through_the_record(make_record):
    """A tiny principal rounds the installment to 0.00; with no other debt the service is 0."""
    record = variant(
        make_record,
        loan={"principal_pen": D("0.001"), "tea": D("0"), "term_months": D("12")},
        obligations=[],
    )
    result = compute_indicators(record)
    assert result.proposed_installment.value == D("0.00")
    assert result.total_coverage.status is M.INVALID_DENOMINATOR
    assert result.installment_coverage.status is M.INVALID_DENOMINATOR
    assert result.total_coverage.value is None


def test_spouse_flag_flows_from_the_cash_flow_into_the_indicators(make_record):
    spouse = obligation("S", "300", obligor="SPOUSE")
    base = [obligation("A", "800")]
    without = compute_indicators(
        variant(make_record, obligations=[*base, spouse], flow={"spouse_income_included": False})
    )
    with_spouse = compute_indicators(
        variant(make_record, obligations=[*base, spouse], flow={"spouse_income_included": True})
    )
    assert without.existing_debt_service.value == D("800.00")
    assert without.existing_debt_service.warnings == ("SPOUSE_OBLIGATION_EXCLUDED:S",)
    assert with_spouse.existing_debt_service.value == D("1100.00")
    assert with_spouse.total_debt_service.value == D("2994.90")  # 1100 + 1894.90
    assert with_spouse.total_coverage.value < without.total_coverage.value


# --- Internal policy checks -----------------------------------------------------------------


def test_internal_policy_checks_are_not_evaluated_and_marked_fictional(make_record):
    checks = internal_policy_checks(compute_indicators(make_record()))
    assert len(checks) == 3
    assert {c.status for c in checks} == {PolicyCheckStatus.NOT_EVALUATED}
    assert {c.reason for c in checks} == {"POLICY_THRESHOLDS_NOT_DEFINED"}
    assert {c.policy_mark for c in checks} == {POLICY_MARK}
    assert "FICTIONAL" in POLICY_MARK
    assert "Financiera Andina Demo" in POLICY_MARK
    assert {c.indicator_code for c in checks} == {
        INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE,
        PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT,
        TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"flow": {"sales_pen": D("900000")}},  # very strong coverage
        {"flow": {"family_expenses_pen": D("9000")}},  # negative cash flow
        {"loan": {"tea": None}},  # invalid parameters
        {"obligations": [obligation("X", None)]},  # unknown installment
        {"last_rcc_total": "9999999"},  # very high debt proxy
    ],
)
def test_policy_checks_never_pass_or_flag_whatever_the_indicators(make_record, overrides):
    checks = internal_policy_checks(compute_indicators(variant(make_record, **overrides)))
    assert len(checks) == 3
    assert {c.status for c in checks} == {PolicyCheckStatus.NOT_EVALUATED}
