"""Internal financial indicators (analytical criterion, category E).

None of these is a SBS metric or obligation, and none is called DSCR or CFADS. All arithmetic
uses ``Decimal``: amounts are rounded to 2 decimals and ratios to 4, ``ROUND_HALF_EVEN``.
Ratios are computed from the *reported* (already rounded) amounts, so every ratio can be
reproduced from the figures shown next to it.

Result statuses
---------------
``OK``                    value computed.
``INSUFFICIENT_DATA``     a required input component is missing (``missing_fields`` lists them).
``NOT_COMPUTABLE``        inputs exist but the method cannot produce a value (unknown existing
                          installments, grace or irregular schedule).
``INVALID_PARAMETERS``    the proposed-loan parameters are invalid (``reasons`` lists why).
``INVALID_DENOMINATOR``   the denominator is zero or negative.
``NON_POSITIVE_CASH_FLOW``  coverage ratio requested with a cash flow of zero or less.

``TEA = 0`` is valid (installment = P / n); ``TEA = None`` is missing and invalid. The two are
never conflated: no truthiness test is applied to the rate.

Pending decision: the TEA sanity range is configurable and has no default. Without it only the
sign of the TEA is checked.
"""

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import StrEnum

from financial_ai_copilot.domain.models import (
    ApplicationRecord,
    ExistingObligation,
    FrozenModel,
    MonthlyCashFlow,
    Obligor,
)

AMOUNT_QUANTUM = Decimal("0.01")
RATIO_QUANTUM = Decimal("0.0001")
MONTHS_PER_YEAR = 12
POLICY_MARK = "FICTIONAL — Financiera Andina Demo"

_CONTEXT = Context(prec=50, rounding=ROUND_HALF_EVEN)

MONTHLY_AVAILABLE_CASH_FLOW = "MONTHLY_AVAILABLE_CASH_FLOW"
PROPOSED_INSTALLMENT_M = "PROPOSED_INSTALLMENT_M"
EXISTING_MONTHLY_DEBT_SERVICE = "EXISTING_MONTHLY_DEBT_SERVICE"
TOTAL_MONTHLY_DEBT_SERVICE = "TOTAL_MONTHLY_DEBT_SERVICE"
INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE = "INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE"
PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT = "PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT"
TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY = (
    "TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY"
)

WARNING_EXCLUDES_OTHER_DEBT = "EXCLUDES_OTHER_DEBT_OVERSTATES_CAPACITY"
WARNING_ANNUALIZATION = "ANNUALIZED_BY_X12_ASSUMPTION_SEASONALITY_NOT_MODELLED"
WARNING_INTERNAL_PROXY = "INTERNAL_APPROXIMATION_NOT_A_REGULATORY_RATIO"


class MetricStatus(StrEnum):
    OK = "OK"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    NOT_COMPUTABLE = "NOT_COMPUTABLE"
    INVALID_PARAMETERS = "INVALID_PARAMETERS"
    INVALID_DENOMINATOR = "INVALID_DENOMINATOR"
    NON_POSITIVE_CASH_FLOW = "NON_POSITIVE_CASH_FLOW"


class MetricResult(FrozenModel):
    code: str
    status: MetricStatus
    value: Decimal | None = None
    reasons: tuple[str, ...] = ()
    missing_fields: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class PolicyCheckStatus(StrEnum):
    PASS = "PASS"
    FLAG = "FLAG"
    NOT_EVALUATED = "NOT_EVALUATED"


class InternalPolicyCheck(FrozenModel):
    indicator_code: str
    status: PolicyCheckStatus
    reason: str
    policy_mark: str = POLICY_MARK


class IndicatorsResult(FrozenModel):
    cash_flow: MetricResult
    proposed_installment: MetricResult
    existing_debt_service: MetricResult
    total_debt_service: MetricResult
    total_coverage: MetricResult
    installment_coverage: MetricResult
    debt_proxy: MetricResult


def quantize_amount(value: Decimal) -> Decimal:
    with localcontext(_CONTEXT):
        return value.quantize(AMOUNT_QUANTUM, rounding=ROUND_HALF_EVEN)


def quantize_ratio(value: Decimal) -> Decimal:
    with localcontext(_CONTEXT):
        return value.quantize(RATIO_QUANTUM, rounding=ROUND_HALF_EVEN)


def _ok(code: str, value: Decimal, warnings: tuple[str, ...] = ()) -> MetricResult:
    return MetricResult(code=code, status=MetricStatus.OK, value=value, warnings=warnings)


def _fail(
    code: str,
    status: MetricStatus,
    reasons: list[str] | tuple[str, ...] = (),
    missing: list[str] | tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
) -> MetricResult:
    return MetricResult(
        code=code,
        status=status,
        reasons=tuple(reasons),
        missing_fields=tuple(missing),
        warnings=warnings,
    )


_BLOCKING_PRIORITY = (
    MetricStatus.INVALID_PARAMETERS,
    MetricStatus.INSUFFICIENT_DATA,
    MetricStatus.NOT_COMPUTABLE,
)


def _blocked(
    code: str, upstreams: tuple[MetricResult, ...], warnings: tuple[str, ...] = ()
) -> MetricResult | None:
    """Propagate the most severe failure of the inputs, or ``None`` if every input is ``OK``."""
    blockers = [u for u in upstreams if u.status is not MetricStatus.OK]
    if not blockers:
        return None
    statuses = {u.status for u in blockers}
    status = next((s for s in _BLOCKING_PRIORITY if s in statuses), MetricStatus.NOT_COMPUTABLE)
    reasons: list[str] = []
    missing: list[str] = []
    for blocker in blockers:
        reasons.append(f"UPSTREAM:{blocker.code}:{blocker.status.value}")
        reasons.extend(r for r in blocker.reasons if r not in reasons)
        missing.extend(m for m in blocker.missing_fields if m not in missing)
    return _fail(code, status, reasons, missing, warnings)


def monthly_available_cash_flow(cash_flow: MonthlyCashFlow) -> MetricResult:
    """Sales - cost of sales - operating expenses - taxes + other net family income - family
    expenses, for one representative month. Zero or negative values are reported as they are."""
    components = {
        "sales_pen": (cash_flow.sales_pen, 1),
        "cost_of_sales_pen": (cash_flow.cost_of_sales_pen, -1),
        "operating_expenses_pen": (cash_flow.operating_expenses_pen, -1),
        "taxes_pen": (cash_flow.taxes_pen, -1),
        "other_net_family_income_pen": (cash_flow.other_net_family_income_pen, 1),
        "family_expenses_pen": (cash_flow.family_expenses_pen, -1),
    }
    missing = [f"monthly_cash_flow.{name}" for name, (v, _) in components.items() if v is None]
    if missing:
        return _fail(
            MONTHLY_AVAILABLE_CASH_FLOW,
            MetricStatus.INSUFFICIENT_DATA,
            ["MISSING_CASH_FLOW_COMPONENTS"],
            missing,
        )
    with localcontext(_CONTEXT):
        total = sum((v * sign for v, sign in components.values() if v is not None), Decimal(0))
    return _ok(MONTHLY_AVAILABLE_CASH_FLOW, quantize_amount(total))


def french_installment(
    principal: Decimal | None,
    tea: Decimal | None,
    term_months: Decimal | int | None,
    *,
    regular_schedule: bool = True,
    tea_sanity_range: tuple[Decimal, Decimal] | None = None,
) -> MetricResult:
    """Monthly French installment.

    ``TEA > 0``: ``P*i / (1 - (1+i)**-n)`` with ``i = (1+TEA)**(1/12) - 1``.
    ``TEA = 0``: ``P / n``.
    Invalid parameters give ``INVALID_PARAMETERS`` (all reasons are listed) and nothing is
    computed. A grace period or irregular schedule gives ``NOT_COMPUTABLE``.
    ``tea_sanity_range`` is an inclusive ``(min, max)`` and is only checked when provided.
    """
    code = PROPOSED_INSTALLMENT_M
    term = Decimal(term_months) if isinstance(term_months, int) else term_months
    reasons: list[str] = []

    if principal is None:
        reasons.append("PRINCIPAL_MISSING")
    elif not principal.is_finite() or principal <= 0:
        reasons.append("PRINCIPAL_NOT_POSITIVE")

    if tea is None:
        reasons.append("TEA_MISSING")
    elif not tea.is_finite():
        reasons.append("TEA_NOT_FINITE")
    elif tea < 0:
        reasons.append("TEA_NEGATIVE")
    elif tea_sanity_range is not None and not tea_sanity_range[0] <= tea <= tea_sanity_range[1]:
        reasons.append("TEA_OUT_OF_SANITY_RANGE")

    if term is None:
        reasons.append("TERM_MISSING")
    elif not term.is_finite() or term != term.to_integral_value():
        reasons.append("TERM_NOT_INTEGER")
    elif term <= 0:
        reasons.append("TERM_NOT_POSITIVE")

    if reasons:
        return _fail(code, MetricStatus.INVALID_PARAMETERS, reasons)
    if not regular_schedule:
        return _fail(code, MetricStatus.NOT_COMPUTABLE, ["GRACE_PERIOD_OR_IRREGULAR_SCHEDULE"])

    assert principal is not None and tea is not None and term is not None  # narrowed above
    n = int(term)
    with localcontext(_CONTEXT):
        if tea == 0:
            raw = principal / Decimal(n)
        else:
            monthly_rate = ((1 + tea).ln() / MONTHS_PER_YEAR).exp() - 1
            denominator = 1 - (1 + monthly_rate) ** (-n)
            if denominator == 0:
                return _fail(code, MetricStatus.NOT_COMPUTABLE, ["NUMERICALLY_DEGENERATE_RATE"])
            raw = principal * monthly_rate / denominator
    return _ok(code, quantize_amount(raw))


def existing_monthly_debt_service(
    obligations: tuple[ExistingObligation, ...], *, spouse_income_included: bool
) -> MetricResult:
    """Sum of the monthly installments of the existing obligations.

    Excluded: obligations the new loan will repay, and the spouse's obligations unless the
    spouse's income is part of the family flow. If an included installment is unknown the
    result is ``NOT_COMPUTABLE`` (the RCC only carries balances, never installments).
    """
    included: list[ExistingObligation] = []
    excluded_spouse: list[str] = []
    for obligation in obligations:
        if obligation.to_be_repaid_by_new_loan:
            continue
        if obligation.obligor is Obligor.SPOUSE and not spouse_income_included:
            excluded_spouse.append(obligation.obligation_id)
            continue
        included.append(obligation)
    warnings = tuple(f"SPOUSE_OBLIGATION_EXCLUDED:{oid}" for oid in excluded_spouse)

    unknown = [o.obligation_id for o in included if o.monthly_installment_pen is None]
    if unknown:
        return _fail(
            EXISTING_MONTHLY_DEBT_SERVICE,
            MetricStatus.NOT_COMPUTABLE,
            [f"UNKNOWN_INSTALLMENT:{oid}" for oid in unknown],
            warnings=warnings,
        )
    with localcontext(_CONTEXT):
        total = sum((o.monthly_installment_pen or Decimal(0) for o in included), Decimal(0))
    return _ok(EXISTING_MONTHLY_DEBT_SERVICE, quantize_amount(total), warnings)


def total_monthly_debt_service(existing: MetricResult, proposed: MetricResult) -> MetricResult:
    """Existing debt service plus the proposed installment (denominator of the total coverage)."""
    blocked = _blocked(TOTAL_MONTHLY_DEBT_SERVICE, (existing, proposed), existing.warnings)
    if blocked is not None:
        return blocked
    assert existing.value is not None and proposed.value is not None
    return _ok(
        TOTAL_MONTHLY_DEBT_SERVICE,
        quantize_amount(existing.value + proposed.value),
        existing.warnings,
    )


def _coverage(
    code: str,
    cash_flow: MetricResult,
    denominator: MetricResult,
    warnings: tuple[str, ...] = (),
) -> MetricResult:
    blocked = _blocked(code, (cash_flow, denominator), warnings)
    if blocked is not None:
        return blocked
    assert cash_flow.value is not None and denominator.value is not None
    if denominator.value <= 0:
        return _fail(
            code, MetricStatus.INVALID_DENOMINATOR, ["DENOMINATOR_NOT_POSITIVE"], warnings=warnings
        )
    if cash_flow.value <= 0:
        return _fail(
            code, MetricStatus.NON_POSITIVE_CASH_FLOW, ["CASH_FLOW_NOT_POSITIVE"], warnings=warnings
        )
    with localcontext(_CONTEXT):
        ratio = cash_flow.value / denominator.value
    return _ok(code, quantize_ratio(ratio), warnings)


def internal_total_debt_service_coverage(
    cash_flow: MetricResult, total_service: MetricResult
) -> MetricResult:
    """Available cash flow over (existing debt service + proposed installment)."""
    return _coverage(INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE, cash_flow, total_service)


def proposed_installment_coverage_excl_other_debt(
    cash_flow: MetricResult, proposed: MetricResult
) -> MetricResult:
    """Available cash flow over the proposed installment only. Ignores other debt, so it
    overstates the capacity: it always carries a warning."""
    return _coverage(
        PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT,
        cash_flow,
        proposed,
        (WARNING_EXCLUDES_OTHER_DEBT,),
    )


def total_debt_to_annualized_net_business_income_proxy(
    last_rcc_total_debt: Decimal | None, cash_flow: MonthlyCashFlow
) -> MetricResult:
    """Last RCC total debt over (monthly net business income x 12).

    Net business income = sales - cost of sales - operating expenses - taxes (no family items).
    ``last_rcc_total_debt`` is the total as reported by the RCC. This is an internal
    approximation with explicit assumptions, not a regulatory formula.
    """
    code = TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY
    warnings = (WARNING_ANNUALIZATION, WARNING_INTERNAL_PROXY)
    inputs = {
        "rcc_months[last].total_debt_pen": last_rcc_total_debt,
        "monthly_cash_flow.sales_pen": cash_flow.sales_pen,
        "monthly_cash_flow.cost_of_sales_pen": cash_flow.cost_of_sales_pen,
        "monthly_cash_flow.operating_expenses_pen": cash_flow.operating_expenses_pen,
        "monthly_cash_flow.taxes_pen": cash_flow.taxes_pen,
    }
    missing = [name for name, value in inputs.items() if value is None]
    if missing:
        return _fail(code, MetricStatus.INSUFFICIENT_DATA, ["MISSING_INPUTS"], missing, warnings)
    assert last_rcc_total_debt is not None
    assert cash_flow.sales_pen is not None and cash_flow.cost_of_sales_pen is not None
    assert cash_flow.operating_expenses_pen is not None and cash_flow.taxes_pen is not None
    with localcontext(_CONTEXT):
        monthly_net = quantize_amount(
            cash_flow.sales_pen
            - cash_flow.cost_of_sales_pen
            - cash_flow.operating_expenses_pen
            - cash_flow.taxes_pen
        )
        annual_net = monthly_net * MONTHS_PER_YEAR
        if annual_net <= 0:
            return _fail(
                code,
                MetricStatus.INVALID_DENOMINATOR,
                ["ANNUALIZED_NET_BUSINESS_INCOME_NOT_POSITIVE"],
                warnings=warnings,
            )
        ratio = last_rcc_total_debt / annual_net
    return _ok(code, quantize_ratio(ratio), warnings)


def compute_indicators(
    record: ApplicationRecord, *, tea_sanity_range: tuple[Decimal, Decimal] | None = None
) -> IndicatorsResult:
    """All indicators of one application record."""
    loan = record.proposed_loan
    cash_flow_inputs = record.monthly_cash_flow
    cash_flow = monthly_available_cash_flow(cash_flow_inputs)
    proposed = french_installment(
        loan.principal_pen,
        loan.tea,
        loan.term_months,
        regular_schedule=not loan.has_grace_or_irregular_schedule,
        tea_sanity_range=tea_sanity_range,
    )
    existing = existing_monthly_debt_service(
        record.existing_obligations, spouse_income_included=cash_flow_inputs.spouse_income_included
    )
    total_service = total_monthly_debt_service(existing, proposed)
    return IndicatorsResult(
        cash_flow=cash_flow,
        proposed_installment=proposed,
        existing_debt_service=existing,
        total_debt_service=total_service,
        total_coverage=internal_total_debt_service_coverage(cash_flow, total_service),
        installment_coverage=proposed_installment_coverage_excl_other_debt(cash_flow, proposed),
        debt_proxy=total_debt_to_annualized_net_business_income_proxy(
            record.rcc_months[-1].total_debt_pen, cash_flow_inputs
        ),
    )


def internal_policy_checks(indicators: IndicatorsResult) -> tuple[InternalPolicyCheck, ...]:
    """Internal (fictional) policy checks. No policy threshold is approved yet, so every check
    is ``NOT_EVALUATED``. Internal policy never alters the regulatory typification."""
    return tuple(
        InternalPolicyCheck(
            indicator_code=metric.code,
            status=PolicyCheckStatus.NOT_EVALUATED,
            reason="POLICY_THRESHOLDS_NOT_DEFINED",
        )
        for metric in (
            indicators.total_coverage,
            indicators.installment_coverage,
            indicators.debt_proxy,
        )
    )
