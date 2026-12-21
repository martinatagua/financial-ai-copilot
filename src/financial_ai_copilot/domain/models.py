"""Synthetic application record contract (``ApplicationRecord``).

Conventions
-----------
* Amounts are ``Decimal`` in PEN and never negative. ``None`` means *unknown or missing*; it is
  never silently read as zero.
* The model validates types, amount signs and cross-field consistency. Business rules about the
  proposed loan (principal > 0, integer term, TEA >= 0 ...) are NOT enforced here: dirty values
  must reach ``metrics.french_installment`` so they surface as ``INVALID_PARAMETERS`` instead of
  crashing the loader. For that reason the proposed principal, TEA and term are finite decimals
  of any sign, not non-negative amounts.
* ``TEA`` is a decimal fraction (``0.28`` = 28 %). ``TEA = 0`` is a valid value; ``TEA = None``
  is a missing one. They are different things.
* Only synthetic data (``SYN-APP-NNNN``). Currency is PEN only.
"""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

APPLICATION_ID_PATTERN = r"^SYN-APP-\d{4}$"
PERIOD_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"
RCC_MONTHS_REQUIRED = 6

FiniteDecimal = Annotated[Decimal, Field(allow_inf_nan=False)]
"""Finite decimal of any sign. Its validity is judged by the metric that uses it."""

Amount = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
"""Non-negative, finite monetary amount in PEN."""


class FrozenModel(BaseModel):
    """Base for every contract: immutable and strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class BorrowerKind(StrEnum):
    NATURAL_PERSON = "NATURAL_PERSON"
    LEGAL_PERSON = "LEGAL_PERSON"
    ENTE_JURIDICO = "ENTE_JURIDICO"


class CreditPurpose(StrEnum):
    BUSINESS_ACTIVITY = "BUSINESS_ACTIVITY"
    OTHER = "OTHER"


class SalesSource(StrEnum):
    TAX_AUTHORITY_DECLARATION = "TAX_AUTHORITY_DECLARATION"
    FINANCIAL_STATEMENTS = "FINANCIAL_STATEMENTS"
    FIELD_ESTIMATE = "FIELD_ESTIMATE"


class OperationStatus(StrEnum):
    APPLICATION_NOT_DISBURSED = "APPLICATION_NOT_DISBURSED"
    DISBURSED = "DISBURSED"


class Obligor(StrEnum):
    BORROWER = "BORROWER"
    SPOUSE = "SPOUSE"


def period_index(period: str) -> int:
    """Month ordinal of a ``YYYY-MM`` period, for ordering and adjacency checks."""
    year, month = period.split("-")
    return int(year) * 12 + int(month) - 1


class RccMonth(FrozenModel):
    """One RCC month. ``total_debt_pen = None`` means the month is unknown.

    ``total_debt_pen`` INCLUDES the housing mortgage balance, as reported. For natural persons
    the regulatory debt excludes that balance when its amount is known
    (``mortgage_housing_debt_pen``); the subtraction is done by the typification, not here.
    ``mortgage_housing_debt_pen = None`` means unknown or not applicable.

    No rule about the age or lag of the RCC periods is modelled.
    """

    period: str = Field(pattern=PERIOD_PATTERN)
    total_debt_pen: Amount | None
    mortgage_housing_debt_pen: Amount | None = None

    @model_validator(mode="after")
    def _mortgage_not_above_total(self) -> Self:
        if (
            self.total_debt_pen is not None
            and self.mortgage_housing_debt_pen is not None
            and self.mortgage_housing_debt_pen > self.total_debt_pen
        ):
            raise ValueError(f"RCC {self.period}: mortgage debt exceeds total debt")
        return self


class MonthlyCashFlow(FrozenModel):
    """Components of one representative month. ``None`` = missing component.

    Available cash flow = sales - cost of sales - operating expenses - taxes
    + other net family income - family expenses.

    ``spouse_income_included`` states whether the spouse's income is part of the family flow.
    Obligations of the spouse enter the existing debt service ONLY when it is ``True``; the
    metrics apply that rule, the model only records the facts.
    """

    reference_month: str = Field(pattern=PERIOD_PATTERN)
    sales_pen: Amount | None = None
    cost_of_sales_pen: Amount | None = None
    operating_expenses_pen: Amount | None = None  # excludes financial interest and amortization
    taxes_pen: Amount | None = None
    other_net_family_income_pen: Amount | None = None
    family_expenses_pen: Amount | None = None
    spouse_income_included: bool = False


class ExistingObligation(FrozenModel):
    """Current obligation.

    ``monthly_installment_pen = None`` means the installment is unknown. A known installment must
    say where it comes from (``source_reference``), because the RCC only carries balances.
    ``to_be_repaid_by_new_loan`` obligations are excluded from the existing debt service.
    """

    obligation_id: str = Field(min_length=1)
    obligor: Obligor
    monthly_installment_pen: Amount | None
    source_reference: str | None = Field(default=None, min_length=1)
    to_be_repaid_by_new_loan: bool = False

    @model_validator(mode="after")
    def _known_installment_has_source(self) -> Self:
        if self.monthly_installment_pen is not None and self.source_reference is None:
            raise ValueError(f"{self.obligation_id}: a known installment requires source_reference")
        return self


class ProposedLoan(FrozenModel):
    """Proposed loan terms, as raw values of any sign.

    ``term_months`` is a ``Decimal`` on purpose, so a non-integer term in dirty data reaches the
    installment function and is reported as ``INVALID_PARAMETERS``. The same holds for a null,
    zero or negative principal and for a negative or null TEA.
    """

    principal_pen: FiniteDecimal | None
    tea: FiniteDecimal | None
    term_months: FiniteDecimal | None
    has_grace_or_irregular_schedule: bool = False


class ApplicationRecord(FrozenModel):
    application_id: str = Field(pattern=APPLICATION_ID_PATTERN)
    currency: Literal["PEN"]
    application_date: date

    # Typification inputs (``None`` = missing field). Annual sales and their source are
    # independent: a known amount is usable even if its source is unknown.
    borrower_kind: BorrowerKind | None
    credit_purpose: CreditPurpose | None
    is_project_finance: bool | None
    annual_sales_pen: Amount | None
    sales_source: SalesSource | None
    rcc_months: Annotated[
        tuple[RccMonth, ...], Field(min_length=RCC_MONTHS_REQUIRED, max_length=RCC_MONTHS_REQUIRED)
    ]
    operation_status: OperationStatus | None
    disbursed_amount_pen: Amount | None = None

    # Indicator inputs.
    proposed_loan: ProposedLoan
    monthly_cash_flow: MonthlyCashFlow
    existing_obligations: tuple[ExistingObligation, ...]

    @property
    def application_period(self) -> str:
        return f"{self.application_date.year:04d}-{self.application_date.month:02d}"

    @model_validator(mode="after")
    def _temporal_consistency(self) -> Self:
        """Six consecutive RCC months; nothing dated after the application month."""
        indexes = [period_index(m.period) for m in self.rcc_months]
        if any(b - a != 1 for a, b in pairwise(indexes)):
            raise ValueError("rcc_months must be six consecutive months in ascending order")
        app_index = period_index(self.application_period)
        if indexes[-1] > app_index:
            raise ValueError("last RCC period is later than the application month")
        if period_index(self.monthly_cash_flow.reference_month) > app_index:
            raise ValueError("cash flow reference_month is later than the application month")
        return self

    @model_validator(mode="after")
    def _field_consistency(self) -> Self:
        if self.borrower_kind not in (None, BorrowerKind.NATURAL_PERSON) and any(
            m.mortgage_housing_debt_pen is not None for m in self.rcc_months
        ):
            raise ValueError("housing mortgage debt applies to natural persons only")
        if self.operation_status is OperationStatus.DISBURSED:
            if self.disbursed_amount_pen is None or self.disbursed_amount_pen <= 0:
                raise ValueError("a DISBURSED operation requires a positive disbursed_amount_pen")
        elif self.disbursed_amount_pen is not None:
            raise ValueError("disbursed_amount_pen is only allowed for a DISBURSED operation")
        ids = [o.obligation_id for o in self.existing_obligations]
        if len(set(ids)) != len(ids):
            raise ValueError("obligation_id values must be unique")
        return self
