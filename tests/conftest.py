"""Shared synthetic-record factory for the unit tests (synthetic data only)."""

from collections.abc import Callable
from typing import Any

import pytest

from financial_ai_copilot.domain.models import ApplicationRecord

RCC_PERIODS = ("2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12")


def rcc(totals: list[str | None], mortgages: list[str | None] | None = None) -> list[dict]:
    """Six RCC months from totals (and optional mortgage balances), as plain dicts."""
    mortgages = mortgages or [None] * 6
    return [
        {"period": p, "total_debt_pen": t, "mortgage_housing_debt_pen": m}
        for p, t, m in zip(RCC_PERIODS, totals, mortgages, strict=True)
    ]


def base_record() -> dict[str, Any]:
    """A valid, complete record: natural person, small sales, six RCC months below S/ 20 000,
    undisbursed application of S/ 35 000. Cash flow = 5 500, one existing installment of 800."""
    return {
        "application_id": "SYN-APP-0001",
        "currency": "PEN",
        "application_date": "2026-12-18",
        "borrower_kind": "NATURAL_PERSON",
        "credit_purpose": "BUSINESS_ACTIVITY",
        "is_project_finance": False,
        "annual_sales_pen": "1200000",
        "sales_source": "TAX_AUTHORITY_DECLARATION",
        "rcc_months": rcc(["10000"] * 6),
        "operation_status": "APPLICATION_NOT_DISBURSED",
        "proposed_loan": {"principal_pen": "35000", "tea": "0.30", "term_months": "24"},
        "monthly_cash_flow": {
            "reference_month": "2026-11",
            "sales_pen": "20000",
            "cost_of_sales_pen": "8000",
            "operating_expenses_pen": "4000",
            "taxes_pen": "500",
            "other_net_family_income_pen": "1000",
            "family_expenses_pen": "3000",
        },
        "existing_obligations": [
            {
                "obligation_id": "OBL-1",
                "obligor": "BORROWER",
                "monthly_installment_pen": "800",
                "source_reference": "SYN-DOC-0001",
            }
        ],
    }


@pytest.fixture
def make_record() -> Callable[..., ApplicationRecord]:
    """``make_record(**overrides)``: top-level keys of the base record are replaced."""

    def _make(**overrides: Any) -> ApplicationRecord:
        return ApplicationRecord.model_validate({**base_record(), **overrides})

    return _make
