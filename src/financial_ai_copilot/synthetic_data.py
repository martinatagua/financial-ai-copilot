"""Reproducible synthetic application records for the demonstration.

All data is invented (fictional entity, synthetic IDs, PEN only) and goes through the
``ApplicationRecord`` validations. The records cover:

* ``SYN-APP-0001``: natural person whose RCC debt is above S/ 20 000 after excluding the known
  housing mortgage (confirmed small-business credit); one obligation repaid by the new loan.
* ``SYN-APP-0002``: six RCC months not above S/ 20 000 and an undisbursed request of S/ 35 000
  (conditional); one spouse obligation excluded because the spouse income is not included.
* ``SYN-APP-0003``: legal person with unknown RCC months, sales from a field estimate and an
  existing obligation with an unknown installment.
* ``SYN-APP-0004``: assigned to another analyst (access must be denied to the demo analyst).
"""

from financial_ai_copilot.domain.models import ApplicationRecord
from financial_ai_copilot.repository import InMemoryApplicationRepository

DEMO_ANALYST_ID = "ANL-DEMO-001"
OTHER_ANALYST_ID = "ANL-DEMO-002"

_RCC_PERIODS = ("2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11")


def _rcc(totals: list[str | None], mortgages: list[str | None] | None = None) -> list[dict]:
    mortgages = mortgages or [None] * len(_RCC_PERIODS)
    return [
        {"period": p, "total_debt_pen": t, "mortgage_housing_debt_pen": m}
        for p, t, m in zip(_RCC_PERIODS, totals, mortgages, strict=True)
    ]


def _cash_flow(**amounts: str | bool) -> dict:
    return {"reference_month": "2026-11", **amounts}


_RECORDS: tuple[tuple[dict, str], ...] = (
    (
        {
            "application_id": "SYN-APP-0001",
            "currency": "PEN",
            "application_date": "2026-12-15",
            "borrower_kind": "NATURAL_PERSON",
            "credit_purpose": "BUSINESS_ACTIVITY",
            "is_project_finance": False,
            "annual_sales_pen": "1850000",
            "sales_source": "TAX_AUTHORITY_DECLARATION",
            "rcc_months": _rcc(
                ["46000", "47500", "48200", "47000", "48800", "48000"],
                ["20000", "19800", "19600", "19400", "19200", "19000"],
            ),
            "operation_status": "APPLICATION_NOT_DISBURSED",
            "proposed_loan": {"principal_pen": "60000", "tea": "0.28", "term_months": "24"},
            "monthly_cash_flow": _cash_flow(
                sales_pen="150000",
                cost_of_sales_pen="96000",
                operating_expenses_pen="28000",
                taxes_pen="3500",
                other_net_family_income_pen="2500",
                family_expenses_pen="6000",
            ),
            "existing_obligations": [
                {
                    "obligation_id": "OBL-0001-01",
                    "obligor": "BORROWER",
                    "monthly_installment_pen": "2400",
                    "source_reference": "SYN-DOC-0001-01",
                },
                {
                    "obligation_id": "OBL-0001-02",
                    "obligor": "BORROWER",
                    "monthly_installment_pen": "1500",
                    "source_reference": "SYN-DOC-0001-02",
                    "to_be_repaid_by_new_loan": True,
                },
            ],
        },
        DEMO_ANALYST_ID,
    ),
    (
        {
            "application_id": "SYN-APP-0002",
            "currency": "PEN",
            "application_date": "2026-12-15",
            "borrower_kind": "NATURAL_PERSON",
            "credit_purpose": "BUSINESS_ACTIVITY",
            "is_project_finance": False,
            "annual_sales_pen": "1200000",
            "sales_source": "TAX_AUTHORITY_DECLARATION",
            "rcc_months": _rcc(["10000"] * 6),
            "operation_status": "APPLICATION_NOT_DISBURSED",
            "proposed_loan": {"principal_pen": "35000", "tea": "0.30", "term_months": "24"},
            "monthly_cash_flow": _cash_flow(
                sales_pen="20000",
                cost_of_sales_pen="8000",
                operating_expenses_pen="4000",
                taxes_pen="500",
                other_net_family_income_pen="1000",
                family_expenses_pen="3000",
                spouse_income_included=False,
            ),
            "existing_obligations": [
                {
                    "obligation_id": "OBL-0002-01",
                    "obligor": "BORROWER",
                    "monthly_installment_pen": "800",
                    "source_reference": "SYN-DOC-0002-01",
                },
                {
                    "obligation_id": "OBL-0002-02",
                    "obligor": "SPOUSE",
                    "monthly_installment_pen": "300",
                    "source_reference": "SYN-DOC-0002-02",
                },
            ],
        },
        DEMO_ANALYST_ID,
    ),
    (
        {
            "application_id": "SYN-APP-0003",
            "currency": "PEN",
            "application_date": "2026-12-15",
            "borrower_kind": "LEGAL_PERSON",
            "credit_purpose": "BUSINESS_ACTIVITY",
            "is_project_finance": False,
            "annual_sales_pen": "3400000",
            "sales_source": "FIELD_ESTIMATE",
            "rcc_months": _rcc([None, "26000", "27000", None, "25500", "26500"]),
            "operation_status": "APPLICATION_NOT_DISBURSED",
            "proposed_loan": {"principal_pen": "90000", "tea": "0.22", "term_months": "36"},
            "monthly_cash_flow": _cash_flow(
                sales_pen="280000",
                cost_of_sales_pen="190000",
                operating_expenses_pen="52000",
                taxes_pen="7000",
                other_net_family_income_pen="0",
                family_expenses_pen="0",
            ),
            "existing_obligations": [
                {
                    "obligation_id": "OBL-0003-01",
                    "obligor": "BORROWER",
                    "monthly_installment_pen": "3000",
                    "source_reference": "SYN-DOC-0003-01",
                },
                {
                    "obligation_id": "OBL-0003-02",
                    "obligor": "BORROWER",
                    "monthly_installment_pen": None,
                },
            ],
        },
        DEMO_ANALYST_ID,
    ),
    (
        {
            "application_id": "SYN-APP-0004",
            "currency": "PEN",
            "application_date": "2026-12-15",
            "borrower_kind": "NATURAL_PERSON",
            "credit_purpose": "BUSINESS_ACTIVITY",
            "is_project_finance": False,
            "annual_sales_pen": "600000",
            "sales_source": "TAX_AUTHORITY_DECLARATION",
            "rcc_months": _rcc(["9000"] * 6),
            "operation_status": "DISBURSED",
            "disbursed_amount_pen": "25000",
            "proposed_loan": {"principal_pen": "25000", "tea": "0.35", "term_months": "12"},
            "monthly_cash_flow": _cash_flow(
                sales_pen="50000",
                cost_of_sales_pen="30000",
                operating_expenses_pen="9000",
                taxes_pen="800",
                other_net_family_income_pen="0",
                family_expenses_pen="4000",
            ),
            "existing_obligations": [],
        },
        OTHER_ANALYST_ID,
    ),
)


def demo_assignments() -> tuple[tuple[ApplicationRecord, str], ...]:
    """Validated records with the analyst each one is assigned to (new objects on every call)."""
    return tuple((ApplicationRecord.model_validate(raw), analyst) for raw, analyst in _RECORDS)


def build_demo_repository() -> InMemoryApplicationRepository:
    return InMemoryApplicationRepository(demo_assignments())
