"""Demonstration typification of the credit as a small-business credit.

This is a *classification of the credit for the demonstration*. It is NOT an internal admission
decision, it is NOT a statement that a real regulation applies, and it never approves or rejects
anything. Internal fictional policy lives elsewhere.

The thresholds are demonstration values of a fictitious entity, documented by the synthetic
provisions ``PRV-SYN-TYP-01`` and ``PRV-SYN-TYP-02`` of the synthetic corpus: annual sales not
above S/ 5 000 000 and debt (or new credit) above S/ 20 000. They are not an approved policy of
any financial entity, they are not official thresholds of any regulator and they have not been
validated against any real regulation. A single external bibliographic reference is listed,
as metadata only, in ``docs/REAL_REFERENCES_METADATA.md``. No other threshold is introduced here.

Rules are applied in this exact order:

1. A required non-RCC field is missing -> ``INSUFFICIENT_DATA``.
2. Purpose is not a business activity -> ``NOT_SMALL_BUSINESS``.
3. *Ente juridico* or project finance -> ``NOT_SMALL_BUSINESS``.
4. Annual sales above S/ 5 000 000 -> ``NOT_SMALL_BUSINESS`` (never labelled "medium").
5. Some RCC month is ``KNOWN_ABOVE`` -> ``SMALL_BUSINESS_CONFIRMED`` (even with unknown months).
6. Six months ``KNOWN_NOT_ABOVE`` -> the new credit decides.
7. Unknown months and none ``KNOWN_ABOVE`` -> a verified disbursement above S/ 20 000 confirms
   by itself; otherwise ``INSUFFICIENT_DATA``. An undisbursed application never does.
8. ``FIELD_ESTIMATE`` sales add the ``human_review_required`` warning to any outcome.

Zero-debt RCC months are ``KNOWN_NOT_ABOVE`` and cannot change any outcome, so they need no
special handling.
"""

from decimal import Decimal
from enum import StrEnum

from financial_ai_copilot.domain.models import (
    ApplicationRecord,
    BorrowerKind,
    CreditPurpose,
    FrozenModel,
    OperationStatus,
    RccMonth,
    SalesSource,
)

# FICTIONAL — Financiera Andina Demo. Demonstration parameters: not an approved policy of any real
# entity and not official regulator thresholds.
SMALL_BUSINESS_MAX_ANNUAL_SALES_PEN = Decimal("5000000")
RCC_DEBT_THRESHOLD_PEN = Decimal("20000")
NEW_CREDIT_THRESHOLD_PEN = Decimal("20000")

# Synthetic provisions that document the demonstration criteria (not real regulatory identifiers).
PROVISION_TYPE_HEADER = "PRV-SYN-TYP-01"
PROVISION_SMALL_BUSINESS = "PRV-SYN-TYP-02"
TYPIFICATION_PROVISIONS = (PROVISION_TYPE_HEADER, PROVISION_SMALL_BUSINESS)

HUMAN_REVIEW_REQUIRED = "human_review_required"


class RccEvidence(StrEnum):
    KNOWN_ABOVE = "KNOWN_ABOVE"
    KNOWN_NOT_ABOVE = "KNOWN_NOT_ABOVE"
    UNKNOWN = "UNKNOWN"


class TypificationStatus(StrEnum):
    SMALL_BUSINESS_CONFIRMED = "SMALL_BUSINESS_CONFIRMED"
    CONDITIONAL_PENDING_DISBURSEMENT = "CONDITIONAL_PENDING_DISBURSEMENT"
    NOT_SMALL_BUSINESS = "NOT_SMALL_BUSINESS"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class CriterionResult(FrozenModel):
    criterion: str
    observed: str | None
    evidence_state: RccEvidence | None = None
    threshold: Decimal | None = None
    met: bool | None
    provision_id: str


class TypificationResult(FrozenModel):
    status: TypificationStatus
    criteria: tuple[CriterionResult, ...]
    reasons: tuple[str, ...]
    missing_fields: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def classify_rcc_month(
    month: RccMonth, borrower_kind: BorrowerKind
) -> tuple[RccEvidence, Decimal | None]:
    """Three-state evidence for one RCC month, plus the regulatory debt observed (if any).

    For natural persons the housing mortgage is excluded from the debt when it is known. When it
    is unknown, the regulatory debt can only be bounded: it lies between 0 and the total, so a
    total above the threshold cannot be resolved (``UNKNOWN``), while a total at or below it
    already proves "not above" without needing the mortgage.
    """
    total = month.total_debt_pen
    if total is None:
        return RccEvidence.UNKNOWN, None
    if borrower_kind is BorrowerKind.NATURAL_PERSON:
        mortgage = month.mortgage_housing_debt_pen
        if mortgage is not None:
            regulatory_debt = total - mortgage
            above = regulatory_debt > RCC_DEBT_THRESHOLD_PEN
            return (RccEvidence.KNOWN_ABOVE if above else RccEvidence.KNOWN_NOT_ABOVE), (
                regulatory_debt
            )
        if total <= RCC_DEBT_THRESHOLD_PEN:
            return RccEvidence.KNOWN_NOT_ABOVE, total
        return RccEvidence.UNKNOWN, None
    above = total > RCC_DEBT_THRESHOLD_PEN
    return (RccEvidence.KNOWN_ABOVE if above else RccEvidence.KNOWN_NOT_ABOVE), total


def typify(record: ApplicationRecord) -> TypificationResult:
    """Classify the credit following the ordered rules of the module docstring."""
    criteria: list[CriterionResult] = []
    warnings = (HUMAN_REVIEW_REQUIRED,) if record.sales_source is SalesSource.FIELD_ESTIMATE else ()

    def done(
        status: TypificationStatus, reasons: list[str], missing: list[str] | None = None
    ) -> TypificationResult:
        return TypificationResult(
            status=status,
            criteria=tuple(criteria),
            reasons=tuple(reasons),
            missing_fields=tuple(missing or ()),
            warnings=warnings,
        )

    # Rule 1: required non-RCC fields.
    required = {
        "borrower_kind": record.borrower_kind,
        "credit_purpose": record.credit_purpose,
        "is_project_finance": record.is_project_finance,
        "annual_sales_pen": record.annual_sales_pen,
        "operation_status": record.operation_status,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        return done(TypificationStatus.INSUFFICIENT_DATA, ["MISSING_REQUIRED_FIELDS"], missing)
    borrower_kind = record.borrower_kind
    annual_sales = record.annual_sales_pen
    if borrower_kind is None or annual_sales is None:  # unreachable; narrows types
        raise AssertionError("required fields were checked above")

    # Rule 2: business purpose.
    is_business = record.credit_purpose is CreditPurpose.BUSINESS_ACTIVITY
    criteria.append(
        CriterionResult(
            criterion="CREDIT_PURPOSE_IS_BUSINESS_ACTIVITY",
            observed=str(record.credit_purpose),
            met=is_business,
            provision_id=PROVISION_SMALL_BUSINESS,
        )
    )
    if not is_business:
        return done(TypificationStatus.NOT_SMALL_BUSINESS, ["NON_BUSINESS_PURPOSE"])

    # Rule 3: exclusions of the type header.
    is_ente = borrower_kind is BorrowerKind.ENTE_JURIDICO
    criteria.append(
        CriterionResult(
            criterion="BORROWER_IS_NOT_ENTE_JURIDICO",
            observed=str(borrower_kind),
            met=not is_ente,
            provision_id=PROVISION_TYPE_HEADER,
        )
    )
    criteria.append(
        CriterionResult(
            criterion="CREDIT_IS_NOT_PROJECT_FINANCE",
            observed=str(record.is_project_finance),
            met=not record.is_project_finance,
            provision_id=PROVISION_TYPE_HEADER,
        )
    )
    if is_ente:
        return done(TypificationStatus.NOT_SMALL_BUSINESS, ["EXCLUDED_ENTE_JURIDICO"])
    if record.is_project_finance:
        return done(TypificationStatus.NOT_SMALL_BUSINESS, ["EXCLUDED_PROJECT_FINANCE"])

    # Rule 4: annual sales.
    sales_within_limit = annual_sales <= SMALL_BUSINESS_MAX_ANNUAL_SALES_PEN
    criteria.append(
        CriterionResult(
            criterion="ANNUAL_SALES_NOT_ABOVE_LIMIT",
            observed=str(annual_sales),
            threshold=SMALL_BUSINESS_MAX_ANNUAL_SALES_PEN,
            met=sales_within_limit,
            provision_id=PROVISION_SMALL_BUSINESS,
        )
    )
    if not sales_within_limit:
        return done(TypificationStatus.NOT_SMALL_BUSINESS, ["ANNUAL_SALES_ABOVE_LIMIT"])

    # Rules 5-7: RCC evidence (six months), then the new credit.
    evidences: list[RccEvidence] = []
    for month in record.rcc_months:
        evidence, observed = classify_rcc_month(month, borrower_kind)
        evidences.append(evidence)
        criteria.append(
            CriterionResult(
                criterion=f"RCC_DEBT_ABOVE_THRESHOLD[{month.period}]",
                observed=None if observed is None else str(observed),
                evidence_state=evidence,
                threshold=RCC_DEBT_THRESHOLD_PEN,
                met=None
                if evidence is RccEvidence.UNKNOWN
                else evidence is RccEvidence.KNOWN_ABOVE,
                provision_id=PROVISION_SMALL_BUSINESS,
            )
        )

    # Rule 5.
    if RccEvidence.KNOWN_ABOVE in evidences:
        return done(
            TypificationStatus.SMALL_BUSINESS_CONFIRMED, ["RCC_DEBT_ABOVE_THRESHOLD_IN_A_MONTH"]
        )

    unknown_periods = [
        f"rcc_months[{m.period}]"
        for m, e in zip(record.rcc_months, evidences, strict=True)
        if e is RccEvidence.UNKNOWN
    ]
    disbursed = record.operation_status is OperationStatus.DISBURSED
    verified_disbursement_above = (
        disbursed
        and record.disbursed_amount_pen is not None
        and record.disbursed_amount_pen > NEW_CREDIT_THRESHOLD_PEN
    )

    # Rule 7 (some month unknown, none above).
    if unknown_periods:
        criteria.append(
            CriterionResult(
                criterion="NEW_CREDIT_VERIFIED_DISBURSEMENT_ABOVE_THRESHOLD",
                observed=str(record.disbursed_amount_pen) if disbursed else None,
                threshold=NEW_CREDIT_THRESHOLD_PEN,
                met=verified_disbursement_above,
                provision_id=PROVISION_SMALL_BUSINESS,
            )
        )
        if verified_disbursement_above:
            return done(
                TypificationStatus.SMALL_BUSINESS_CONFIRMED,
                ["OD11_VERIFIED_DISBURSEMENT_ABOVE_THRESHOLD_WITH_UNKNOWN_RCC"],
            )
        return done(
            TypificationStatus.INSUFFICIENT_DATA,
            ["UNKNOWN_RCC_MONTHS_WITHOUT_QUALIFYING_VERIFIED_DISBURSEMENT"],
            unknown_periods,
        )

    # Rule 6 (six months known and not above): the new credit decides.
    if disbursed:
        criteria.append(
            CriterionResult(
                criterion="NEW_CREDIT_DISBURSED_ABOVE_THRESHOLD",
                observed=str(record.disbursed_amount_pen),
                threshold=NEW_CREDIT_THRESHOLD_PEN,
                met=verified_disbursement_above,
                provision_id=PROVISION_SMALL_BUSINESS,
            )
        )
        if verified_disbursement_above:
            return done(
                TypificationStatus.SMALL_BUSINESS_CONFIRMED,
                ["NEW_CREDIT_DISBURSED_ABOVE_THRESHOLD"],
            )
        return done(
            TypificationStatus.NOT_SMALL_BUSINESS, ["BELOW_SMALL_BUSINESS_THRESHOLDS_NOT_CONFIRMED"]
        )

    requested = record.proposed_loan.principal_pen
    if requested is None:
        return done(
            TypificationStatus.INSUFFICIENT_DATA,
            ["REQUESTED_AMOUNT_MISSING"],
            ["proposed_loan.principal_pen"],
        )
    requested_above = requested > NEW_CREDIT_THRESHOLD_PEN
    criteria.append(
        CriterionResult(
            criterion="NEW_CREDIT_REQUESTED_ABOVE_THRESHOLD",
            observed=str(requested),
            threshold=NEW_CREDIT_THRESHOLD_PEN,
            met=requested_above,
            provision_id=PROVISION_SMALL_BUSINESS,
        )
    )
    if requested_above:
        return done(
            TypificationStatus.CONDITIONAL_PENDING_DISBURSEMENT,
            ["NEW_CREDIT_REQUESTED_ABOVE_THRESHOLD_PENDING_DISBURSEMENT"],
        )
    return done(
        TypificationStatus.NOT_SMALL_BUSINESS, ["BELOW_SMALL_BUSINESS_THRESHOLDS_NOT_CONFIRMED"]
    )
