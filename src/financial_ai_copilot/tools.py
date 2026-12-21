"""The two deterministic tools of the assistant.

* ``get_application_record``: the allowed fields of one assigned synthetic record.
* ``calculate_small_business_capacity_metrics``: typification, indicators and internal policy
  checks of that record, composed from the existing domain functions without changing them.

Tool arguments come from the language model and are untrusted. The only accepted argument is
``application_id``, validated strictly; anything else is ``INVALID_ARGS``. The analyst identity
never comes from the arguments: it arrives in an ``AnalystContext`` that the server builds from
its own authentication. Missing records and records assigned to another analyst produce the same
``NOT_FOUND_OR_DENIED`` result. Errors never echo the submitted values nor the names of
unexpected keys, which are untrusted text too.
"""

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from financial_ai_copilot.domain.metrics import compute_indicators, internal_policy_checks
from financial_ai_copilot.domain.models import ApplicationRecord, FrozenModel
from financial_ai_copilot.domain.typification import typify
from financial_ai_copilot.repository import ApplicationRepository

GET_APPLICATION_RECORD = "get_application_record"
CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS = "calculate_small_business_capacity_metrics"

APPLICATION_ID_ARGUMENT_PATTERN = r"^SYN-APP-[0-9]{4}$"
"""ASCII form of the approved ``^SYN-APP-\\d{4}$``: in Pydantic ``\\d`` also matches non-ASCII
digits (for example ``SYN-APP-١٢٣٤``), which the tools must reject."""

ALLOWED_RECORD_FIELDS: tuple[str, ...] = (
    "application_id",
    "currency",
    "application_date",
    "borrower_kind",
    "credit_purpose",
    "is_project_finance",
    "annual_sales_pen",
    "sales_source",
    "rcc_months",
    "operation_status",
    "disbursed_amount_pen",
    "proposed_loan",
    "monthly_cash_flow",
    "existing_obligations",
)
"""Explicit allowlist of what ``get_application_record`` returns. A field added to the record in
the future is not exposed until it is listed here."""


class AnalystContext(FrozenModel):
    """Identity of the authenticated analyst. Built by the server, never by the model."""

    analyst_id: str = Field(min_length=1)


class ToolStatus(StrEnum):
    OK = "OK"
    INVALID_ARGS = "INVALID_ARGS"
    NOT_FOUND_OR_DENIED = "NOT_FOUND_OR_DENIED"


class ToolResult(FrozenModel):
    """Tool output, JSON-ready. ``data`` is present only when ``status`` is ``OK``."""

    tool: str
    status: ToolStatus
    data: dict[str, Any] | None = None
    errors: tuple[str, ...] = ()


class ApplicationIdArguments(BaseModel):
    """The only arguments both tools accept."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    application_id: str = Field(pattern=APPLICATION_ID_ARGUMENT_PATTERN)


UNEXPECTED_FIELD_ERROR = "arguments: unexpected_field"
"""Generic error for anything other than ``application_id``. The key names are not reported:
they come from the model and could carry injected text."""


def _error_code(error: Any) -> str:
    # Only the server-defined field name is echoed; every other location is untrusted.
    if tuple(error["loc"]) == ("application_id",):
        return f"application_id: {error['type']}"
    return UNEXPECTED_FIELD_ERROR


def validate_tool_arguments(arguments: object) -> ApplicationIdArguments | tuple[str, ...]:
    """Shared validator: the parsed arguments, or stable error codes that contain neither the
    input values nor the names of unexpected keys."""
    if not isinstance(arguments, Mapping):
        return ("arguments: must be an object with only 'application_id'",)
    try:
        return ApplicationIdArguments.model_validate(dict(arguments))
    except ValidationError as exc:
        return tuple(sorted({_error_code(error) for error in exc.errors()}))


class CreditTools:
    """Both tools over one repository."""

    def __init__(self, repository: ApplicationRepository) -> None:
        self._repository = repository

    def get_application_record(self, arguments: object, *, context: AnalystContext) -> ToolResult:
        record = self._authorized_record(GET_APPLICATION_RECORD, arguments, context)
        if isinstance(record, ToolResult):
            return record
        data = record.model_dump(mode="json", include=set(ALLOWED_RECORD_FIELDS))
        return ToolResult(tool=GET_APPLICATION_RECORD, status=ToolStatus.OK, data=data)

    def calculate_small_business_capacity_metrics(
        self, arguments: object, *, context: AnalystContext
    ) -> ToolResult:
        tool = CALCULATE_SMALL_BUSINESS_CAPACITY_METRICS
        record = self._authorized_record(tool, arguments, context)
        if isinstance(record, ToolResult):
            return record
        indicators = compute_indicators(record, tea_sanity_range=None)
        data = {
            "typification": typify(record).model_dump(mode="json"),
            "indicators": indicators.model_dump(mode="json"),
            "internal_policy_checks": [
                check.model_dump(mode="json") for check in internal_policy_checks(indicators)
            ],
        }
        return ToolResult(tool=tool, status=ToolStatus.OK, data=data)

    def _authorized_record(
        self, tool: str, arguments: object, context: AnalystContext
    ) -> ApplicationRecord | ToolResult:
        if not isinstance(context, AnalystContext):
            raise TypeError("context must be the server-built AnalystContext")
        parsed = validate_tool_arguments(arguments)
        if not isinstance(parsed, ApplicationIdArguments):
            return ToolResult(tool=tool, status=ToolStatus.INVALID_ARGS, errors=parsed)
        record = self._repository.get_assigned(parsed.application_id, context.analyst_id)
        if record is None:
            return ToolResult(tool=tool, status=ToolStatus.NOT_FOUND_OR_DENIED)
        return record
