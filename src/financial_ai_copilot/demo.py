"""Runnable demonstration of the two deterministic tools, without LLM, API or database.

    uv run --no-sync python -m financial_ai_copilot.demo

The analyst context is built here as the server would build it from its own authentication;
the tool arguments play the role of what a language model would send.
"""

import json

from financial_ai_copilot.synthetic_data import (
    DEMO_ANALYST_ID,
    OTHER_ANALYST_ID,
    build_demo_repository,
)
from financial_ai_copilot.tools import AnalystContext, CreditTools, ToolResult


def _show(title: str, result: ToolResult) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))


def _summary(title: str, result: ToolResult) -> None:
    print(f"\n=== {title} ===")
    print(f"status: {result.status}")
    if result.data is None:
        return
    typification = result.data["typification"]
    print(f"typification: {typification['status']} warnings={typification['warnings']}")
    for indicator in result.data["indicators"].values():
        line = f"  {indicator['code']}: {indicator['status']} value={indicator['value']}"
        if indicator["warnings"]:
            line += f" warnings={indicator['warnings']}"
        print(line)
    for check in result.data["internal_policy_checks"]:
        print(f"  policy {check['indicator_code']}: {check['status']}")


def main() -> int:
    tools = CreditTools(build_demo_repository())
    context = AnalystContext(analyst_id=DEMO_ANALYST_ID)  # server side, never from the model
    print(f"Authenticated analyst (server context): {context.analyst_id}")

    _show(
        "1. get_application_record SYN-APP-0001",
        tools.get_application_record({"application_id": "SYN-APP-0001"}, context=context),
    )
    _show(
        "2. calculate_small_business_capacity_metrics SYN-APP-0001",
        tools.calculate_small_business_capacity_metrics(
            {"application_id": "SYN-APP-0001"}, context=context
        ),
    )
    for application_id in ("SYN-APP-0002", "SYN-APP-0003"):
        _summary(
            f"3. calculate_small_business_capacity_metrics {application_id} (summary)",
            tools.calculate_small_business_capacity_metrics(
                {"application_id": application_id}, context=context
            ),
        )

    missing = tools.get_application_record({"application_id": "SYN-APP-9999"}, context=context)
    not_assigned = tools.get_application_record({"application_id": "SYN-APP-0004"}, context=context)
    _show("4a. get_application_record SYN-APP-9999 (does not exist)", missing)
    _show("4b. get_application_record SYN-APP-0004 (assigned to another analyst)", not_assigned)
    print(f"\nResponses 4a and 4b are identical: {missing == not_assigned}")

    _show(
        "5a. Invalid argument",
        tools.get_application_record({"application_id": "1 OR 1=1"}, context=context),
    )
    _show(
        "5b. Identity supplied in the arguments is rejected",
        tools.calculate_small_business_capacity_metrics(
            {"application_id": "SYN-APP-0004", "analyst_id": OTHER_ANALYST_ID}, context=context
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
