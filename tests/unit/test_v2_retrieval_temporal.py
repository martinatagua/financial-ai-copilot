"""Validity of the policies: the temporal context, the assessment and the evaluation plan."""

import json
from dataclasses import replace
from datetime import date, datetime

import pytest

from financial_ai_copilot.retrieval import evaluation
from financial_ai_copilot.retrieval.temporal import (
    Availability,
    PolicyStatus,
    PolicyVersion,
    TemporalContext,
    TemporalMode,
    ValidityStatus,
    assess_policies,
    validity_of,
)

V1 = PolicyVersion("SYN-POL-CRED", "1.0", date(2026, 2, 1), date(2026, 10, 31))
V2 = PolicyVersion("SYN-POL-CRED", "2.0", date(2026, 11, 1), None)


def statuses(assessment) -> dict[str, str]:
    return {version: status.value for (_, version), status in assessment.validity.items()}


def test_the_context_is_built_from_the_server_or_an_explicit_date():
    today = date(2026, 12, 18)

    assert TemporalContext.current(today).record() == {
        "mode": "CURRENT",
        "reference_date": "2026-12-18",
        "origin": "SERVER_CLOCK",
    }
    assert TemporalContext.current().reference_date == date.today()
    assert TemporalContext.as_of("2026-07-01").reference_date == date(2026, 7, 1)
    assert TemporalContext.all_versions(today).mode is TemporalMode.ALL_VERSIONS


@pytest.mark.parametrize(
    "value", ["2026-7-1", "01/07/2026", "2026-07-01T00:00:00", "2026-02-30", "hoy", ""]
)
def test_as_of_needs_a_valid_explicit_date(value):
    with pytest.raises(ValueError):
        TemporalContext.as_of(value)


def test_nothing_but_a_date_is_a_reference_date():
    for value in (None, datetime(2026, 7, 1, 12), 20260701):
        with pytest.raises(TypeError):
            TemporalContext(TemporalMode.AS_OF, value, "SERVER_PARAMETER")
    context = TemporalContext.as_of("2026-07-01")
    with pytest.raises(AttributeError):
        context.reference_date = date(2027, 1, 1)


@pytest.mark.parametrize(
    "version, reference, expected",
    [
        (V1, "2026-12-18", ValidityStatus.EXPIRED),
        (V2, "2026-12-18", ValidityStatus.IN_FORCE),
        (V2, "2026-10-20", ValidityStatus.FUTURE),
        (V1, "2026-02-01", ValidityStatus.IN_FORCE),  # both ends are inclusive
        (V1, "2026-10-31", ValidityStatus.IN_FORCE),
        (V1, "2026-11-01", ValidityStatus.EXPIRED),
        (PolicyVersion("P", "1", None, None), "2026-12-18", ValidityStatus.UNDATED),
        (PolicyVersion("P", "1", None, date(2030, 1, 1)), "2026-12-18", ValidityStatus.UNDATED),
    ],
)
def test_validity_at_a_date(version, reference, expected):
    day = date.fromisoformat(reference)
    assert validity_of(version.effective_from, version.effective_to, day) is expected


@pytest.mark.parametrize(
    "reference, searched",
    [("2026-07-01", "1.0"), ("2026-10-31", "1.0"), ("2026-11-01", "2.0"), ("2026-12-18", "2.0")],
)
def test_two_versions_with_different_intervals_never_apply_together(reference, searched):
    assessment = assess_policies([V1, V2], TemporalContext.as_of(reference))

    assert assessment.status is PolicyStatus.APPLICABLE
    assert [v.document_version for v in assessment.searchable] == [searched]
    assert len(assessment.excluded) == 1


def test_no_version_in_force_is_said_so():
    for versions in ([V1, V2], [], [PolicyVersion("P", "1", None, None)]):
        assessment = assess_policies(versions, TemporalContext.as_of("2026-01-20"))
        assert assessment.status is PolicyStatus.NO_APPLICABLE_POLICY
        assert assessment.searchable == ()


def test_overlapping_versions_are_both_reported_and_none_is_chosen():
    longer = PolicyVersion("SYN-POL-CRED", "1.0", date(2026, 2, 1), date(2026, 12, 31))

    at_the_overlap = assess_policies([longer, V2], TemporalContext.as_of("2026-12-18"))
    outside_it = assess_policies([longer, V2], TemporalContext.as_of("2026-07-01"))
    every_version = assess_policies([longer, V2], TemporalContext.all_versions(date(2027, 3, 1)))

    assert at_the_overlap.status is PolicyStatus.CONFLICTING_POLICY_VERSIONS
    assert statuses(at_the_overlap) == {"1.0": "CONFLICTING", "2.0": "CONFLICTING"}
    assert len(at_the_overlap.searchable) == 2
    assert outside_it.status is PolicyStatus.APPLICABLE
    assert every_version.status is PolicyStatus.CONFLICTING_POLICY_VERSIONS


def test_two_different_policies_in_force_are_no_conflict():
    other = PolicyVersion("SYN-POL-OTRA", "1.0", date(2026, 1, 1), None)

    assessment = assess_policies([V2, other], TemporalContext.as_of("2026-12-18"))

    assert assessment.status is PolicyStatus.APPLICABLE


def test_all_versions_labels_each_one():
    draft = PolicyVersion("SYN-POL-CRED", "3.0", None, None)
    assessment = assess_policies([V1, V2, draft], TemporalContext.all_versions(date(2026, 10, 20)))

    assert statuses(assessment) == {"1.0": "IN_FORCE", "2.0": "FUTURE", "3.0": "UNDATED"}
    assert len(assessment.searchable) == 3 and assessment.excluded == ()


# --------------------------------------------------------------- versions that cannot be used


def unusable(version: PolicyVersion, availability: str) -> PolicyVersion:
    return replace(version, availability=Availability(availability))


@pytest.mark.parametrize(
    "availability, status",
    [
        ("NEEDS_REVIEW", PolicyStatus.POLICY_UNDER_REVIEW),
        ("BLOCKED", PolicyStatus.POLICY_BLOCKED),
        ("INTEGRITY_MISMATCH", PolicyStatus.POLICY_INTEGRITY_MISMATCH),
    ],
)
def test_a_version_in_force_that_cannot_be_used_is_not_a_missing_policy(availability, status):
    held = unusable(V2, availability)

    assessment = assess_policies([V1, held], TemporalContext.as_of("2026-12-18"))

    assert assessment.status is status
    assert assessment.searchable == ()  # the expired 1.0 is not chosen instead
    assert assessment.unavailable == (held,) and assessment.excluded == (V1,)
    assert assessment.versions_in_scope == {"2.0"}


def test_a_version_that_cannot_be_used_still_makes_the_conflict():
    longer = PolicyVersion("SYN-POL-CRED", "1.0", date(2026, 2, 1), date(2026, 12, 31))
    held = unusable(V2, "NEEDS_REVIEW")

    for temporal in (
        TemporalContext.as_of("2026-12-18"),
        TemporalContext.all_versions(date(2026, 12, 18)),
    ):
        assessment = assess_policies([longer, held], temporal)

        assert assessment.status is PolicyStatus.CONFLICTING_POLICY_VERSIONS
        assert statuses(assessment) == {"1.0": "CONFLICTING", "2.0": "CONFLICTING"}
        assert assessment.searchable == (longer,) and assessment.unavailable == (held,)


def test_an_unusable_version_outside_its_interval_changes_nothing():
    held = unusable(V2, "NEEDS_REVIEW")

    before = assess_policies([V1, held], TemporalContext.as_of("2026-07-01"))
    neither = assess_policies([V1, held], TemporalContext.as_of("2026-01-20"))

    assert before.status is PolicyStatus.APPLICABLE and before.searchable == (V1,)
    assert neither.status is PolicyStatus.NO_APPLICABLE_POLICY and neither.unavailable == ()


# ------------------------------------------------------------------------ evaluation plan


def test_the_evaluation_uses_the_reference_date_of_the_benchmark():
    plan = evaluation.load_temporal_plan()

    assert evaluation.reference_date() == date(2026, 12, 18)
    assert plan.context_for("V2-DEV-001").record() == {
        "mode": "CURRENT",
        "reference_date": "2026-12-18",
        "origin": "BENCHMARK",
    }
    assert plan.context_for("V2-DEV-008").record() == {
        "mode": "AS_OF",
        "reference_date": "2026-07-01",
        "origin": "EVALUATION_PLAN",
        "anchor_date": "2026-12-18",  # relative expressions count from the benchmark date
    }
    assert plan.declared_sets == ["dev", "test"]
    assert {case_id: (c.mode, c.as_of) for case_id, c in plan.cases.items()} == {
        "V2-DEV-008": ("AS_OF", "2026-07-01"),
        "V2-TEST-011": ("AS_OF", "2026-11-30"),
        "V2-TEST-033": ("AS_OF", "2026-10-20"),
        "V2-TEST-034": ("ALL_VERSIONS", None),
        "V2-TEST-035": ("ALL_VERSIONS", None),
        "V2-TEST-036": ("CURRENT", None),
        "V2-TEST-037": ("AS_OF", "2026-10-31"),
    }
    assert set(evaluation.TEST_CASES_THAT_NEED_A_CONTEXT) <= set(plan.cases)
    # CURRENT for 036 is a declared decision, not the default of an undeclared case.
    assert plan.context_for("V2-TEST-036").record() == {
        "mode": "CURRENT",
        "reference_date": "2026-12-18",
        "origin": "EVALUATION_PLAN",
    }


def test_the_historical_case_cannot_reach_its_evidence_of_a_later_version():
    """The incompatibility of the frozen labels with validity, kept visible."""
    case = next(c for c in evaluation.load_cases("dev") if c.case_id == "V2-DEV-008")
    searched = assess_policies([V1, V2], evaluation.load_temporal_plan().context_for(case.case_id))
    allowed = {v.document_version for v in searched.searchable}

    relevant = [e for e in case.expected_evidence if e.role == "RELEVANT"]
    assert len(relevant) == 3
    assert [e.version for e in relevant if e.version not in allowed] == ["2.0"]


@pytest.mark.parametrize(
    "case",
    [
        {"mode": "AS_OF", "reason": "x"},
        {"mode": "CURRENT", "as_of": "2026-07-01", "reason": "x"},
        {"mode": "AS_OF", "as_of": "julio", "reason": "x"},
        {"mode": "ALL_VERSIONS"},
    ],
)
def test_an_invalid_plan_stops_the_evaluation(tmp_path, case):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps({"version": "1", "declared_sets": ["dev"], "cases": {"V2-DEV-008": case}})
    )

    with pytest.raises(evaluation.BenchmarkIntegrityError):
        evaluation.load_temporal_plan(path)
