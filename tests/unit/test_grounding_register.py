"""The synthetic use-suitability register: strict loading, fail-closed errors and configuration."""

import csv
import io

import pytest

from financial_ai_copilot import grounding_policy as gp
from financial_ai_copilot.grounding_policy import (
    GROUNDING_REGISTER_PATH,
    REGISTER_COLUMNS,
    GroundingRegistryError,
    check_registry_consistency,
    default_classification,
    load_grounding_registry,
    parse_grounding_register,
)
from financial_ai_copilot.regulatory_registry import load_registers


def _canonical_rows() -> list[dict[str, str]]:
    with GROUNDING_REGISTER_PATH.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _encode(rows: list[dict[str, str]], columns=REGISTER_COLUMNS) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=columns,
        quoting=csv.QUOTE_ALL,
        lineterminator="\n",
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _edited(target: str, **changes) -> bytes:
    rows = _canonical_rows()
    for row in rows:
        if row["provision_id"] == target:
            row.update(changes)
    return _encode(rows)


def test_the_canonical_register_loads_with_one_policy_version():
    registry = load_grounding_registry()
    assert registry.policy_versions == ("SYNTHETIC_DEMO_V1",)
    assert len(registry.classification) == 14
    assert len(registry.sha256) == 64


@pytest.mark.parametrize(
    ("provision_id", "suitability", "reservation"),
    [
        ("PRV-SYN-E01", "FOUNDATION_CANDIDATE", "NO_RESERVATION"),  # eligible
        ("PRV-SYN-E02", "FOUNDATION_CANDIDATE", "ACCEPTED_CONDITIONAL"),  # eligible, conditional
        ("PRV-SYN-HR1", "HUMAN_REVIEW_REQUIRED", "HUMAN_REVIEW_REQUIRED_RETAINED"),  # human review
        ("PRV-SYN-PD1", "FOUNDATION_CANDIDATE", "PENDING_VERIFICATION"),  # pending reservation
        ("PRV-SYN-CX1", "CONTEXT_ONLY", "NO_RESERVATION"),
        ("PRV-SYN-NA1", "NOT_APPLICABLE", "NOT_APPLICABLE_RETAINED"),
    ],
)
def test_each_scenario_class_is_classified_as_designed(provision_id, suitability, reservation):
    entry = default_classification()[provision_id]
    assert (entry.suitability, entry.reservation_status) == (suitability, reservation)
    assert entry.reference_type == "SYNTHETIC_SCENARIO"


def test_only_the_temporal_target_has_a_restricted_scope():
    restricted = {
        pid
        for pid, entry in default_classification().items()
        if entry.grounding_scope != "UNRESTRICTED"
    }
    assert restricted == {"PRV-SYN-TMP-01"}
    assert gp.TEMPORAL_SCOPE_PROVISION == "PRV-SYN-TMP-01"


def test_a_provision_outside_the_register_is_unclassified_and_never_grounds():
    assert "PRV-SYN-X01" not in default_classification()
    assert "PRV-SYN-E99" not in default_classification()


# ------------------------------------------------------------------ fail closed on a bad register
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"provision_id": "PRV-OTHER-001"}, "invalid provision_id"),  # a real-looking id
        ({"provision_id": "PRV-SYN-"}, "invalid provision_id"),
        ({"use_suitability": "ALWAYS_GROUND"}, "unknown use_suitability"),
        ({"grounding_scope": ""}, "unknown grounding_scope"),  # empty is never "any scope"
        ({"grounding_scope": "ANY"}, "unknown grounding_scope"),
        ({"reservation_status": "OPEN"}, "unknown reservation_status"),
        ({"reserve_type": ""}, "empty reserve_type"),
        ({"reference_type": "HUMAN_DECISION"}, "unknown reference_type"),
        ({"decision_reference": ""}, "empty scenario reference"),
        ({"decision_reference": "lot1:A-01"}, "unrecognised scenario reference"),
        ({"decision_reference": "synthetic:SCN-01;"}, "empty scenario reference"),
        ({"policy_version": ""}, "empty policy_version"),
        ({"effective_from": "2026-13-40"}, "not an ISO date"),
        ({"effective_from": "20-12-2026"}, "not an ISO date"),
    ],
)
def test_an_invalid_row_raises_instead_of_being_skipped(changes, message):
    with pytest.raises(GroundingRegistryError, match=message):
        parse_grounding_register(_edited("PRV-SYN-E01", **changes))


def test_the_restricted_scope_requires_its_scenario_and_only_its_target():
    with pytest.raises(GroundingRegistryError, match="scenario do not match"):
        parse_grounding_register(_edited("PRV-SYN-E01", grounding_scope="TEMPORAL_VALIDITY_ONLY"))
    with pytest.raises(GroundingRegistryError, match="scenario do not match"):
        parse_grounding_register(_edited("PRV-SYN-TMP-01", decision_reference="synthetic:SCN-14"))
    with pytest.raises(GroundingRegistryError, match="does not apply to this row"):
        parse_grounding_register(
            _edited(
                "PRV-SYN-E01",
                grounding_scope="TEMPORAL_VALIDITY_ONLY",
                decision_reference="synthetic:SCN-TEMPORAL-SCOPE",
            )
        )
    with pytest.raises(GroundingRegistryError, match="does not apply to this row"):
        parse_grounding_register(_edited("PRV-SYN-TMP-01", use_suitability="CONTEXT_ONLY"))


def test_wrong_columns_empty_and_malformed_files_are_rejected():
    rows = _canonical_rows()
    with pytest.raises(GroundingRegistryError, match="unexpected columns"):
        parse_grounding_register(_encode(rows, columns=REGISTER_COLUMNS[:-1]))
    with pytest.raises(GroundingRegistryError, match="no rows"):
        parse_grounding_register(_encode([]))
    with pytest.raises(GroundingRegistryError, match="unreadable"):
        parse_grounding_register(b"\xff\xfe\x00bad")
    malformed = _encode(rows[:1]).replace(b'"2026-12-20","")', b'"2026-12-20")')
    with pytest.raises(GroundingRegistryError):
        parse_grounding_register(malformed + b'"extra"\n')


def test_a_duplicate_open_row_is_an_error():
    rows = _canonical_rows()
    with pytest.raises(GroundingRegistryError, match="duplicate provision_id"):
        parse_grounding_register(_encode([*rows, rows[0]]))


def test_closed_versions_are_kept_but_never_applied_and_never_overlap():
    rows = _canonical_rows()
    old = dict(
        rows[0], use_suitability="BLOCKED", effective_from="2026-01-01", effective_to="2026-12-19"
    )
    registry = parse_grounding_register(_encode([*rows, old]))
    assert registry.classification["PRV-SYN-E01"].suitability == "FOUNDATION_CANDIDATE"
    overlapping = dict(old, effective_to="2026-12-20")
    with pytest.raises(GroundingRegistryError, match=r"open version .* overlaps a closed one"):
        parse_grounding_register(_encode([*rows, overlapping]))
    reversed_dates = dict(old, effective_from="2026-12-19", effective_to="2026-01-01")
    with pytest.raises(GroundingRegistryError, match="effective_to precedes effective_from"):
        parse_grounding_register(_encode([*rows, reversed_dates]))


# ------------------------------------------------------------------ configuration entry point
def test_a_missing_register_fails_explicitly_and_is_never_cached(tmp_path):
    missing = tmp_path / "absent.csv"
    for _ in range(2):  # an error is not cached
        with pytest.raises(GroundingRegistryError, match="not readable"):
            default_classification(missing)
    missing.write_bytes(GROUNDING_REGISTER_PATH.read_bytes())  # once present, it loads
    assert "PRV-SYN-E01" in default_classification(missing)


def test_a_directory_instead_of_a_file_fails_explicitly(tmp_path):
    with pytest.raises(GroundingRegistryError, match="not readable"):
        load_grounding_registry(tmp_path)


def test_the_default_entry_point_reads_the_canonical_register_only(monkeypatch, tmp_path):
    missing = tmp_path / "absent.csv"
    monkeypatch.setattr(gp, "GROUNDING_REGISTER_PATH", missing)
    with pytest.raises(GroundingRegistryError):  # no fallback to another file or to an empty table
        default_classification()
    with pytest.raises(GroundingRegistryError):
        load_grounding_registry()


# ------------------------------------------------------------------ referential integrity
def test_the_suitability_register_is_consistent_with_the_provision_register():
    check_registry_consistency(default_classification(), load_registers())


def test_a_classified_provision_missing_from_the_provision_register_is_an_error():
    classification = dict(default_classification())
    classification["PRV-SYN-E99"] = classification["PRV-SYN-E01"]
    with pytest.raises(GroundingRegistryError, match="not in the provision register"):
        check_registry_consistency(classification, load_registers())


@pytest.mark.parametrize("provision_id", ["PRV-SYN-CX1", "PRV-SYN-NA1"])
def test_a_classification_cannot_be_more_permissive_than_the_stored_applicability(provision_id):
    classification = dict(default_classification())
    classification[provision_id] = classification["PRV-SYN-E01"]  # FOUNDATION_CANDIDATE
    with pytest.raises(GroundingRegistryError, match="more permissive"):
        check_registry_consistency(classification, load_registers())
