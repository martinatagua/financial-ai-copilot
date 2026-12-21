"""The canonical regulatory corpus of this public version is entirely synthetic."""

import csv
import re
from pathlib import Path

import pytest

from financial_ai_copilot import grounding_policy, regulatory_registry
from financial_ai_copilot.grounding_policy import GROUNDING_REGISTER_PATH
from financial_ai_copilot.regulatory_registry import (
    PROVISION_REGISTER_PATH,
    SOURCE_REGISTER_PATH,
    load_registers,
)
from synthetic_support import REAL_WORLD

ROOT = Path(__file__).resolve().parents[2]
CANONICAL = (SOURCE_REGISTER_PATH, PROVISION_REGISTER_PATH, GROUNDING_REGISTER_PATH)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_canonical_paths_are_the_synthetic_files_and_exist():
    assert SOURCE_REGISTER_PATH == ROOT / "docs" / "regulatory_synthetic" / "SOURCE_REGISTER.csv"
    assert (
        PROVISION_REGISTER_PATH == ROOT / "docs" / "regulatory_synthetic" / "PROVISION_REGISTER.csv"
    )
    assert GROUNDING_REGISTER_PATH == (
        ROOT / "docs" / "governance" / "SYNTHETIC_PROVISION_USE_SUITABILITY.csv"
    )
    assert all(path.is_file() for path in CANONICAL)


def test_the_real_register_locations_do_not_exist_in_this_package():
    assert not (ROOT / "docs" / "regulatory").exists()
    assert not (ROOT / "docs" / "governance" / "PROVISION_USE_SUITABILITY.csv").exists()
    assert not (ROOT / "artifacts").exists()


def test_every_identifier_is_synthetic():
    assert all(r["source_id"].startswith("SRC-SYN-") for r in _rows(SOURCE_REGISTER_PATH))
    for row in _rows(PROVISION_REGISTER_PATH):
        assert row["provision_id"].startswith("PRV-SYN-"), row["provision_id"]
        assert row["source_id"].startswith("SRC-SYN-"), row["provision_id"]
    assert all(r["provision_id"].startswith("PRV-SYN-") for r in _rows(GROUNDING_REGISTER_PATH))


def test_every_url_is_a_reserved_invalid_domain():
    urls = []
    for row in _rows(SOURCE_REGISTER_PATH):
        urls += [row["url_primary"], row["url_secondary"]]
    urls += [row["evidence_url"] for row in _rows(PROVISION_REGISTER_PATH)]
    urls = [u for u in urls if u]
    assert urls
    assert all(re.match(r"^https://example\.invalid/", u) for u in urls), urls


def test_every_row_is_labelled_as_synthetic_and_names_a_fictitious_issuer():
    for row in _rows(SOURCE_REGISTER_PATH):
        assert row["integrity_note"].startswith("SINTÉTICO"), row["source_id"]
        assert row["issuer"] == "Autoridad Ficticia de Demostración"
        assert row["number"].startswith("SYN-")
        assert "ficticia" in row["official_title"], row["source_id"]
    for row in _rows(PROVISION_REGISTER_PATH):
        assert row["normative_content"].endswith("[SINTÉTICO: sin valor normativo]"), row[
            "provision_id"
        ]
        assert row["notes"].startswith("SINTÉTICO"), row["provision_id"]
        assert "(sintético)" in row["provision_ref"], row["provision_id"]
        assert row["source_integrity"] == "SYNTHETIC_DEMO"


@pytest.mark.parametrize("path", CANONICAL, ids=lambda p: p.name)
def test_the_canonical_files_name_no_real_regulator_or_regulation(path):
    assert not REAL_WORLD.search(path.read_text(encoding="utf-8"))


def test_the_corpus_loads_with_the_expected_scenario_counts():
    snapshot = load_registers()
    assert snapshot.summary["sources"] == 5
    assert snapshot.summary["provisions"] == 23
    assert snapshot.summary["eligible"] == 14
    assert snapshot.summary["excluded"] == 9


def test_every_ineligible_scenario_has_a_distinct_documented_reason():
    snapshot = load_registers()
    reasons = {c.provision_id: set(c.exclusion_reasons) for c in snapshot.chunks}
    assert "REPEALED" not in reasons  # sanity: keys are provision ids
    assert "NO_LONGER_EFFECTIVE" in reasons["PRV-SYN-X01"]
    assert "STATUS_NOT_IN_FORCE" in reasons["PRV-SYN-X02"]
    assert "NOT_YET_EFFECTIVE" in reasons["PRV-SYN-X03"]
    assert "PROVISION_TEXT_NOT_VERIFIED" in reasons["PRV-SYN-X04"]
    assert "APPLICABILITY_BLOCKED" in reasons["PRV-SYN-X05"]
    assert "EFFECTIVE_FROM_NOT_VERIFIABLE" in reasons["PRV-SYN-X06"]
    assert {"SOURCE_NOT_GROUNDING", "SOURCE_NOT_VERIFIED"} <= reasons["PRV-SYN-X07"]
    assert "NOT_YET_EFFECTIVE" in reasons["PRV-SYN-TMP-02"]
    assert "NO_LONGER_EFFECTIVE" in reasons["PRV-SYN-TMP-03"]


def test_the_temporal_scenario_separates_publication_from_entry_into_force():
    sources = {r["source_id"]: r for r in _rows(SOURCE_REGISTER_PATH)}
    provisions = {r["provision_id"]: r for r in _rows(PROVISION_REGISTER_PATH)}
    source = sources["SRC-SYN-TEMPORAL"]
    target = provisions["PRV-SYN-TMP-01"]
    assert source["publication_date"] == "2026-05-15"
    assert target["effective_from"] == "2026-07-01"
    assert source["publication_date"] < target["effective_from"]
    assert target["effective_date_basis"] == "STATED_IN_SOURCE"


def test_the_suitability_register_classifies_exactly_the_eligible_provisions():
    eligible = {c.provision_id for c in load_registers().chunks if c.grounding_eligible}
    assert set(grounding_policy.default_classification()) == eligible


def test_the_suitability_register_is_marked_as_synthetic_scenarios_not_decisions():
    rows = _rows(GROUNDING_REGISTER_PATH)
    assert {r["reference_type"] for r in rows} == {"SYNTHETIC_SCENARIO"}
    assert all(r["decision_reference"].startswith("synthetic:SCN-") for r in rows)
    assert {r["policy_version"] for r in rows} == {"SYNTHETIC_DEMO_V1"}


def test_registry_module_has_no_default_path_outside_the_synthetic_directory():
    for path in (
        regulatory_registry.SOURCE_REGISTER_PATH,
        regulatory_registry.PROVISION_REGISTER_PATH,
    ):
        assert path.parent.name == "regulatory_synthetic"
