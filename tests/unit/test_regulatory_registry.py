"""Contract validation and eligibility of the synthetic registers, including temporal boundaries."""

import csv
from datetime import date, timedelta

import pytest

from financial_ai_copilot.regulatory_registry import (
    PROVISION_REGISTER_PATH,
    REGULATORY_REFERENCE_DATE,
    SOURCE_REGISTER_PATH,
    RegisterContractError,
    exclusion_reasons,
    load_registers,
    parse_iso_date,
)
from synthetic_support import CHUNKS, SOURCES, variant_registers


def _row(provision_id: str) -> dict[str, str]:
    return dict(CHUNKS[provision_id].row)


def _source_of(provision_id: str) -> dict[str, str]:
    return SOURCES[CHUNKS[provision_id].source_id].row


def test_the_reference_date_is_a_fixed_server_constant():
    assert date(2026, 12, 18) == REGULATORY_REFERENCE_DATE
    assert load_registers().reference_date == REGULATORY_REFERENCE_DATE


def test_loading_is_deterministic():
    first, second = load_registers(), load_registers()
    assert first.source_register_sha256 == second.source_register_sha256
    assert first.provision_register_sha256 == second.provision_register_sha256
    assert [c.content_sha256 for c in first.chunks] == [c.content_sha256 for c in second.chunks]
    assert [s.content_sha256 for s in first.sources] == [s.content_sha256 for s in second.sources]


def test_every_chunk_is_a_registry_summary_with_a_derived_chunk_id():
    for chunk in load_registers().chunks:
        assert chunk.content_type == "registry_summary"
        assert chunk.chunk_id == f"CHK-{chunk.provision_id}"
        assert chunk.content == chunk.row["normative_content"]


# ------------------------------------------------------------------ eligibility reasons
@pytest.mark.parametrize(
    ("provision_id", "expected"),
    [
        ("PRV-SYN-E01", ()),
        ("PRV-SYN-E06", ()),  # verified indirectly: allowed
        ("PRV-SYN-TMP-01", ()),
        ("PRV-SYN-X01", ("PROVISION_NOT_GROUNDING", "STATUS_NOT_IN_FORCE", "NO_LONGER_EFFECTIVE")),
        ("PRV-SYN-X02", ("PROVISION_NOT_GROUNDING", "STATUS_NOT_IN_FORCE")),
        ("PRV-SYN-X03", ("STATUS_NOT_IN_FORCE", "NOT_YET_EFFECTIVE")),
        ("PRV-SYN-X04", ("PROVISION_NOT_GROUNDING", "PROVISION_TEXT_NOT_VERIFIED")),
        ("PRV-SYN-X05", ("APPLICABILITY_BLOCKED",)),
        ("PRV-SYN-X06", ("EFFECTIVE_FROM_NOT_VERIFIABLE",)),
        ("PRV-SYN-X07", ("SOURCE_NOT_GROUNDING", "SOURCE_NOT_VERIFIED")),
        ("PRV-SYN-TMP-02", ("STATUS_NOT_IN_FORCE", "NOT_YET_EFFECTIVE")),
        (
            "PRV-SYN-TMP-03",
            ("PROVISION_NOT_GROUNDING", "STATUS_NOT_IN_FORCE", "NO_LONGER_EFFECTIVE"),
        ),
    ],
)
def test_exclusion_reasons_of_each_scenario(provision_id, expected):
    assert CHUNKS[provision_id].exclusion_reasons == expected


def test_a_condition_that_cannot_be_checked_excludes_the_provision():
    row = _row("PRV-SYN-E01")
    for bad in ("PENDING", "", "2026-02-30", "INFO_2027-01"):
        reasons = exclusion_reasons({**row, "effective_from": bad}, _source_of("PRV-SYN-E01"))
        assert "EFFECTIVE_FROM_NOT_VERIFIABLE" in reasons, bad
    reasons = exclusion_reasons({**row, "effective_to": "PENDING"}, _source_of("PRV-SYN-E01"))
    assert reasons == ("EFFECTIVE_TO_NOT_VERIFIABLE",)


# ------------------------------------------------------------------ temporal boundaries
def test_effective_from_is_inclusive_at_the_reference_date():
    row, source = _row("PRV-SYN-TMP-01"), _source_of("PRV-SYN-TMP-01")  # starts 2026-07-01
    start = date(2026, 7, 1)
    assert exclusion_reasons(row, source, start - timedelta(days=1)) == ("NOT_YET_EFFECTIVE",)
    assert exclusion_reasons(row, source, start) == ()
    assert exclusion_reasons(row, source, start + timedelta(days=1)) == ()


def test_effective_to_is_the_last_day_in_force_inclusive():
    row = {**_row("PRV-SYN-TMP-01"), "effective_to": "2026-09-30"}
    source = _source_of("PRV-SYN-TMP-01")
    last = date(2026, 9, 30)
    assert exclusion_reasons(row, source, last - timedelta(days=1)) == ()
    assert exclusion_reasons(row, source, last) == ()
    assert exclusion_reasons(row, source, last + timedelta(days=1)) == ("NO_LONGER_EFFECTIVE",)


def test_the_target_is_in_force_at_the_fixed_date_but_not_before_its_start():
    assert load_registers(reference_date=date(2026, 6, 30)).summary["grounding_true_but_excluded"][
        "PRV-SYN-TMP-01"
    ] == ["NOT_YET_EFFECTIVE"]
    assert "PRV-SYN-TMP-01" not in load_registers().summary["grounding_true_but_excluded"]


def test_a_scheduled_provision_becomes_eligible_only_from_its_start_date():
    # PRV-SYN-TMP-02 is also marked SCHEDULED, so the status keeps it out at any date: the date
    # alone never promotes a provision whose status says it is not in force.
    later = load_registers(reference_date=date(2027, 3, 1))
    assert "STATUS_NOT_IN_FORCE" in CHUNKS["PRV-SYN-TMP-02"].exclusion_reasons
    chunk = {c.provision_id: c for c in later.chunks}["PRV-SYN-TMP-02"]
    assert chunk.exclusion_reasons == ("STATUS_NOT_IN_FORCE",)


def test_parse_iso_date_never_guesses():
    assert parse_iso_date("2026-12-18") == date(2026, 12, 18)
    for value in ("", "PENDING", "2026-02-30", "18/12/2026", "2026-12-18T00:00", " 2026-12-18"):
        assert parse_iso_date(value) is None, value


# ------------------------------------------------------------------ contract validation
def _replace_in(path, old: str, new: str, tmp_path, name: str):
    target = tmp_path / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    return target


def test_a_real_looking_provision_id_is_rejected_by_the_contract(tmp_path):
    bad = _replace_in(
        PROVISION_REGISTER_PATH, '"PRV-SYN-E01"', '"PRV-OTHER-001"', tmp_path, "p.csv"
    )
    with pytest.raises(RegisterContractError, match="invalid provision_id"):
        load_registers(SOURCE_REGISTER_PATH, bad)


def test_a_real_looking_source_id_is_rejected_by_the_contract(tmp_path):
    bad = _replace_in(SOURCE_REGISTER_PATH, '"SRC-SYN-ALPHA"', '"SRC-OTHER-001"', tmp_path, "s.csv")
    with pytest.raises(RegisterContractError, match="invalid source_id"):
        load_registers(bad, PROVISION_REGISTER_PATH)


def test_a_provision_of_an_unknown_source_is_rejected(tmp_path):
    bad = _replace_in(
        PROVISION_REGISTER_PATH,
        '"SRC-SYN-ALPHA","Art. 1 (sintético)',
        '"SRC-SYN-OTHER","Art. 1 (sintético)',
        tmp_path,
        "p.csv",
    )
    with pytest.raises(RegisterContractError, match="is not in"):
        load_registers(SOURCE_REGISTER_PATH, bad)


def test_duplicate_identifiers_are_rejected(tmp_path):
    with PROVISION_REGISTER_PATH.open(encoding="utf-8", newline="") as handle:
        lines = handle.read().splitlines()
    dup = tmp_path / "p.csv"
    dup.write_text("\n".join([*lines, lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(RegisterContractError, match="duplicate provision_id"):
        load_registers(SOURCE_REGISTER_PATH, dup)
    with SOURCE_REGISTER_PATH.open(encoding="utf-8", newline="") as handle:
        s_lines = handle.read().splitlines()
    s_dup = tmp_path / "s.csv"
    s_dup.write_text("\n".join([*s_lines, s_lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(RegisterContractError, match="duplicate source_id"):
        load_registers(s_dup, PROVISION_REGISTER_PATH)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"VERIFIED_TEXT"', '"TRUSTED"', "unexpected text_verification"),
        ('"IN_FORCE"', '"MAYBE"', "unexpected status_at_cutoff"),
        ('"STATED_IN_SOURCE"', '"UNKNOWN_BASIS"', "unexpected effective_date_basis"),
        ('"SYNTHETIC_DEMO"', '"OFFICIAL_GAZETTE_HTML"', "unexpected source_integrity"),
        ('"true"', '"yes"', "unexpected used_as_grounding"),
        ('"2026-03-01"', '"2026-02-30"', "invalid date"),
    ],
)
def test_values_outside_the_closed_vocabularies_are_rejected(tmp_path, old, new, message):
    bad = _replace_in(PROVISION_REGISTER_PATH, old, new, tmp_path, "p.csv")
    with pytest.raises(RegisterContractError, match=message):
        load_registers(SOURCE_REGISTER_PATH, bad)


def test_structural_errors_stop_the_load(tmp_path):
    with PROVISION_REGISTER_PATH.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    (tmp_path / "bom.csv").write_bytes(b"\xef\xbb\xbf" + PROVISION_REGISTER_PATH.read_bytes())
    with pytest.raises(RegisterContractError, match="byte order mark"):
        load_registers(SOURCE_REGISTER_PATH, tmp_path / "bom.csv")
    (tmp_path / "cols.csv").write_text(",".join(header[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(RegisterContractError, match="columns differ"):
        load_registers(SOURCE_REGISTER_PATH, tmp_path / "cols.csv")
    (tmp_path / "empty.csv").write_text(",".join(header) + "\n", encoding="utf-8")
    with pytest.raises(RegisterContractError, match="no data rows"):
        load_registers(SOURCE_REGISTER_PATH, tmp_path / "empty.csv")
    (tmp_path / "bin.csv").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(RegisterContractError, match="not valid UTF-8"):
        load_registers(SOURCE_REGISTER_PATH, tmp_path / "bin.csv")
    with pytest.raises(RegisterContractError, match="cannot be read"):
        load_registers(SOURCE_REGISTER_PATH, tmp_path / "absent.csv")


def test_a_variant_register_changes_eligibility_without_touching_the_canonical_files(tmp_path):
    source_copy, provision_copy = variant_registers(
        tmp_path, provision_edits={"PRV-SYN-TMP-01": {"effective_to": "2026-09-30"}}
    )
    variant = load_registers(source_copy, provision_copy)
    chunk = {c.provision_id: c for c in variant.chunks}["PRV-SYN-TMP-01"]
    assert chunk.exclusion_reasons == ("NO_LONGER_EFFECTIVE",)
    assert CHUNKS["PRV-SYN-TMP-01"].exclusion_reasons == ()  # the canonical corpus is unchanged
