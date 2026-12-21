"""Contract validation and grounding eligibility for the two SYNTHETIC registers (pure, no I/O
beyond reading the files).

The only inputs are ``docs/regulatory_synthetic/SOURCE_REGISTER.csv`` and
``docs/regulatory_synthetic/PROVISION_REGISTER.csv``: an invented demonstration corpus. Every
identifier must carry the synthetic prefix (``SRC-SYN-`` / ``PRV-SYN-``); a row with any other
identifier is a contract violation, so this public version cannot load a real regulation by
accident. Nothing here downloads, infers or edits content: every value is copied from the
registers, and a provision is eligible as grounding only when every condition below can be checked
from the register fields and holds. A condition that cannot be checked (for example, an
``effective_from`` of ``PENDING``) excludes the provision.

Eligibility at the fixed demonstration date ``REGULATORY_REFERENCE_DATE`` (a server constant, not
a statement about any real regulation):

* provision ``used_as_grounding = true`` and its source ``used_as_grounding = true``;
* provision ``status_at_cutoff = IN_FORCE``;
* ``effective_from`` is an ISO date not after the reference date, and ``effective_to`` is empty
  or an ISO date not before it (the register records the last day in force);
* provision ``text_verification`` in ``VERIFIED_TEXT``/``VERIFIED_INDIRECT``;
* source ``verification_status`` in ``VERIFIED``/``VERIFIED_INDIRECT`` (never
  ``PENDING_VERIFICATION`` nor ``PARTIAL``);
* provision ``mvp_applicability`` is not ``BLOCKED``.

``normative_content`` holds the register's own synthetic summary of each provision, not a literal
transcription, so every chunk is ``registry_summary``. ``verified_literal`` exists in the schema
only so a literal text could be told apart if one were ever approved; none is loaded today.
"""

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

REGULATORY_REFERENCE_DATE = date(2026, 12, 18)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_CORPUS_DIR = REPOSITORY_ROOT / "docs" / "regulatory_synthetic"
SOURCE_REGISTER_PATH = SYNTHETIC_CORPUS_DIR / "SOURCE_REGISTER.csv"
PROVISION_REGISTER_PATH = SYNTHETIC_CORPUS_DIR / "PROVISION_REGISTER.csv"

SOURCE_COLUMNS = (
    "source_id",
    "short_name",
    "official_title",
    "issuer",
    "number",
    "resolution_date",
    "publication_date",
    "effective_from",
    "effective_to",
    "entity_scope",
    "mvp_applicability",
    "url_primary",
    "url_secondary",
    "version_read",
    "retrieved_at",
    "verification_status",
    "integrity_note",
    "used_as_grounding",
    "notes",
)
PROVISION_COLUMNS = (
    "provision_id",
    "source_id",
    "provision_ref",
    "regulatory_role",
    "normative_content",
    "subject_scope",
    "text_verification",
    "status_at_cutoff",
    "mvp_applicability",
    "effective_from",
    "effective_to",
    "effective_date_basis",
    "source_integrity",
    "evidence_url",
    "evidence_location",
    "used_as_grounding",
    "notes",
)

# Closed vocabularies: exactly the values the registers use today. A new value is a contract
# change that a person must review; ingestion stops instead of guessing its meaning.
SOURCE_VERIFICATION_STATUSES = frozenset(
    {"VERIFIED", "VERIFIED_INDIRECT", "PARTIAL", "PENDING_VERIFICATION"}
)
TEXT_VERIFICATION_STATUSES = frozenset({"VERIFIED_TEXT", "VERIFIED_INDIRECT", "PENDING"})
STATUSES_AT_CUTOFF = frozenset(
    {
        "IN_FORCE",
        "VIGENCIA_PENDIENTE",
        "SCHEDULED",
        "REPEALED",
        "PENDING_VERIFICATION",
        "RECITAL_EVIDENCE",
    }
)
PROVISION_APPLICABILITIES = frozenset({"APPLICABLE", "BLOCKED", "NOT_APPLICABLE", "CONTEXT_ONLY"})
EFFECTIVE_DATE_BASES = frozenset(
    {"NOT_APPLICABLE_RECITAL", "STATED_IN_SOURCE", "CALCULATED_FROM_PUBLICATION", "PENDING"}
)
SOURCE_INTEGRITIES = frozenset({"SYNTHETIC_DEMO", "PARTIAL"})
BOOLEAN_VALUES = {"true": True, "false": False}

GROUNDING_SOURCE_VERIFICATION = frozenset({"VERIFIED", "VERIFIED_INDIRECT"})
GROUNDING_TEXT_VERIFICATION = frozenset({"VERIFIED_TEXT", "VERIFIED_INDIRECT"})

CONTENT_TYPE_REGISTRY_SUMMARY = "registry_summary"
CONTENT_TYPE_VERIFIED_LITERAL = "verified_literal"
CONTENT_TYPES = (CONTENT_TYPE_REGISTRY_SUMMARY, CONTENT_TYPE_VERIFIED_LITERAL)

# Exclusion reasons, in the order they are evaluated and reported.
PROVISION_NOT_GROUNDING = "PROVISION_NOT_GROUNDING"
SOURCE_NOT_GROUNDING = "SOURCE_NOT_GROUNDING"
SOURCE_NOT_VERIFIED = "SOURCE_NOT_VERIFIED"
PROVISION_TEXT_NOT_VERIFIED = "PROVISION_TEXT_NOT_VERIFIED"
APPLICABILITY_BLOCKED = "APPLICABILITY_BLOCKED"
STATUS_NOT_IN_FORCE = "STATUS_NOT_IN_FORCE"
EFFECTIVE_FROM_NOT_VERIFIABLE = "EFFECTIVE_FROM_NOT_VERIFIABLE"
NOT_YET_EFFECTIVE = "NOT_YET_EFFECTIVE"
EFFECTIVE_TO_NOT_VERIFIABLE = "EFFECTIVE_TO_NOT_VERIFIABLE"
NO_LONGER_EFFECTIVE = "NO_LONGER_EFFECTIVE"
NOT_IN_CURRENT_REGISTER = "NOT_IN_CURRENT_REGISTER"  # set by ingestion on stale rows
EXCLUSION_REASONS = (
    PROVISION_NOT_GROUNDING,
    SOURCE_NOT_GROUNDING,
    SOURCE_NOT_VERIFIED,
    PROVISION_TEXT_NOT_VERIFIED,
    APPLICABILITY_BLOCKED,
    STATUS_NOT_IN_FORCE,
    EFFECTIVE_FROM_NOT_VERIFIABLE,
    NOT_YET_EFFECTIVE,
    EFFECTIVE_TO_NOT_VERIFIABLE,
    NO_LONGER_EFFECTIVE,
    NOT_IN_CURRENT_REGISTER,
)

SYNTHETIC_SOURCE_PREFIX = "SRC-SYN-"
SYNTHETIC_PROVISION_PREFIX = "PRV-SYN-"
SOURCE_ID_PATTERN = re.compile(r"^SRC-SYN-[A-Z0-9.-]+$")
PROVISION_ID_PATTERN = re.compile(r"^PRV-SYN-[A-Z0-9.-]+$")
_ISO_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
# Values the date columns may hold: an ISO date, PENDING, empty, or a reporting period such as
# INFO_2027-01 ("información de enero de 2027"), which is not a calendar date.
_DATE_FIELD = re.compile(r"^(|PENDING|[0-9]{4}-[0-9]{2}-[0-9]{2}|INFO_[0-9]{4}-[0-9]{2})$")


class RegisterContractError(ValueError):
    """A register does not match the expected contract. Nothing must be written."""


@dataclass(frozen=True)
class SourceEntry:
    source_id: str
    row: dict[str, str]
    used_as_grounding: bool
    source_controls_passed: bool
    url_primary: str | None
    content_sha256: str


@dataclass(frozen=True)
class ProvisionChunk:
    chunk_id: str
    provision_id: str
    source_id: str
    row: dict[str, str]
    content: str
    content_type: str
    used_as_grounding: bool
    effective_from_date: date | None
    effective_to_date: date | None
    evidence_url: str | None
    reference_date: date
    exclusion_reasons: tuple[str, ...]
    content_sha256: str

    @property
    def grounding_eligible(self) -> bool:
        return not self.exclusion_reasons


@dataclass(frozen=True)
class RegisterSnapshot:
    sources: tuple[SourceEntry, ...]
    chunks: tuple[ProvisionChunk, ...]
    source_register_sha256: str
    provision_register_sha256: str
    reference_date: date = REGULATORY_REFERENCE_DATE
    summary: dict[str, Any] = field(default_factory=dict)


def parse_iso_date(value: str) -> date | None:
    """The date for an ISO ``YYYY-MM-DD`` value; ``None`` for anything else (never guessed)."""
    if not _ISO_DATE.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _https_url(value: str) -> str | None:
    return value if value.startswith("https://") else None


def _sha256_json(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_register(path: Path, columns: tuple[str, ...]) -> tuple[list[dict[str, str]], str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RegisterContractError(f"{path.name}: cannot be read ({type(exc).__name__})") from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise RegisterContractError(f"{path.name}: not valid UTF-8") from None
    if text.startswith("\ufeff"):
        raise RegisterContractError(f"{path.name}: unexpected byte order mark")
    reader = csv.reader(text.splitlines())
    try:
        header = next(reader)
    except StopIteration:
        raise RegisterContractError(f"{path.name}: empty file") from None
    if tuple(header) != columns:
        raise RegisterContractError(f"{path.name}: columns differ from the expected contract")
    rows = []
    for line_number, values in enumerate(reader, start=2):
        if len(values) != len(columns):
            raise RegisterContractError(
                f"{path.name}: line {line_number} has {len(values)} fields, expected {len(columns)}"
            )
        rows.append(dict(zip(columns, values, strict=True)))
    if not rows:
        raise RegisterContractError(f"{path.name}: no data rows")
    return rows, hashlib.sha256(raw).hexdigest()


def _check_value(name: str, row_id: str, column: str, value: str, allowed) -> None:
    if value not in allowed:
        raise RegisterContractError(f"{name}: {row_id}: unexpected {column} value {value!r}")


def _check_date_field(name: str, row_id: str, column: str, value: str) -> None:
    if not _DATE_FIELD.fullmatch(value):
        raise RegisterContractError(f"{name}: {row_id}: unexpected {column} value {value!r}")
    if _ISO_DATE.fullmatch(value) and parse_iso_date(value) is None:
        raise RegisterContractError(f"{name}: {row_id}: invalid date in {column}: {value!r}")


def _validate_sources(rows: list[dict[str, str]]) -> None:
    name = SOURCE_REGISTER_PATH.name
    seen: set[str] = set()
    for row in rows:
        source_id = row["source_id"]
        if not SOURCE_ID_PATTERN.fullmatch(source_id):
            raise RegisterContractError(f"{name}: invalid source_id {source_id!r}")
        if source_id in seen:
            raise RegisterContractError(f"{name}: duplicate source_id {source_id}")
        seen.add(source_id)
        if any(value != value.strip() for value in row.values()):
            raise RegisterContractError(f"{name}: {source_id}: surrounding whitespace in a field")
        if not row["short_name"]:
            raise RegisterContractError(f"{name}: {source_id}: empty short_name")
        _check_value(name, source_id, "used_as_grounding", row["used_as_grounding"], BOOLEAN_VALUES)
        _check_value(
            name,
            source_id,
            "verification_status",
            row["verification_status"],
            SOURCE_VERIFICATION_STATUSES,
        )
        for column in ("resolution_date", "publication_date", "effective_from", "effective_to"):
            _check_date_field(name, source_id, column, row[column])


def _validate_provisions(rows: list[dict[str, str]], source_ids: set[str]) -> None:
    name = PROVISION_REGISTER_PATH.name
    seen: set[str] = set()
    for row in rows:
        provision_id = row["provision_id"]
        if not PROVISION_ID_PATTERN.fullmatch(provision_id):
            raise RegisterContractError(f"{name}: invalid provision_id {provision_id!r}")
        if provision_id in seen:
            raise RegisterContractError(f"{name}: duplicate provision_id {provision_id}")
        seen.add(provision_id)
        if any(value != value.strip() for value in row.values()):
            raise RegisterContractError(
                f"{name}: {provision_id}: surrounding whitespace in a field"
            )
        if row["source_id"] not in source_ids:
            raise RegisterContractError(
                f"{name}: {provision_id}: source_id {row['source_id']!r} is not in "
                f"{SOURCE_REGISTER_PATH.name}"
            )
        for column in ("provision_ref", "normative_content"):
            if not row[column]:
                raise RegisterContractError(f"{name}: {provision_id}: empty {column}")
        checks = (
            ("used_as_grounding", BOOLEAN_VALUES),
            ("text_verification", TEXT_VERIFICATION_STATUSES),
            ("status_at_cutoff", STATUSES_AT_CUTOFF),
            ("mvp_applicability", PROVISION_APPLICABILITIES),
            ("effective_date_basis", EFFECTIVE_DATE_BASES),
            ("source_integrity", SOURCE_INTEGRITIES),
        )
        for column, allowed in checks:
            _check_value(name, provision_id, column, row[column], allowed)
        for column in ("effective_from", "effective_to"):
            _check_date_field(name, provision_id, column, row[column])


def source_controls_passed(source_row: dict[str, str]) -> bool:
    return (
        source_row["used_as_grounding"] == "true"
        and source_row["verification_status"] in GROUNDING_SOURCE_VERIFICATION
    )


def exclusion_reasons(
    provision_row: dict[str, str],
    source_row: dict[str, str],
    reference_date: date = REGULATORY_REFERENCE_DATE,
) -> tuple[str, ...]:
    """Every reason the provision cannot ground an answer; empty when it is eligible."""
    reasons = []
    if provision_row["used_as_grounding"] != "true":
        reasons.append(PROVISION_NOT_GROUNDING)
    if source_row["used_as_grounding"] != "true":
        reasons.append(SOURCE_NOT_GROUNDING)
    if source_row["verification_status"] not in GROUNDING_SOURCE_VERIFICATION:
        reasons.append(SOURCE_NOT_VERIFIED)
    if provision_row["text_verification"] not in GROUNDING_TEXT_VERIFICATION:
        reasons.append(PROVISION_TEXT_NOT_VERIFIED)
    if provision_row["mvp_applicability"] == "BLOCKED":
        reasons.append(APPLICABILITY_BLOCKED)
    if provision_row["status_at_cutoff"] != "IN_FORCE":
        reasons.append(STATUS_NOT_IN_FORCE)
    effective_from = parse_iso_date(provision_row["effective_from"])
    if effective_from is None:
        reasons.append(EFFECTIVE_FROM_NOT_VERIFIABLE)
    elif effective_from > reference_date:
        reasons.append(NOT_YET_EFFECTIVE)
    if provision_row["effective_to"]:
        effective_to = parse_iso_date(provision_row["effective_to"])
        if effective_to is None:
            reasons.append(EFFECTIVE_TO_NOT_VERIFIABLE)
        elif effective_to < reference_date:
            reasons.append(NO_LONGER_EFFECTIVE)
    return tuple(reasons)


def _build_source(row: dict[str, str], register_sha256: str) -> SourceEntry:
    payload = {"row": row, "register_sha256": register_sha256}
    return SourceEntry(
        source_id=row["source_id"],
        row=row,
        used_as_grounding=BOOLEAN_VALUES[row["used_as_grounding"]],
        source_controls_passed=source_controls_passed(row),
        url_primary=_https_url(row["url_primary"]),
        content_sha256=_sha256_json(payload),
    )


def _build_chunk(
    row: dict[str, str], source_row: dict[str, str], register_sha256: str, reference_date: date
) -> ProvisionChunk:
    reasons = exclusion_reasons(row, source_row, reference_date)
    effective_to = parse_iso_date(row["effective_to"]) if row["effective_to"] else None
    payload = {
        "row": row,
        "content_type": CONTENT_TYPE_REGISTRY_SUMMARY,
        "reference_date": reference_date.isoformat(),
        "exclusion_reasons": list(reasons),
        "register_sha256": register_sha256,
    }
    return ProvisionChunk(
        chunk_id=f"CHK-{row['provision_id']}",
        provision_id=row["provision_id"],
        source_id=row["source_id"],
        row=row,
        content=row["normative_content"],
        content_type=CONTENT_TYPE_REGISTRY_SUMMARY,
        used_as_grounding=BOOLEAN_VALUES[row["used_as_grounding"]],
        effective_from_date=parse_iso_date(row["effective_from"]),
        effective_to_date=effective_to,
        evidence_url=_https_url(row["evidence_url"]),
        reference_date=reference_date,
        exclusion_reasons=reasons,
        content_sha256=_sha256_json(payload),
    )


def load_registers(
    source_path: Path = SOURCE_REGISTER_PATH,
    provision_path: Path = PROVISION_REGISTER_PATH,
    *,
    reference_date: date = REGULATORY_REFERENCE_DATE,
) -> RegisterSnapshot:
    """Read and validate both registers. Raises ``RegisterContractError`` on any deviation."""
    source_rows, source_sha = _read_register(source_path, SOURCE_COLUMNS)
    provision_rows, provision_sha = _read_register(provision_path, PROVISION_COLUMNS)
    _validate_sources(source_rows)
    sources_by_id = {row["source_id"]: row for row in source_rows}
    _validate_provisions(provision_rows, set(sources_by_id))

    sources = tuple(_build_source(row, source_sha) for row in source_rows)
    chunks = tuple(
        _build_chunk(row, sources_by_id[row["source_id"]], provision_sha, reference_date)
        for row in provision_rows
    )
    reason_counts = {
        reason: sum(reason in chunk.exclusion_reasons for chunk in chunks)
        for reason in EXCLUSION_REASONS
        if any(reason in chunk.exclusion_reasons for chunk in chunks)
    }
    summary = {
        "sources": len(sources),
        "sources_passing_controls": sum(s.source_controls_passed for s in sources),
        "provisions": len(chunks),
        "eligible": sum(c.grounding_eligible for c in chunks),
        "excluded": sum(not c.grounding_eligible for c in chunks),
        "excluded_by_reason": reason_counts,
        "grounding_true_but_excluded": {
            c.provision_id: list(c.exclusion_reasons)
            for c in chunks
            if c.used_as_grounding and not c.grounding_eligible
        },
    }
    return RegisterSnapshot(
        sources=sources,
        chunks=chunks,
        source_register_sha256=source_sha,
        provision_register_sha256=provision_sha,
        reference_date=reference_date,
        summary=summary,
    )
