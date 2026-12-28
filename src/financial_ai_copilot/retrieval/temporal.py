"""Validity of the internal policies at an explicit date chosen by the server.

A ``TemporalContext`` is built from the server clock, a server parameter or the frozen benchmark.
No retrieved text and no document can build or change one. Only internal policies have a validity
interval: the documents of a credit file are never filtered by date.

A policy without ``effective_from`` is never considered in force. Two versions of one policy that
apply at the same time are reported as CONFLICTING: none is chosen. A version that is in review,
blocked or fails the integrity check still counts for validity and conflicts, but is never searched:
"there is a policy and it cannot be used" is not "there is no policy".
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from itertools import combinations

POLICY_TYPE = "INTERNAL_POLICY"
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


class TemporalMode(StrEnum):
    CURRENT = "CURRENT"  # the date of the server
    AS_OF = "AS_OF"  # an explicit past or future date
    ALL_VERSIONS = "ALL_VERSIONS"  # every version, each labelled at the reference date


class ValidityStatus(StrEnum):
    IN_FORCE = "IN_FORCE"
    EXPIRED = "EXPIRED"
    FUTURE = "FUTURE"
    UNDATED = "UNDATED"  # no effective_from
    CONFLICTING = "CONFLICTING"  # overlaps another version of the same policy
    NOT_APPLICABLE = "NOT_APPLICABLE"  # not a policy


class PolicyStatus(StrEnum):
    APPLICABLE = "APPLICABLE"
    NO_APPLICABLE_POLICY = "NO_APPLICABLE_POLICY"  # no version in force at the reference date
    CONFLICTING_POLICY_VERSIONS = "CONFLICTING_POLICY_VERSIONS"
    # A version is in force and cannot be used.
    POLICY_UNDER_REVIEW = "POLICY_UNDER_REVIEW"
    POLICY_BLOCKED = "POLICY_BLOCKED"
    POLICY_INTEGRITY_MISMATCH = "POLICY_INTEGRITY_MISMATCH"
    # What the query asks about time does not fit the applied context (temporal_signal).
    TEMPORAL_CONTEXT_REQUIRED = "TEMPORAL_CONTEXT_REQUIRED"
    AMBIGUOUS = "AMBIGUOUS"
    MISMATCH = "MISMATCH"


class Availability(StrEnum):
    AVAILABLE = "AVAILABLE"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    BLOCKED = "BLOCKED"
    INTEGRITY_MISMATCH = "INTEGRITY_MISMATCH"


# When several versions in force cannot be used, the first of these names the status.
_UNAVAILABLE_STATUS = (
    (Availability.INTEGRITY_MISMATCH, PolicyStatus.POLICY_INTEGRITY_MISMATCH),
    (Availability.BLOCKED, PolicyStatus.POLICY_BLOCKED),
    (Availability.NEEDS_REVIEW, PolicyStatus.POLICY_UNDER_REVIEW),
)


def parse_date(value: str) -> date:
    """Strict ``YYYY-MM-DD``."""
    if not isinstance(value, str) or not _ISO.fullmatch(value):
        raise ValueError("a date is written as YYYY-MM-DD")
    return date.fromisoformat(value)


@dataclass(frozen=True)
class TemporalContext:
    """The date policies are judged at. ``reference_date`` is the as-of date in AS_OF.

    ``anchor_date`` is the server's today, which "hace seis meses" counts from. In CURRENT and
    ALL_VERSIONS it is the reference date; an AS_OF date never moves it."""

    mode: TemporalMode
    reference_date: date
    origin: str  # SERVER_CLOCK | SERVER_PARAMETER | BENCHMARK
    anchor_date: date | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", TemporalMode(self.mode))
        if type(self.reference_date) is not date:  # not a text, nor a datetime
            raise TypeError("reference_date must be a date")
        if self.mode is not TemporalMode.AS_OF:
            object.__setattr__(self, "anchor_date", self.reference_date)
        elif self.anchor_date is None:
            object.__setattr__(self, "anchor_date", date.today())
        if type(self.anchor_date) is not date:
            raise TypeError("anchor_date must be a date")

    @classmethod
    def current(cls, today: date | None = None) -> "TemporalContext":
        return cls(TemporalMode.CURRENT, today or date.today(), "SERVER_CLOCK")

    @classmethod
    def as_of(cls, value: date | str, today: date | None = None) -> "TemporalContext":
        day = parse_date(value) if isinstance(value, str) else value
        return cls(TemporalMode.AS_OF, day, "SERVER_PARAMETER", today)

    @classmethod
    def all_versions(cls, today: date | None = None) -> "TemporalContext":
        return cls(TemporalMode.ALL_VERSIONS, today or date.today(), "SERVER_CLOCK")

    def record(self) -> dict[str, str]:
        record = {
            "mode": self.mode.value,
            "reference_date": self.reference_date.isoformat(),
            "origin": self.origin,
        }
        if self.mode is TemporalMode.AS_OF:  # otherwise the anchor is the reference date
            record["anchor_date"] = self.anchor_date.isoformat()
        return record


@dataclass(frozen=True)
class PolicyVersion:
    document_id: str
    document_version: str
    effective_from: date | None
    effective_to: date | None  # inclusive; None: open
    availability: Availability = Availability.AVAILABLE


def validity_of(
    effective_from: date | None, effective_to: date | None, reference: date
) -> ValidityStatus:
    """Both ends of the interval are inclusive. The same rule as the SQL filter."""
    if effective_from is None:
        return ValidityStatus.UNDATED
    if effective_from > reference:
        return ValidityStatus.FUTURE
    if effective_to is not None and effective_to < reference:
        return ValidityStatus.EXPIRED
    return ValidityStatus.IN_FORCE


def _overlap(one: PolicyVersion, other: PolicyVersion) -> bool:
    if one.effective_from is None or other.effective_from is None:
        return False
    return one.effective_from <= (other.effective_to or date.max) and other.effective_from <= (
        one.effective_to or date.max
    )


@dataclass(frozen=True)
class PolicyAssessment:
    status: PolicyStatus
    validity: dict[tuple[str, str], ValidityStatus] = field(default_factory=dict)
    searchable: tuple[PolicyVersion, ...] = ()  # in the temporal scope and available
    excluded: tuple[PolicyVersion, ...] = ()  # outside the temporal scope
    unavailable: tuple[PolicyVersion, ...] = ()  # in the temporal scope and not usable

    @property
    def versions_in_scope(self) -> set[str]:
        return {v.document_version for v in (*self.searchable, *self.unavailable)}

    @property
    def superseded(self) -> bool:
        """Whether a later version replaces one that the context covers."""
        return any(
            later.document_id == covered.document_id
            and later.effective_from is not None
            and covered.effective_from is not None
            and later.effective_from > covered.effective_from
            for covered in (*self.searchable, *self.unavailable)
            for later in self.excluded
        )

    def record(self) -> dict[str, object]:
        def describe(version: PolicyVersion) -> dict[str, str | None]:
            key = (version.document_id, version.document_version)
            return {
                "document_id": version.document_id,
                "version": version.document_version,
                "effective_from": _text(version.effective_from),
                "effective_to": _text(version.effective_to),
                "validity_status": self.validity[key].value,
                "availability": version.availability.value,
            }

        return {
            "status": self.status.value,
            "searched_versions": [describe(v) for v in self.searchable],
            "excluded_versions": [describe(v) for v in self.excluded],
            "unavailable_versions": [describe(v) for v in self.unavailable],
        }


def _text(value: date | None) -> str | None:
    return value.isoformat() if value else None


def assess_policies(
    versions: Sequence[PolicyVersion], temporal: TemporalContext
) -> PolicyAssessment:
    """What applies at the reference date, computed over the documents, not over text matches.

    CURRENT and AS_OF report a conflict when two versions of a policy are in force that day;
    ALL_VERSIONS when the intervals of two of them overlap at any time. Versions that cannot be
    used take part in both."""
    reference = temporal.reference_date
    everything = temporal.mode is TemporalMode.ALL_VERSIONS
    validity = {
        (v.document_id, v.document_version): validity_of(
            v.effective_from, v.effective_to, reference
        )
        for v in versions
    }
    in_force = [
        v
        for v in versions
        if validity[v.document_id, v.document_version] is ValidityStatus.IN_FORCE
    ]
    conflicting = set()
    for one, other in combinations(versions if everything else in_force, 2):
        if one.document_id == other.document_id and _overlap(one, other):
            conflicting |= {
                (one.document_id, one.document_version),
                (other.document_id, other.document_version),
            }
    validity.update(dict.fromkeys(conflicting, ValidityStatus.CONFLICTING))
    blocking = {v.availability for v in in_force}
    if conflicting:
        status = PolicyStatus.CONFLICTING_POLICY_VERSIONS
    elif found := [s for availability, s in _UNAVAILABLE_STATUS if availability in blocking]:
        status = found[0]
    elif in_force:
        status = PolicyStatus.APPLICABLE
    else:
        status = PolicyStatus.NO_APPLICABLE_POLICY
    scope = list(versions) if everything else in_force
    return PolicyAssessment(
        status,
        validity,
        searchable=tuple(v for v in scope if v.availability is Availability.AVAILABLE),
        excluded=tuple(v for v in versions if v not in scope),
        unavailable=tuple(v for v in scope if v.availability is not Availability.AVAILABLE),
    )
