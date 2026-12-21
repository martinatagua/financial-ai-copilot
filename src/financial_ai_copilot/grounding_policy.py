"""Deterministic grounding gate (decisions C-07 and C-08), with no I/O.

This module decides which retrieved provisions may ground a regulatory answer. It does not
retrieve, rank, search or interpret text, and it never reads the retrieval score: a lexical match
is not a licence to use a provision as grounding.

Pipeline (each stage can only narrow the previous one)::

    RETRIEVAL -> CLASSIFICATION -> ELIGIBILITY -> CITATION_VALIDATION -> GROUNDING_DECISION

* ``classify_provision`` resolves the use suitability of a retrieved provision (C-08).
* ``assess_grounding_candidate`` is the pre-citation eligibility gate: it returns a *candidate*
  only when every condition holds. Being a candidate is necessary, never sufficient.
* ``authorize_grounding`` is the final gate: a candidate is authorised only with a valid citation.

C-08 policy applied (``docs/GROUNDING_AND_ABSTENTION_POLICY.md``): only ``FOUNDATION_CANDIDATE``
can ground a conclusion. ``CONTEXT_ONLY``, ``NOT_APPLICABLE``, ``HUMAN_REVIEW_REQUIRED`` and
``BLOCKED`` never do. C-07 adds that, without an eligible foundation, the answer is an abstention,
and that it does not add contextual mentions to the answer. Where C-07 and C-08 could be read
differently (C-08 lets ``CONTEXT_ONLY`` and ``NOT_APPLICABLE`` be shown as context or as a limit
of application), the more restrictive reading is applied: nothing that is not authorised
grounding appears in a response. The statement of those limits would need a separate functional
specification.

The use suitability of each provision is governance data, not regulatory data and not benchmark
data. Its canonical source in this public version is
``docs/governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv``: a versioned register of *synthetic
demonstration scenarios* (``reference_type=SYNTHETIC_SCENARIO``). Its values are not approved
policy decisions and say nothing about any real regulation. It is read and strictly validated here;
the runtime never reads any evaluation artifact. A provision that is not in the register is
``UNCLASSIFIED`` and never grounds an answer.

A register row may also restrict the *scope* of the claims a provision can ground
(``grounding_scope``; the temporal-scope rule below). Being a ``FOUNDATION_CANDIDATE`` is then
not a licence of universal use: the provision becomes a candidate only for the matching
``claim_scope`` of the operation the server runs (``operations.py``; decisions D-01 to D-04). The
match is exact in both directions: the temporal operation admits only restricted rows and the
general one (or no operation) only unrestricted rows. The scope is never inferred from the text of
the query, from the retrieval score or from another source's authorisation; without a matching
scope the provision does not ground (``GROUNDING_SCOPE_NOT_MATCHED``). There is no claim
classifier in this project.
If the register cannot be read or does not validate, ``GroundingRegistryError`` is raised:
it is never turned into "no evidence" nor into a bypass.
"""

import csv
import hashlib
import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from financial_ai_copilot.regulatory_registry import RegisterSnapshot
from financial_ai_copilot.regulatory_retrieval import RetrievedProvision

POLICY_ID = "C07_C08_GROUNDING_POLICY_V1"

# Suitability categories (C-08). ``UNCLASSIFIED`` is an internal fail-closed value, not a category
# of the approved policy.
FOUNDATION_CANDIDATE = "FOUNDATION_CANDIDATE"
CONTEXT_ONLY = "CONTEXT_ONLY"
NOT_APPLICABLE = "NOT_APPLICABLE"
HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"
BLOCKED = "BLOCKED"
UNCLASSIFIED = "UNCLASSIFIED"
# From the least to the most restrictive; the stricter of two readings always prevails.
_RESTRICTIVENESS = (
    FOUNDATION_CANDIDATE,
    CONTEXT_ONLY,
    NOT_APPLICABLE,
    HUMAN_REVIEW_REQUIRED,
    BLOCKED,
)
# What the applicability stored with the chunk allows at most. It cannot grant more than the table.
_CEILING_BY_APPLICABILITY = {
    "APPLICABLE": FOUNDATION_CANDIDATE,
    "CONTEXT_ONLY": CONTEXT_ONLY,
    "NOT_APPLICABLE": NOT_APPLICABLE,
    "BLOCKED": BLOCKED,
}

# Reservation states of the suitability register. A closed reservation is not a licence: it only
# stops being an obstacle. ``PENDING_VERIFICATION`` and every other state is an obstacle.
RESERVATION_PENDING_VERIFICATION = "PENDING_VERIFICATION"
RESERVATION_ACCEPTED_CONDITIONAL = "ACCEPTED_CONDITIONAL"
RESERVATIONS_NOT_OBSTRUCTING = frozenset(
    {"NO_RESERVATION", RESERVATION_ACCEPTED_CONDITIONAL, "RESOLVED_APPROVED_FOR_REGISTRY_CLOSURE"}
)

# Reasons a provision is not a candidate (or not authorised). Stable identifiers for tests/traces.
CLASSIFICATION_MISSING = "CLASSIFICATION_MISSING"
APPLICABILITY_UNKNOWN = "APPLICABILITY_UNKNOWN"
SUITABILITY_CONTEXT_ONLY = "SUITABILITY_CONTEXT_ONLY"
SUITABILITY_NOT_APPLICABLE = "SUITABILITY_NOT_APPLICABLE"
SUITABILITY_HUMAN_REVIEW_REQUIRED = "SUITABILITY_HUMAN_REVIEW_REQUIRED"
SUITABILITY_BLOCKED = "SUITABILITY_BLOCKED"
RESERVATION_PENDING = "RESERVATION_PENDING_VERIFICATION"
RESERVATION_STATE_NOT_ALLOWED = "RESERVATION_STATE_NOT_ALLOWED"
IDENTITY_NOT_VERIFIABLE = "IDENTITY_NOT_VERIFIABLE"
CITATION_NOT_VALIDATED = "CITATION_NOT_VALIDATED"
CITATION_INVALID = "CITATION_INVALID"
_SUITABILITY_REASON = {
    CONTEXT_ONLY: SUITABILITY_CONTEXT_ONLY,
    NOT_APPLICABLE: SUITABILITY_NOT_APPLICABLE,
    HUMAN_REVIEW_REQUIRED: SUITABILITY_HUMAN_REVIEW_REQUIRED,
    BLOCKED: SUITABILITY_BLOCKED,
}
CONDITION_RESERVATION_ACCEPTED_CONDITIONAL = "RESERVATION_ACCEPTED_CONDITIONAL"

# Scope of grounding (temporal-scope rule). The register states it explicitly for each row: an empty
# value is invalid and is never read as "any scope".
GROUNDING_SCOPE_UNRESTRICTED = "UNRESTRICTED"
GROUNDING_SCOPE_TEMPORAL_VALIDITY_ONLY = "TEMPORAL_VALIDITY_ONLY"
GROUNDING_SCOPES = frozenset({GROUNDING_SCOPE_UNRESTRICTED, GROUNDING_SCOPE_TEMPORAL_VALIDITY_ONLY})
# Typed claim scopes. Neither a user nor a model supplies them: the server derives the scope from
# the operation it runs (``operations.py``) and nothing here infers it from text or from the score.
# ``GENERAL`` is also what an absent scope means (decision D-03); it never unlocks a restricted row.
CLAIM_SCOPE_GENERAL = "GENERAL"
CLAIM_SCOPE_TEMPORAL_VALIDITY = "TEMPORAL_VALIDITY"
CLAIM_SCOPES = frozenset({CLAIM_SCOPE_GENERAL, CLAIM_SCOPE_TEMPORAL_VALIDITY})
# The only claim scope that satisfies each grounding scope (decision D-04: the match is exact in
# both directions, so ``TEMPORAL_VALIDITY`` admits only restricted rows and ``GENERAL`` only
# unrestricted ones).
_CLAIM_SCOPE_FOR = {
    GROUNDING_SCOPE_UNRESTRICTED: CLAIM_SCOPE_GENERAL,
    GROUNDING_SCOPE_TEMPORAL_VALIDITY_ONLY: CLAIM_SCOPE_TEMPORAL_VALIDITY,
}
GROUNDING_SCOPE_NOT_MATCHED = "GROUNDING_SCOPE_NOT_MATCHED"


class GroundingRegistryError(ValueError):
    """The use-suitability register is missing, unreadable or invalid. Fail closed: never an
    abstention that hides the problem, never a bypass."""


@dataclass(frozen=True)
class ProvisionClassification:
    """Use suitability and reservation state of one provision (a synthetic scenario value)."""

    suitability: str
    reservation_status: str
    reserve_type: str
    reference_type: str = ""
    decision_reference: str = ""
    policy_version: str = ""
    grounding_scope: str = GROUNDING_SCOPE_UNRESTRICTED


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
# The single, explicit entry point of the gate's configuration: the canonical synthetic register.
# ``load_grounding_registry(path)`` and ``default_classification(path)`` accept another file (for
# example a temporary one in a test), but nothing in the runtime chooses a path from the request.
GROUNDING_REGISTER_PATH = (
    REPOSITORY_ROOT / "docs" / "governance" / "SYNTHETIC_PROVISION_USE_SUITABILITY.csv"
)
REGISTER_COLUMNS = (
    "provision_id",
    "use_suitability",
    "grounding_scope",
    "reservation_status",
    "reserve_type",
    "reference_type",
    "decision_reference",
    "policy_version",
    "effective_from",
    "effective_to",
)
REFERENCE_SYNTHETIC_SCENARIO = "SYNTHETIC_SCENARIO"
REFERENCE_TYPES = frozenset({REFERENCE_SYNTHETIC_SCENARIO})
# The restricted (temporal) grounding scope exists for exactly one synthetic scenario: the
# provision that the ``REGULATORY_EFFECTIVE_DATE`` demonstration targets. A row may carry the
# restricted scope only if it cites this scenario, and may cite it only with that scope.
SCENARIO_TEMPORAL_SCOPE = "synthetic:SCN-TEMPORAL-SCOPE"
TEMPORAL_SCOPE_PROVISION = "PRV-SYN-TMP-01"
RESERVATION_STATUSES = frozenset(
    {
        *RESERVATIONS_NOT_OBSTRUCTING,
        RESERVATION_PENDING_VERIFICATION,
        "HUMAN_REVIEW_REQUIRED_RETAINED",
        "NOT_APPLICABLE_RETAINED",
    }
)
_PROVISION_ID = re.compile(r"^PRV-SYN-[A-Z0-9.-]+$")
_SCENARIO_REFERENCE = re.compile(r"^synthetic:SCN-[A-Z0-9-]+$")
_ISO_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


@dataclass(frozen=True)
class GroundingRegistry:
    classification: Mapping[str, ProvisionClassification]
    sha256: str
    policy_versions: tuple[str, ...]


def _fail(row_number: int, message: str) -> GroundingRegistryError:
    return GroundingRegistryError(f"grounding register, row {row_number}: {message}")


def _check_date(row_number: int, column: str, value: str) -> None:
    try:
        if not _ISO_DATE.match(value):
            raise ValueError
        date.fromisoformat(value)
    except ValueError:
        raise _fail(row_number, f"{column} is not an ISO date") from None


def _check_references(row_number: int, row: Mapping[str, str]) -> None:
    references = row["decision_reference"].split(";")
    if any(not r for r in references):
        raise _fail(row_number, "empty scenario reference")
    if not all(_SCENARIO_REFERENCE.match(r) for r in references):
        raise _fail(row_number, "unrecognised scenario reference")
    # The restricted scope and its scenario go together, and only for the temporal target.
    restricted = row["grounding_scope"] != GROUNDING_SCOPE_UNRESTRICTED
    cites_temporal = SCENARIO_TEMPORAL_SCOPE in references
    if restricted != cites_temporal:
        raise _fail(row_number, "grounding scope and the temporal-scope scenario do not match")
    if cites_temporal and not (
        row["provision_id"] == TEMPORAL_SCOPE_PROVISION
        and row["grounding_scope"] == GROUNDING_SCOPE_TEMPORAL_VALIDITY_ONLY
        and row["use_suitability"] == FOUNDATION_CANDIDATE
    ):
        raise _fail(row_number, "the temporal-scope scenario does not apply to this row")


def _check_version_history(
    closed: Mapping[str, list[tuple[str, str, int]]], opened: Mapping[str, tuple[str, int]]
) -> None:
    """Closed versions of a provision never overlap each other nor the open one.

    ``effective_to`` is the last day a version was in force (inclusive): the next version starts
    on a later date. A violation is an error, never a silent choice between two versions.
    """
    for provision_id, versions in closed.items():
        ordered = sorted(versions)
        for (_, previous_to, _), (next_from, _, number) in itertools.pairwise(ordered):
            if next_from <= previous_to:
                raise _fail(number, f"overlapping versions of {provision_id}")
        if provision_id in opened:
            start, number = opened[provision_id]
            if start <= ordered[-1][1]:
                raise _fail(number, f"open version of {provision_id} overlaps a closed one")


def parse_grounding_register(raw: bytes) -> GroundingRegistry:
    """Strict parser of the register. Any deviation raises ``GroundingRegistryError``."""
    try:
        reader = csv.DictReader(raw.decode("utf-8").splitlines())
        rows = list(reader)
        header = tuple(reader.fieldnames or ())
    except (UnicodeDecodeError, csv.Error) as exc:
        raise GroundingRegistryError(
            f"grounding register unreadable ({type(exc).__name__})"
        ) from exc
    if header != REGISTER_COLUMNS:
        raise GroundingRegistryError("grounding register: unexpected columns")
    if not rows:
        raise GroundingRegistryError("grounding register: no rows")
    table: dict[str, ProvisionClassification] = {}
    versions: set[str] = set()
    closed: dict[str, list[tuple[str, str, int]]] = {}
    opened: dict[str, tuple[str, int]] = {}
    for number, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise _fail(number, "malformed row")
        if not _PROVISION_ID.match(row["provision_id"]):
            raise _fail(number, "invalid provision_id")
        if row["use_suitability"] not in _RESTRICTIVENESS:
            raise _fail(number, "unknown use_suitability")
        if row["grounding_scope"] not in GROUNDING_SCOPES:
            raise _fail(number, "unknown grounding_scope")
        if row["reservation_status"] not in RESERVATION_STATUSES:
            raise _fail(number, "unknown reservation_status")
        if not row["reserve_type"]:
            raise _fail(number, "empty reserve_type")
        if row["reference_type"] not in REFERENCE_TYPES:
            raise _fail(number, "unknown reference_type")
        _check_references(number, row)
        if not row["policy_version"]:
            raise _fail(number, "empty policy_version")
        _check_date(number, "effective_from", row["effective_from"])
        if row["effective_to"]:
            _check_date(number, "effective_to", row["effective_to"])
            if row["effective_to"] < row["effective_from"]:  # ISO dates compare as text
                raise _fail(number, "effective_to precedes effective_from")
            # A closed version is kept for traceability only: it is never applied.
            closed.setdefault(row["provision_id"], []).append(
                (row["effective_from"], row["effective_to"], number)
            )
            continue
        if row["provision_id"] in table:
            raise _fail(number, "duplicate provision_id")
        opened[row["provision_id"]] = (row["effective_from"], number)
        versions.add(row["policy_version"])
        table[row["provision_id"]] = ProvisionClassification(
            row["use_suitability"],
            row["reservation_status"],
            row["reserve_type"],
            row["reference_type"],
            row["decision_reference"],
            row["policy_version"],
            row["grounding_scope"],
        )
    _check_version_history(closed, opened)
    return GroundingRegistry(table, hashlib.sha256(raw).hexdigest(), tuple(sorted(versions)))


def load_grounding_registry(path: Path | None = None) -> GroundingRegistry:
    """Read and validate a suitability register (the canonical synthetic one by default).

    A missing, unreadable or invalid file raises ``GroundingRegistryError``; there is no fallback
    to another file and no empty default."""
    target = GROUNDING_REGISTER_PATH if path is None else Path(path)
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise GroundingRegistryError(
            f"grounding register not readable ({type(exc).__name__})"
        ) from exc
    return parse_grounding_register(raw)


@cache
def _registry_for(path: Path) -> GroundingRegistry:
    return load_grounding_registry(path)


def default_classification(path: Path | None = None) -> Mapping[str, ProvisionClassification]:
    """Classification from the canonical register. Errors are never cached nor swallowed."""
    return _registry_for(GROUNDING_REGISTER_PATH if path is None else Path(path)).classification


def check_registry_consistency(
    classification: Mapping[str, ProvisionClassification], snapshot: RegisterSnapshot
) -> None:
    """Cross-check the suitability register against the provision register (referential integrity).

    Every classified provision must exist in the provision register, and the stored applicability
    may only restrict: a ``CONTEXT_ONLY``, ``NOT_APPLICABLE`` or ``BLOCKED`` provision cannot be
    classified more permissively than its register row. Raises ``GroundingRegistryError``.
    """
    chunks = {c.provision_id: c for c in snapshot.chunks}
    for provision_id, entry in classification.items():
        chunk = chunks.get(provision_id)
        if chunk is None:
            raise GroundingRegistryError("a classified provision is not in the provision register")
        ceiling = _CEILING_BY_APPLICABILITY.get(chunk.row["mvp_applicability"])
        if ceiling is None or _most_restrictive(entry.suitability, ceiling) != entry.suitability:
            raise GroundingRegistryError(
                "a classification is more permissive than the stored applicability"
            )


class GroundingDecision(BaseModel):
    """What the gate decided about one retrieved provision, with the reasons."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provision_id: str
    source_id: str
    category: str
    reservation_status: str | None
    reserve_type: str | None
    candidate: bool
    authorized: bool
    reasons: tuple[str, ...]
    conditions: tuple[str, ...]
    policy_version: str | None = None
    grounding_scope: str | None = None
    claim_scope: str | None = None


def _scope_matched(entry: ProvisionClassification, claim_scope: object) -> bool:
    """Whether the claim scope of the operation satisfies the row's grounding scope (D-03, D-04).

    An absent scope (``None``) is ``GENERAL``. The match is exact: ``GENERAL`` admits only
    ``UNRESTRICTED`` rows and ``TEMPORAL_VALIDITY`` only ``TEMPORAL_VALIDITY_ONLY`` rows. Fails
    closed: an unknown grounding scope, or an unknown or non-string claim scope, never matches."""
    required = _CLAIM_SCOPE_FOR.get(entry.grounding_scope)
    effective = CLAIM_SCOPE_GENERAL if claim_scope is None else claim_scope
    return required is not None and isinstance(effective, str) and effective == required


def _most_restrictive(first: str, second: str) -> str:
    return max(first, second, key=_RESTRICTIVENESS.index)


def classify_provision(
    result: RetrievedProvision,
    classification: Mapping[str, ProvisionClassification] | None = None,
) -> str:
    """Use suitability of a retrieved provision. The stricter of the table and the stored
    applicability wins; anything that cannot be resolved is ``UNCLASSIFIED``."""
    if classification is None:
        classification = default_classification()
    ceiling = _CEILING_BY_APPLICABILITY.get(result.mvp_applicability)
    if ceiling == BLOCKED:
        return BLOCKED
    entry = classification.get(result.provision_id)
    if entry is None or entry.suitability not in _RESTRICTIVENESS or ceiling is None:
        return UNCLASSIFIED
    return _most_restrictive(entry.suitability, ceiling)


def assess_grounding_candidate(
    result: RetrievedProvision,
    *,
    evidence_failures: Sequence[str] = (),
    classification: Mapping[str, ProvisionClassification] | None = None,
    claim_scope: str | None = None,
) -> GroundingDecision:
    """Pre-citation eligibility gate. ``candidate`` is True only if every check holds.

    ``evidence_failures`` are the validity, eligibility and source-control failures found by the
    evidence checks; any of them removes the candidate. The retrieval rank is never read.

    ``claim_scope`` is the typed scope of the operation the server runs (derived from the operation
    registry, never from text, a user, a model or the score); ``None`` means ``GENERAL``. It
    must match the row's ``grounding_scope`` exactly (decision D-04): ``GENERAL`` admits only
    ``UNRESTRICTED`` rows and ``TEMPORAL_VALIDITY`` only ``TEMPORAL_VALIDITY_ONLY`` rows.
    """
    if classification is None:
        classification = default_classification()
    category = classify_provision(result, classification)
    entry = classification.get(result.provision_id)
    reasons: list[str] = []
    if category == UNCLASSIFIED:
        reasons.append(
            APPLICABILITY_UNKNOWN
            if result.mvp_applicability not in _CEILING_BY_APPLICABILITY
            else CLASSIFICATION_MISSING
        )
    elif category != FOUNDATION_CANDIDATE:
        reasons.append(_SUITABILITY_REASON[category])
    if entry is not None and entry.reservation_status not in RESERVATIONS_NOT_OBSTRUCTING:
        reasons.append(
            RESERVATION_PENDING
            if entry.reservation_status == RESERVATION_PENDING_VERIFICATION
            else RESERVATION_STATE_NOT_ALLOWED
        )
    if entry is not None and not _scope_matched(entry, claim_scope):
        reasons.append(GROUNDING_SCOPE_NOT_MATCHED)
    if not (
        result.source_id
        and result.provision_id
        and result.source_short_name
        and result.chunk_id == f"CHK-{result.provision_id}"
    ):
        reasons.append(IDENTITY_NOT_VERIFIABLE)
    reasons.extend(evidence_failures)
    conditions = (
        (CONDITION_RESERVATION_ACCEPTED_CONDITIONAL,)
        if entry is not None and entry.reservation_status == RESERVATION_ACCEPTED_CONDITIONAL
        else ()
    )
    return GroundingDecision(
        provision_id=result.provision_id,
        source_id=result.source_id,
        category=category,
        reservation_status=entry.reservation_status if entry else None,
        reserve_type=entry.reserve_type if entry else None,
        candidate=not reasons,
        authorized=False,
        reasons=tuple(dict.fromkeys(reasons)),
        conditions=conditions,
        policy_version=(entry.policy_version or None) if entry else None,
        grounding_scope=entry.grounding_scope if entry else None,
        claim_scope=claim_scope if isinstance(claim_scope, str) else None,
    )


# How a source that cannot ground an answer may still be shown next to a valid grounding (C-08).
ROLE_CONTEXT_ONLY = "CONTEXT_ONLY"
ROLE_APPLICABILITY_LIMIT = "APPLICABILITY_LIMIT_ONLY"
_SUPPORT_ROLE = {CONTEXT_ONLY: ROLE_CONTEXT_ONLY, NOT_APPLICABLE: ROLE_APPLICABILITY_LIMIT}


def support_role(decision: GroundingDecision) -> str | None:
    """Role in which a non-grounding source may be shown, or ``None`` when it must not appear.

    Only ``CONTEXT_ONLY`` (as context) and ``NOT_APPLICABLE`` (as a limit of application) with a
    verifiable identity. ``HUMAN_REVIEW_REQUIRED``, pending reservations, ``BLOCKED`` and
    unclassified provisions are never shown. The caller must show these roles only when at least
    one source is authorised grounding (C-07: no contextual content without a foundation).
    """
    role = _SUPPORT_ROLE.get(decision.category)
    if role is None or decision.candidate:
        return None
    expected = {_SUITABILITY_REASON[decision.category]}
    if decision.category == NOT_APPLICABLE:  # its retained reservation state is part of the class
        expected.add(RESERVATION_STATE_NOT_ALLOWED)
    return role if set(decision.reasons) <= expected else None


def authorize_grounding(
    decision: GroundingDecision, *, citation_valid: bool | None
) -> GroundingDecision:
    """Final gate: a candidate becomes authorised grounding only with a valid citation.

    ``citation_valid`` is ``None`` when no citation was validated for it, which is not a pass.
    """
    if not decision.candidate:
        return decision
    if citation_valid is True:
        return decision.model_copy(update={"authorized": True})
    reason = CITATION_NOT_VALIDATED if citation_valid is None else CITATION_INVALID
    return decision.model_copy(update={"authorized": False, "reasons": (*decision.reasons, reason)})


def grounding_record(
    decisions: Sequence[GroundingDecision],
    *,
    abstention_reason: str | None,
) -> dict[str, Any]:
    """Server-side separation of the retrieved documents (identifiers only, never text).

    Every retrieved provision appears in exactly one of ``context_only_sources``,
    ``not_applicable_sources``, ``review_required_sources``, ``excluded_sources`` or
    ``foundation_candidates``; ``validated_grounding_sources`` is a subset of the last.
    """
    review = {
        d.provision_id
        for d in decisions
        if not d.candidate
        and (d.category == HUMAN_REVIEW_REQUIRED or RESERVATION_PENDING in d.reasons)
    }

    def ids(predicate) -> list[str]:
        return [d.provision_id for d in decisions if predicate(d)]

    def is_context(d: GroundingDecision) -> bool:
        return not d.candidate and d.category == CONTEXT_ONLY and d.provision_id not in review

    def is_not_applicable(d: GroundingDecision) -> bool:
        return not d.candidate and d.category == NOT_APPLICABLE and d.provision_id not in review

    classified = {
        d.provision_id
        for d in decisions
        if d.candidate or is_context(d) or is_not_applicable(d) or d.provision_id in review
    }
    return {
        "policy": POLICY_ID,
        "retrieved_documents": [d.provision_id for d in decisions],
        "foundation_candidates": ids(lambda d: d.candidate),
        "validated_grounding_sources": ids(lambda d: d.authorized),
        "context_only_sources": ids(is_context),
        "not_applicable_sources": ids(is_not_applicable),
        "review_required_sources": ids(lambda d: d.provision_id in review),
        "excluded_sources": ids(lambda d: d.provision_id not in classified),
        "abstention_required": abstention_reason is not None,
        "abstention_reason": abstention_reason,
        "decisions": [d.model_dump(mode="json") for d in decisions],
    }


def non_grounding_source_counts(grounding: Mapping[str, Any] | None) -> dict[str, int]:
    """Counts only, by category, of the retrieved sources that were not authorised as grounding.

    Whether a ``CONTEXT_ONLY`` or ``NOT_APPLICABLE`` source is also shown depends on the answer
    (C-07/C-08: only next to a valid grounding); ``HUMAN_REVIEW_REQUIRED``, pending reservations,
    ``BLOCKED`` and unclassified sources are never named nor reproduced.
    """
    keys = {
        "CONTEXT_ONLY": "context_only_sources",
        "NOT_APPLICABLE": "not_applicable_sources",
        "REVIEW_REQUIRED": "review_required_sources",
        "EXCLUDED": "excluded_sources",
    }
    source = grounding or {}
    return {label: len(source.get(key, ())) for label, key in keys.items()}
