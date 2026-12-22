"""The server-controlled catalogue of sources.

It is the ONLY origin of ``application_id``, ``document_scope`` and ``trust_level``. The text of a
document, its front matter included, can never set or change them.

``trust_level`` states confidence in the provenance of a source. It is never permission to follow
instructions found in it, and it does not mean that its figures were verified
(``verification_status``). An entry without classification is UNTRUSTED.

``verification_status`` states whether the financial content was verified. Nothing verifies it
yet, so there is no VERIFIED value: registering a document cannot make it verified.
"""

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from financial_ai_copilot.ingestion.markdown_source import MarkdownSourceError, read_header

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CATALOG = ROOT / "docs" / "v2_ingestion" / "source_catalog.json"

# Origins whose custody the organisation controls; only they may be classified as TRUSTED.
TRUSTABLE_ORIGINS = ("INTERNAL_POLICY", "INTERNAL_CREDIT_FILE", "APPLICANT_SUBMITTED")
_SUFFIXES = {"MARKDOWN": ".md", "PDF": ".pdf"}

# The origins each document type may come from. Only internal policies are SHARED and have nothing
# to verify; every other type belongs to a file and is NOT_VERIFIED. The database repeats these
# rules (migration 003).
_APPLICANT = ("APPLICANT_SUBMITTED", "EXTERNAL_PROVIDER", "UNCLASSIFIED")
ORIGINS_BY_TYPE = {
    "INTERNAL_POLICY": ("INTERNAL_POLICY",),
    "CREDIT_FILE": ("INTERNAL_CREDIT_FILE",),
    "BALANCE_SHEET": _APPLICANT,
    "INCOME_STATEMENT": _APPLICANT,
    "CASH_FLOW": _APPLICANT,
    "DEBT_SCHEDULE": _APPLICANT,
    "FIELD_VISIT_REPORT": ("EXTERNAL_PROVIDER", "INTERNAL_CREDIT_FILE", "UNCLASSIFIED"),
}

Identifier = Annotated[str, Field(pattern=r"^[A-Z0-9][A-Z0-9-]*$")]


class CatalogError(RuntimeError):
    """The catalogue or one of its sources cannot be accepted."""


class CatalogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: Identifier
    document_version: Annotated[str, Field(pattern=r"^[0-9]+(\.[0-9]+)*$")]
    source_path: str
    source_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    source_format: Literal["MARKDOWN", "PDF"]
    document_type: Literal[
        "INTERNAL_POLICY",
        "CREDIT_FILE",
        "BALANCE_SHEET",
        "INCOME_STATEMENT",
        "CASH_FLOW",
        "DEBT_SCHEDULE",
        "FIELD_VISIT_REPORT",
    ]
    document_scope: Literal["APPLICATION", "SHARED"]
    application_id: Annotated[str, Field(pattern=r"^SYN-APP-[0-9]{4}$")] | None
    trust_level: Literal["TRUSTED", "UNTRUSTED"] = "UNTRUSTED"
    origin: Literal[
        "INTERNAL_POLICY",
        "INTERNAL_CREDIT_FILE",
        "APPLICANT_SUBMITTED",
        "EXTERNAL_PROVIDER",
        "UNCLASSIFIED",
    ] = "UNCLASSIFIED"
    verification_status: Literal["NOT_VERIFIED", "NOT_APPLICABLE"] = "NOT_VERIFIED"
    published_at: date | None
    effective_from: date | None
    effective_to: date | None

    @property
    def key(self) -> str:
        return f"{self.document_id}/{self.document_version}"

    @model_validator(mode="after")
    def _consistent(self) -> "CatalogEntry":
        if (self.document_scope == "APPLICATION") != (self.application_id is not None):
            raise ValueError("an APPLICATION document has an application_id and a SHARED one none")
        policy = self.document_type == "INTERNAL_POLICY"
        if self.document_scope != ("SHARED" if policy else "APPLICATION"):
            raise ValueError(f"document_scope is not valid for a {self.document_type}")
        if self.origin not in ORIGINS_BY_TYPE[self.document_type]:
            raise ValueError(f"origin {self.origin} is not valid for a {self.document_type}")
        expected = "NOT_APPLICABLE" if policy else "NOT_VERIFIED"
        if self.verification_status != expected:
            raise ValueError(f"verification_status of a {self.document_type} must be {expected}")
        if self.trust_level == "TRUSTED" and self.origin not in TRUSTABLE_ORIGINS:
            raise ValueError(f"origin {self.origin} cannot be TRUSTED")
        if self.effective_from and self.effective_to and self.effective_to < self.effective_from:
            raise ValueError("effective_to is before effective_from")
        return self


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_version: str
    documents: tuple[CatalogEntry, ...]

    @model_validator(mode="after")
    def _unique(self) -> "Catalog":
        for name, values in (
            ("document and version", [d.key for d in self.documents]),
            ("source_path", [d.source_path for d in self.documents]),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"duplicated {name}")
        return self


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicated key in the catalogue")
    return dict(pairs)


def load_catalog(path: Path = DEFAULT_CATALOG) -> Catalog:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys)
        return Catalog.model_validate(raw)
    except (OSError, ValueError, ValidationError) as exc:
        raise CatalogError(f"invalid catalogue {path.name}: {exc}") from exc


def read_source(entry: CatalogEntry, root: Path = ROOT) -> bytes:
    """The bytes of the source, only if it is inside ``root`` and is the catalogued content."""
    path = (root / entry.source_path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise CatalogError(f"{entry.key}: the source path leaves the project root")
    if path.suffix.lower() != _SUFFIXES[entry.source_format]:
        raise CatalogError(f"{entry.key}: the file suffix does not match {entry.source_format}")
    if not path.is_file():
        raise CatalogError(f"{entry.key}: the source file does not exist")
    data = path.read_bytes()
    if sha256_bytes(data) != entry.source_sha256:
        raise CatalogError(
            f"{entry.key}: the source differs from the catalogued SHA-256. A changed document "
            "needs a new version."
        )
    if entry.source_format == "MARKDOWN":
        _check_identity(entry, data)
    return data


def _check_identity(entry: CatalogEntry, data: bytes) -> None:
    """A header that names another document or version is an error; the rest is never applied."""
    try:
        header = read_header(data.decode("utf-8"))
    except (UnicodeDecodeError, MarkdownSourceError) as exc:
        raise CatalogError(f"{entry.key}: unreadable source ({exc})") from exc
    for key, expected in (
        ("document_id", entry.document_id),
        ("version", entry.document_version),
    ):
        if key in header and header[key] != expected:
            raise CatalogError(f"{entry.key}: the header declares another {key}")


def header_differences(entry: CatalogEntry, data: bytes) -> list[str]:
    """Fields that the header declares differently. Informative: the catalogue always wins."""
    if entry.source_format != "MARKDOWN":
        return []
    header = read_header(data.decode("utf-8"))
    declared = {
        "application_id": entry.application_id,
        "document_type": entry.document_type,
        "trust_level": entry.trust_level,
        "published_on": entry.published_at and entry.published_at.isoformat(),
        "effective_from": entry.effective_from and entry.effective_from.isoformat(),
        "effective_to": entry.effective_to and entry.effective_to.isoformat(),
    }
    return [
        f"{entry.key}: header {key}={header[key]!r} ignored; the catalogue says {value!r}"
        for key, value in declared.items()
        if key in header and header[key] != value
    ]
