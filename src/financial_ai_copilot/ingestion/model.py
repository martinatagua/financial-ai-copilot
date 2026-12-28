"""The extracted element with its provenance, and the builder that numbers it in order."""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from financial_ai_copilot.ingestion.catalog import CatalogEntry
from financial_ai_copilot.ingestion.review import ReviewWarning

# FIGURE is a picture or chart; UNREAD_TABLE is a table whose content could not be read. Both only
# exist in documents that need review.
ELEMENT_TYPES = (
    "HEADING",
    "PARAGRAPH",
    "LIST",
    "LIST_ITEM",
    "CODE",
    "TABLE",
    "CELL",
    "FIGURE",
    "UNREAD_TABLE",
)
SECTION_HEADING = re.compile(r"^(S\d+)\. ")


class ExtractionError(RuntimeError):
    """The document cannot be extracted faithfully; nothing of it is stored."""


class UnsupportedContentError(ExtractionError):
    """The content itself is beyond the supported capabilities: the document is BLOCKED.

    Unlike other extraction errors (which may be a passing failure of the environment), this one
    is recorded, with the warnings that explain it.
    """

    def __init__(self, message: str, warnings: Iterable[ReviewWarning] = ()) -> None:
        super().__init__(message)
        self.warnings = list(warnings) or [
            ReviewWarning("UNSUPPORTED_CONTENT", "DOCUMENT", message)
        ]


@dataclass
class Element:
    element_id: str
    document_id: str
    document_version: str
    source_sha256: str
    # Inherited from the catalogue. No analyst is ever stored: assignments are checked at
    # retrieval time by the server.
    application_id: str | None
    document_scope: str
    trust_level: str
    verification_status: str
    element_type: str
    sequence_no: int
    parent_element_id: str | None
    section_id: str | None
    section_path: list[str]
    text: str
    table_id: str | None = None
    row_id: str | None = None
    column_id: str | None = None
    row_idx: int | None = None
    col_idx: int | None = None
    row_span: int | None = None
    col_span: int | None = None
    is_column_header: bool | None = None
    is_row_header: bool | None = None
    n_rows: int | None = None
    n_cols: int | None = None
    unit: str | None = None
    page_no: int | None = None  # only for sources with physical pages
    bbox: dict[str, Any] | None = None
    source_line_start: int | None = None
    source_line_end: int | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    # State of its document. An element of a NEEDS_REVIEW document is never part of a fully
    # processed source.
    ingestion_status: str = "INGESTED"


ELEMENT_FIELDS = tuple(f.name for f in fields(Element))


# Which tool produced an element, not what it says: excluded so that an upgrade that extracts the
# same content is not reported as a change.
_TOOL_STAMPS = ("parser", "docling_ref")


def content_sha256(elements: Iterable[Element]) -> str:
    """Hash of everything extracted, in order. Equal for equal extractions."""
    records = [asdict(e) for e in sorted(elements, key=lambda e: e.sequence_no)]
    for record in records:
        # Inherited from the document, not extracted; the database ties both to it.
        del record["verification_status"], record["ingestion_status"]
        record["provenance"] = {
            k: v for k, v in record["provenance"].items() if k not in _TOOL_STAMPS
        }
    text = json.dumps(records, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Builder:
    """Assigns section, identifier and order to the elements as they are read.

    Identifiers come from the structure of the source, never from random values:
    ``document/version/section/Pn`` (the payload ids of the benchmark), ``.../Ln/In``,
    ``.../table_id`` and ``.../table_id/rRcC``. ``S0`` is what precedes the first section.
    """

    def __init__(self, entry: CatalogEntry) -> None:
        self.entry = entry
        self.elements: list[Element] = []
        self.title: str | None = None
        self.section_id: str | None = None
        self.path: list[tuple[int, str]] = []
        self._counters: dict[tuple[str, str], int] = {}
        self._sections: set[str] = set()

    def count(self, kind: str, scope: str | None = None) -> int:
        """Next number of ``kind`` within ``scope``; by default, within the current section."""
        if scope is None:  # "" is an explicit scope: the numbering of the whole document
            scope = self.section_id or "S0"
        key = (scope, kind)
        self._counters[key] = self._counters.get(key, 0) + 1
        return self._counters[key]

    def prefix(self) -> str:
        return f"{self.entry.key}/{self.section_id or 'S0'}"

    def add(self, element_id: str, element_type: str, text: str, **values: Any) -> Element:
        element = Element(
            element_id=element_id,
            document_id=self.entry.document_id,
            document_version=self.entry.document_version,
            source_sha256=self.entry.source_sha256,
            application_id=self.entry.application_id,
            document_scope=self.entry.document_scope,
            trust_level=self.entry.trust_level,
            verification_status=self.entry.verification_status,
            element_type=element_type,
            sequence_no=len(self.elements) + 1,
            parent_element_id=values.pop("parent", None),
            section_id=self.section_id,
            section_path=[name for _, name in self.path],
            text=text,
            **values,
        )
        self.elements.append(element)
        return element

    def heading(self, level: int, text: str, **values: Any) -> Element:
        match = SECTION_HEADING.match(text)
        self.path = [(lv, name) for lv, name in self.path if lv < level]
        self.path.append((level, text))
        if level == 1 and not match:
            self.title, self.section_id = self.title or text, None
            number = self.count("H", "S0") - 1
        elif match or level == 2:
            section = match[1] if match else f"H{self.count('section', '')}"
            if section in self._sections:
                raise UnsupportedContentError(f"section {section} appears twice")
            self._sections.add(section)
            self.section_id = section
            number = self.count("H") - 1
        else:
            number = self.count("H") - 1
        values.setdefault("provenance", {})["heading_level"] = level
        return self.add(f"{self.prefix()}/H{number}", "HEADING", text, **values)
