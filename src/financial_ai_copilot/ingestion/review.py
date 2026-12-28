"""Ingestion states and the warnings that justify them.

A warning records content of a source that is not in its elements, or may not be. A document is
INGESTED only when it has none.

    INGESTED      processed within the supported capabilities, no sign of loss
    NEEDS_REVIEW  processed, but something was not read or cannot be judged
    BLOCKED       not safely processable: the record and its warnings are stored, no content

Nothing moves a document to a looser state: there is no review mechanism yet. A stored document
only goes from INGESTED to NEEDS_REVIEW, when a later run finds new evidence.

Warnings are only signs of loss. Informative notes (ignored comments, header differences) and
conversion errors, after which nothing is stored, are kept in the run record instead.
"""

from collections.abc import Iterable
from dataclasses import dataclass

STATUSES = ("INGESTED", "NEEDS_REVIEW", "BLOCKED")
# Warning codes by category; migration 005 accepts exactly these.
BLOCKING = ("SCANNED_PAGE", "PAGE_WITHOUT_TEXT", "UNSUPPORTED_CONTENT")
UNREAD_ELEMENT = ("UNREAD_IMAGE", "EMPTY_TABLE", "GRAPHIC_CONTENT")
COMPLETENESS = ("UNEXTRACTED_TEXT", "UNSTORED_LINK", "EXTRACTION_CHANGED", "LEGACY_WARNING")
CODES = BLOCKING + UNREAD_ELEMENT + COMPLETENESS
# Codes whose surface share is the share of the page covered by images.
IMAGE_CODES = ("SCANNED_PAGE", "UNREAD_IMAGE")


@dataclass(frozen=True)
class ReviewWarning:
    code: str
    object_type: str  # DOCUMENT | PAGE | IMAGE | TABLE | PICTURE | CHART | TEXT | LINK
    reason: str
    page_no: int | None = None
    surface_share: float | None = None  # of the page, approximate
    element_id: str | None = None

    def __str__(self) -> str:
        where = f" página {self.page_no}" if self.page_no else ""
        share = f" ({self.surface_share:.1%})" if self.surface_share is not None else ""
        element = f" [{self.element_id}]" if self.element_id else ""
        return f"{self.code} {self.object_type}{where}{share}: {self.reason}{element}"


def status_of(warnings: Iterable[ReviewWarning]) -> str:
    codes = {w.code for w in warnings}
    if codes & set(BLOCKING):
        return "BLOCKED"
    return "NEEDS_REVIEW" if codes else "INGESTED"
