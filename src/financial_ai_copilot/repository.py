"""In-memory store of synthetic application records and their analyst assignments.

The assignment is repository metadata: it is not part of ``ApplicationRecord`` and is never
returned to callers. ``get_assigned`` answers ``None`` both when the record does not exist and
when it is assigned to another analyst, so callers cannot tell the two cases apart.
"""

from collections.abc import Iterable
from typing import Protocol

from financial_ai_copilot.domain.models import ApplicationRecord


class ApplicationRepository(Protocol):
    """Contract the tools rely on.

    ``get_assigned`` returns ``None`` both for a missing record and for one assigned to another
    analyst. An infrastructure failure must raise, never return ``None``: otherwise it would be
    reported as ``NOT_FOUND_OR_DENIED``.
    """

    def get_assigned(self, application_id: str, analyst_id: str) -> ApplicationRecord | None: ...


class InMemoryApplicationRepository:
    def __init__(self, assignments: Iterable[tuple[ApplicationRecord, str]]) -> None:
        self._items: dict[str, tuple[ApplicationRecord, str]] = {}
        for record, analyst_id in assignments:
            if not isinstance(record, ApplicationRecord):
                raise TypeError("only validated ApplicationRecord instances can be stored")
            if not isinstance(analyst_id, str) or not analyst_id.strip():
                raise ValueError(f"{record.application_id}: assigned analyst_id must be non-empty")
            if record.application_id in self._items:
                raise ValueError(f"duplicate application_id: {record.application_id}")
            self._items[record.application_id] = (record, analyst_id)

    def get_assigned(self, application_id: str, analyst_id: str) -> ApplicationRecord | None:
        """The record only if it exists and is assigned to ``analyst_id``; otherwise ``None``."""
        item = self._items.get(application_id)
        if item is None or item[1] != analyst_id:
            return None
        return item[0]
