"""CleanlinessChecker: does a table need cleaning? (TODO)

Planned rules (idea from RestuarentCCTV, own implementation):
* item count: at least ``occupancy.item_min`` dishes (cup, bowl, bottle,
  wine glass, fork, knife, spoon) inside the table zone with no guests;
* or the table top differs from a stored reference photo of the clean table.

NEEDS_CLEANING is cleared when staff stood at the table for
``clean_confirm_seconds`` (needs StaffClassifier) or manually from the dashboard.
Until this exists, set ``occupancy.after_leave_status: needs_cleaning`` to make
every departure require a manual "cleaned".
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from app.domain import Frame


class CleanlinessChecker(Protocol):
    def needs_cleaning(self, table_id: str, items: Mapping[str, int], frame: Frame) -> bool | None:
        """True / False, or None when it cannot tell (e.g. table hidden)."""
        ...


class NullCleanlinessChecker:
    """Default: never decides; the configured after_leave_status applies."""

    def needs_cleaning(self, table_id: str, items: Mapping[str, int], frame: Frame) -> bool | None:
        return None


class ItemCountCleanlinessChecker:
    """TODO: NEEDS_CLEANING when >= item_min dishes are on an empty table."""

    def __init__(self, item_min: int) -> None:
        self.item_min = item_min

    def needs_cleaning(self, table_id: str, items: Mapping[str, int], frame: Frame) -> bool | None:
        raise NotImplementedError("cleanliness detection is not implemented yet")
