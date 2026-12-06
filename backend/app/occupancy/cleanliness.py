"""Is a table dirty? Confirmation of single model checks over time. Pure logic: no CV, explicit time.

The CV side (pipeline/cleanliness.py) asks a `table_dirty` detector about tables
without guests every ``check_interval_seconds`` and feeds the answers here. A verdict
needs ``confirm_checks`` equal answers in a row and then holds until the opposite is
confirmed the same way, so one missed or false box never flips a table.

The state machine turns the verdict into statuses: FREE -> NEEDS_CLEANING when dirty,
NEEDS_CLEANING -> FREE when clean, and the status right after guests leave.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass
class _TableVotes:
    last_check: float
    run_value: bool
    run_length: int
    verdict: bool | None = None


class CleanlinessVotes:
    """Per-table vote streaks: ``verdict`` is True (dirty), False (clean) or None (not known yet)."""

    def __init__(self, check_interval_seconds: float, confirm_checks: int) -> None:
        self.interval = check_interval_seconds
        self.confirm = confirm_checks
        self._tables: dict[str, _TableVotes] = {}

    def due(self, table_id: str, now: float) -> bool:
        votes = self._tables.get(table_id)
        return votes is None or now - votes.last_check >= self.interval

    def add(self, table_id: str, dirty: bool, now: float) -> None:
        votes = self._tables.get(table_id)
        if votes is None:
            votes = self._tables[table_id] = _TableVotes(now, dirty, 0)
        if dirty == votes.run_value:
            votes.run_length += 1
        else:
            votes.run_value, votes.run_length = dirty, 1
        votes.last_check = now
        if votes.run_length >= self.confirm:
            votes.verdict = votes.run_value

    def verdict(self, table_id: str) -> bool | None:
        votes = self._tables.get(table_id)
        return votes.verdict if votes is not None else None

    def reset(self, table_id: str) -> None:
        """Guests at the table: their dishes say nothing about cleaning, start over when they leave."""
        self._tables.pop(table_id, None)

    def reset_all(self) -> None:
        self._tables.clear()

    def keep_only(self, table_ids: Iterable[str]) -> None:
        """Forget tables that left the layout."""
        keep = set(table_ids)
        self._tables = {k: v for k, v in self._tables.items() if k in keep}
