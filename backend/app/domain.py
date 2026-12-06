"""Shared domain types used across modules (no CV or web dependencies)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class TableStatus(StrEnum):
    """Status of one table, as shown in the dashboard."""

    FREE = "free"
    CHECKING = "checking"  # timers are running (arrival or departure not confirmed yet)
    OCCUPIED = "occupied"
    NEEDS_CLEANING = "needs_cleaning"  # dishes left on an empty table (cleanliness model or manual mode)
    AWAY = "away"  # TODO: guests stepped away, belongings still on the table
    UNKNOWN = "unknown"  # camera offline: nothing is known

    @property
    def counts_as_occupied(self) -> bool:
        """Whether time in this status counts as occupied time in analytics."""
        return self in (TableStatus.OCCUPIED, TableStatus.AWAY)


class SourceStatus(StrEnum):
    """Connection state of a video source."""

    CONNECTING = "connecting"
    LIVE = "live"
    RECONNECTING = "reconnecting"
    OFFLINE = "offline"  # no frames for longer than source.outage_seconds
    ENDED = "ended"  # a non-looping file finished
    STOPPED = "stopped"


class ManualAction(StrEnum):
    """Actions an operator can take from the dashboard."""

    CLEANED = "cleaned"
    RESERVE = "reserve"
    UNRESERVE = "unreserve"


@dataclass(frozen=True, slots=True)
class Frame:
    """One decoded frame.

    ``wall_ts`` is the Unix time when it was read; ``video_ts`` is the position
    inside a video file in seconds (None for live streams).
    """

    image: np.ndarray
    seq: int
    wall_ts: float
    video_ts: float | None = None

    @property
    def size(self) -> tuple[int, int]:
        """(width, height)."""
        return self.image.shape[1], self.image.shape[0]
