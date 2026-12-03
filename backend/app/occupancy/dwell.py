"""Per-track dwell bookkeeping: which table each tracked person is at, and for how long they stood still.

Shared by SettledFilter (passers-by) and RoamingStaffClassifier (waiters), so
both read one consistent history. Pure NumPy, time passed in explicitly.

"Still" means the person's anchor stayed within ``move_ratio`` x their box
height of a reference point; any bigger move restarts the still timer. A
*visit* is a stay at one table during which the person stood still for at
least ``visit_seconds``; it is *completed* when they leave that table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackDwell:
    table: int = -1  # table index the track is at now (-1 = none)
    ref: tuple[float, float] = (0.0, 0.0)
    still_since: float = 0.0  # start of the current still period
    settled: bool = False  # stood still long enough at the current table (sticky while there)
    visited_now: bool = False  # the current stay already counts as a visit
    completed_visits: set[int] = field(default_factory=set)  # tables of finished visits
    longest_still: float = 0.0  # longest still period at any table (scene seconds)
    last_seen: float = 0.0


class DwellTracker:
    def __init__(
        self, move_ratio: float, settle_seconds: float, visit_seconds: float, forget_seconds: float
    ) -> None:
        self.move_ratio = move_ratio
        self.settle_seconds = settle_seconds
        self.visit_seconds = visit_seconds
        self.forget_seconds = forget_seconds
        self.tracks: dict[int, TrackDwell] = {}
        self._last_update: float | None = None

    def update(
        self, track_ids: np.ndarray, points: np.ndarray, heights: np.ndarray, tables: np.ndarray, now: float
    ) -> None:
        """Feed one frame. Calling it twice for the same ``now`` is a no-op (filters share one tracker)."""
        if self._last_update == now:
            return
        self._last_update = now
        for track_id, (x, y), height, table in zip(track_ids, points, heights, tables, strict=True):
            if track_id < 0:
                continue  # not confirmed by the tracker yet: no history to keep
            state = self.tracks.setdefault(int(track_id), TrackDwell(table=-2, last_seen=now))
            state.last_seen = now
            if table != state.table:
                if state.table >= 0 and state.visited_now:
                    state.completed_visits.add(state.table)
                state.table, state.ref, state.still_since = int(table), (float(x), float(y)), now
                state.settled = state.visited_now = False
                continue
            if math.dist((x, y), state.ref) > self.move_ratio * max(float(height), 1.0):
                state.ref, state.still_since = (float(x), float(y)), now
            still = now - state.still_since
            if state.table >= 0:
                state.longest_still = max(state.longest_still, still)
                if still >= self.settle_seconds:
                    state.settled = True
                if still >= self.visit_seconds:
                    state.visited_now = True
        for track_id in [t for t, s in self.tracks.items() if now - s.last_seen > self.forget_seconds]:
            del self.tracks[track_id]

    def get(self, track_id: int) -> TrackDwell | None:
        return self.tracks.get(int(track_id)) if track_id >= 0 else None
