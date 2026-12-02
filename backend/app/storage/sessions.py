"""Rebuild occupied sessions from the event log. Pure logic.

Same rules as the live state machine:
* a session starts at ``effective_at`` of the event that made a table OCCUPIED
  (when the guests actually arrived);
* it ends at ``effective_at`` of the event that freed the table (when they
  left), or at the moment the camera went offline (UNKNOWN);
* it never extends beyond the run it started in: time nobody watched is not
  counted as occupied. A run left open by a crash is closed at its last heartbeat.

Idea from Restaurant-Table-Occupancy-Detection (MIT, analytics.py), own implementation.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from app.domain import TableStatus

EndReason = Literal["left", "offline", "run_end"]

_CLOSE = {TableStatus.FREE.value, TableStatus.NEEDS_CLEANING.value}


@dataclass(frozen=True)
class EventRow:
    camera_id: str
    table_id: str
    old_status: str
    new_status: str
    at: float
    effective_at: float
    people: int
    max_people: int | None = None


@dataclass(frozen=True)
class RunRow:
    camera_id: str
    started_at: float
    ended_at: float  # last heartbeat for runs that are still open or were interrupted


@dataclass(frozen=True)
class Session:
    camera_id: str
    table_id: str
    started_at: float
    ended_at: float
    max_people: int
    ended_by: EndReason

    @property
    def duration(self) -> float:
        return self.ended_at - self.started_at


def rebuild_sessions(events: Iterable[EventRow], runs: Iterable[RunRow]) -> list[Session]:
    runs_by_camera: dict[str, list[RunRow]] = defaultdict(list)
    for run in runs:
        runs_by_camera[run.camera_id].append(run)

    def run_end(camera_id: str, t: float) -> float | None:
        for run in runs_by_camera[camera_id]:
            if run.started_at <= t <= run.ended_at:
                return run.ended_at
        return None

    by_table: dict[tuple[str, str], list[EventRow]] = defaultdict(list)
    for e in events:
        by_table[(e.camera_id, e.table_id)].append(e)

    sessions = [
        session
        for (camera_id, table_id), table_events in by_table.items()
        for session in _table_sessions(
            camera_id, table_id, table_events, lambda t, c=camera_id: run_end(c, t)
        )
    ]
    return sorted(sessions, key=lambda s: (s.started_at, s.camera_id, s.table_id))


def _table_sessions(
    camera_id: str, table_id: str, events: list[EventRow], run_end: Callable[[float], float | None]
) -> list[Session]:
    """Sessions of one table. ``run_end(t)`` is the end of the run containing ``t`` (None if none)."""
    sessions: list[Session] = []
    start: float | None = None
    limit: float | None = None  # end of the run the open session belongs to
    peak = 0

    def close(end: float, by: EndReason, extra_peak: int | None = None) -> None:
        nonlocal start, peak
        assert start is not None
        if limit is not None and end > limit:
            end, by = limit, "run_end"
        sessions.append(Session(camera_id, table_id, start, max(start, end), max(peak, extra_peak or 0), by))
        start, peak = None, 0

    for e in sorted(events, key=lambda ev: ev.at):
        if start is not None and limit is not None and e.at > limit:
            close(limit, "run_end")  # the run ended without a closing event (crash)
        if start is None and e.new_status == TableStatus.OCCUPIED.value:
            # limit is None only for events outside every recorded run (e.g. imported data).
            start, limit, peak = e.effective_at, run_end(e.effective_at), e.people
            continue
        if start is None:
            continue
        peak = max(peak, e.people)
        if e.new_status in _CLOSE:
            close(e.effective_at, "left", e.max_people)
        elif e.new_status == TableStatus.UNKNOWN.value:
            close(e.at, "offline", e.max_people)
    if start is not None and limit is not None:
        close(limit, "run_end")
    return sessions
