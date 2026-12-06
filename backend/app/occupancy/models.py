"""Inputs and outputs of the occupancy logic (plain data, no CV)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from app.domain import ManualAction, TableStatus

EventSource = Literal["auto", "manual", "system"]
Phase = Literal["arriving", "leaving"]


@dataclass(frozen=True)
class TableObservation:
    """What the camera sees at one table in one processed frame.

    ``guests`` are people left after all filters (ignore zones, staff, seated).
    """

    table_id: str
    guests: int = 0
    track_ids: frozenset[int] = frozenset()
    staff_present: bool = False  # TODO: filled once StaffClassifier exists
    items: Mapping[str, int] = field(default_factory=dict)  # COCO dishes on the table (unused for now)
    belongings: Mapping[str, int] = field(default_factory=dict)  # bags, laptops (TODO: AWAY)
    dirty: bool | None = None  # confirmed verdict of the cleanliness model; None = not known / off


@dataclass(frozen=True)
class StatusChange:
    """One entry of the event log (the source of truth for analytics).

    ``at`` is when the change was decided; ``effective_at`` is when it really
    happened (guests arrived / left), i.e. ``at`` minus the confirmation delay.
    Manual reserve/unreserve produce an event with ``old == new``.
    """

    camera_id: str
    table_id: str
    old: TableStatus
    new: TableStatus
    at: float
    effective_at: float
    people: int
    source: EventSource = "auto"
    action: ManualAction | None = None
    reserved: bool = False
    max_people: int | None = None  # set on the event that ends a session


@dataclass(frozen=True)
class TableState:
    """Snapshot of one table for the API, the dashboard and drawing."""

    camera_id: str
    table_id: str
    name: str
    status: TableStatus
    phase: Phase | None
    people: int  # smoothed
    raw_people: int  # this frame
    track_ids: tuple[int, ...]
    reserved: bool
    status_since: float
    session_started: float | None  # when the current guests arrived
