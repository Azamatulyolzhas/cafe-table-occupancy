"""Who among the tracked people counts as a guest at a table.

Runs after tracking, on every tracked person (all of them stay visible in the
preview). Each PersonFilter returns a mask of people who *may* count as
guests; StaffClassifier marks staff. A person counts for a table when every
filter keeps them and they are not staff.

    IgnoreZoneFilter   - aisles, bar, cashier, posters                   (implemented)
    SettledFilter      - must stand/sit still at the table, not walk by  (implemented)
    RoamingStaffClassifier - stops at >= 2 tables, never sat down long   (implemented)
    GhostFilter, SeatedFilter - documented stubs that keep everyone
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import supervision as sv

from app.config import Anchor, FilterSettings
from app.domain import Frame
from app.occupancy.dwell import DwellTracker
from app.zones.assign import in_ignore_zones
from app.zones.geometry import anchor_points
from app.zones.models import CameraZones


class PersonFilter(Protocol):
    def keep(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        """(N,) bool: people who may count as guests."""
        ...


class StaffClassifier(Protocol):
    def is_staff(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        """(N,) bool: people recognised as staff."""
        ...


def track_ids_of(people: sv.Detections) -> np.ndarray:
    return people.tracker_id if people.tracker_id is not None else np.full(len(people), -1, dtype=int)


def feed_dwell(
    dwell: DwellTracker, people: sv.Detections, table_index: np.ndarray, anchor: Anchor, now: float
) -> None:
    heights = people.xyxy[:, 3] - people.xyxy[:, 1] if len(people) else np.empty(0)
    dwell.update(track_ids_of(people), anchor_points(people.xyxy, anchor), heights, table_index, now)


# ---------------------------------------------------------------------------- implemented


class IgnoreZoneFilter:
    """Drop people whose anchor is inside an ignore zone (aisle, bar, cashier, poster)."""

    def __init__(self, anchor: Anchor) -> None:
        self.anchor = anchor

    def keep(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        if len(people) == 0 or not zones.ignore:
            return np.ones(len(people), dtype=bool)
        return ~in_ignore_zones(people.xyxy, zones, self.anchor)


class SettledFilter:
    """Count a person for a table only after they stood or sat still in its zone for ``settle_seconds``.

    People walking through a zone (passers-by, waiters carrying plates) never
    count. Once settled at a table a person stays counted until they leave it,
    so shifting on a chair or leaning over does not drop them. People the
    tracker has not confirmed yet count when ``count_untracked`` is on.
    """

    def __init__(self, cfg: FilterSettings, dwell: DwellTracker, anchor: Anchor) -> None:
        self.cfg, self.dwell, self.anchor = cfg, dwell, anchor

    def keep(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        feed_dwell(self.dwell, people, table_index, self.anchor, now)
        mask = np.ones(len(people), dtype=bool)
        for i, (track_id, table) in enumerate(zip(track_ids_of(people), table_index, strict=True)):
            if table < 0:
                continue  # not at a table: irrelevant for counting
            state = self.dwell.get(int(track_id))
            mask[i] = self.cfg.count_untracked if state is None else state.settled
        return mask


class RoamingStaffClassifier:
    """Staff = a track that completed still visits at ``staff_min_tables`` different tables and
    never sat still at one table for ``guest_confirm_seconds``.

    Idea from TableVision / RestuarentCCTV (ideas only, own implementation). A visit only counts
    when the person stood still there and then left, so guests walking past other tables to
    their own are not caught; a long still stay confirms a guest for good (a guest visiting
    friends at another table stays a guest). The decision sticks to the track id; only an
    anonymous staff/guest flag per track is kept, nothing about individual employees.
    TODO: uniform colour vote (HSV over ~25 frames per track) once the client's uniforms are known.
    """

    def __init__(self, cfg: FilterSettings, dwell: DwellTracker, anchor: Anchor) -> None:
        self.cfg, self.dwell, self.anchor = cfg, dwell, anchor
        self._staff: set[int] = set()

    def is_staff(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        feed_dwell(self.dwell, people, table_index, self.anchor, now)
        mask = np.zeros(len(people), dtype=bool)
        for i, track_id in enumerate(track_ids_of(people)):
            state = self.dwell.get(int(track_id))
            if state is None:
                continue
            guest = state.longest_still >= self.cfg.guest_confirm_seconds
            if not guest and len(state.completed_visits) >= self.cfg.staff_min_tables:
                self._staff.add(int(track_id))
            mask[i] = int(track_id) in self._staff and not guest
        self._staff &= set(self.dwell.tracks)  # forget tracks the dwell tracker forgot
        return mask


class NoStaffClassifier:
    """Everybody is a guest."""

    def is_staff(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        return np.zeros(len(people), dtype=bool)


# ---------------------------------------------------------------------------- stubs


class GhostFilter:
    """TODO: hide "people" that never move and never approach a table (posters, statues).

    Idea (TableVision, ideas only): a track whose box barely moves for
    ``ghost_seconds`` while staying outside every table zone is a false
    positive. Also planned here: handing a guest's state over when the tracker
    gives them a new id nearby. Ignore zones cover known posters meanwhile.
    """

    def keep(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        return np.ones(len(people), dtype=bool)


class SeatedFilter:
    """TODO: keep seated people, drop standing ones (waiters, people passing by).

    Plan: a keypoint model and the thigh/torso ratio |hip_y - knee_y| / |shoulder_y - hip_y|
    (Restaurant-Analysis, MIT): below ~0.4 = seated. Blocked for now: rfdetr ships only an
    XLarge keypoint *preview* whose weight license is not confirmed Apache-2.0 and which is
    several times slower than Nano. Revisit with a confirmed permissive pose model.
    """

    def keep(
        self,
        people: sv.Detections,
        table_index: np.ndarray,
        zones: CameraZones,
        now: float,
        frame: Frame | None,
    ) -> np.ndarray:
        return np.ones(len(people), dtype=bool)
