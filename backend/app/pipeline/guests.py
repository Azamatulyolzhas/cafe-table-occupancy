"""Decide who counts as a guest at which table (shared by the live pipeline and the simulator)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv

from app.config import Anchor, FilterSettings
from app.domain import Frame
from app.occupancy.dwell import DwellTracker
from app.occupancy.filters import (
    GhostFilter,
    IgnoreZoneFilter,
    NoStaffClassifier,
    PersonFilter,
    RoamingStaffClassifier,
    SeatedFilter,
    SettledFilter,
    StaffClassifier,
)
from app.zones.assign import assign_to_tables
from app.zones.models import CameraZones


@dataclass(frozen=True)
class GuestSelection:
    table_index: np.ndarray  # (N,) table of each tracked person, -1 = none
    eligible: np.ndarray  # (N,) passed every filter
    staff: np.ndarray  # (N,) recognised as staff


class GuestSelector:
    def __init__(
        self, cfg: FilterSettings, anchor: Anchor, staff_classifier: StaffClassifier | None = None
    ) -> None:
        self.cfg = cfg
        self.anchor = anchor
        self.dwell = DwellTracker(
            cfg.move_ratio, cfg.settle_seconds, cfg.visit_seconds, cfg.track_forget_seconds
        )
        self.filters: list[PersonFilter] = [IgnoreZoneFilter(anchor), GhostFilter(), SeatedFilter()]
        if cfg.settled_enabled:
            self.filters.append(SettledFilter(cfg, self.dwell, anchor))
        if staff_classifier is not None:
            self.staff_classifier = staff_classifier
        elif cfg.staff_roaming_enabled:
            self.staff_classifier = RoamingStaffClassifier(cfg, self.dwell, anchor)
        else:
            self.staff_classifier = NoStaffClassifier()

    def select(
        self,
        people: sv.Detections,
        zones: CameraZones,
        now: float,
        frame: Frame | None = None,
        model_staff: np.ndarray | None = None,
    ) -> GuestSelection:
        table_index = assign_to_tables(people.xyxy, zones, self.anchor)
        eligible = np.ones(len(people), dtype=bool)
        for person_filter in self.filters:
            eligible &= person_filter.keep(people, table_index, zones, now, frame)
        staff = self.staff_classifier.is_staff(people, table_index, zones, now, frame)
        if model_staff is not None:
            staff = staff | model_staff  # a fine-tuned model that outputs a `staff` class
        return GuestSelection(table_index, eligible, staff)
