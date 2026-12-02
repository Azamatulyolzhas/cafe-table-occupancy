"""Person filters applied before people are counted at tables.

Order in the pipeline: IgnoreZoneFilter -> GhostFilter -> SeatedFilter, then
StaffClassifier splits the rest into guests and staff.
Only IgnoreZoneFilter is implemented; the others are documented stubs that
pass everything through, so the pipeline already has the slots for them.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import supervision as sv

from app.config import Anchor
from app.domain import Frame
from app.zones.assign import in_ignore_zones
from app.zones.models import CameraZones


class PersonFilter(Protocol):
    def apply(self, people: sv.Detections, frame: Frame, zones: CameraZones) -> sv.Detections: ...


class IgnoreZoneFilter:
    """Drop people whose anchor is inside an ignore zone (aisle, bar, cashier, poster)."""

    def __init__(self, anchor: Anchor) -> None:
        self.anchor = anchor

    def apply(self, people: sv.Detections, frame: Frame, zones: CameraZones) -> sv.Detections:
        if len(people) == 0 or not zones.ignore:
            return people
        return people[~in_ignore_zones(people.xyxy, zones, self.anchor)]


class GhostFilter:
    """TODO: hide "people" that never move and never approach a table (posters, statues).

    Idea (TableVision, ideas only): a track whose box barely moves for
    ``ghost_seconds`` while staying outside every table zone is a false
    positive; remember its track id and drop it. Also planned here: handing a
    guest's state over when the tracker gives them a new id nearby.
    """

    def apply(self, people: sv.Detections, frame: Frame, zones: CameraZones) -> sv.Detections:
        return people


class SeatedFilter:
    """TODO: keep seated people, drop standing ones (waiters, people passing by).

    Plan: RF-DETR keypoint model (Apache-2.0) and the thigh/torso ratio
    |hip_y - knee_y| / |shoulder_y - hip_y| (Restaurant-Analysis, MIT):
    below ~0.4 = seated. People whose pose cannot be measured are kept.
    """

    def apply(self, people: sv.Detections, frame: Frame, zones: CameraZones) -> sv.Detections:
        return people


class StaffClassifier(Protocol):
    def is_staff(self, people: sv.Detections, frame: Frame, table_index: np.ndarray) -> np.ndarray:
        """(N,) bool for the tracked people; ``table_index`` is each person's table or -1."""
        ...


class NoStaffClassifier:
    """Default: everybody is a guest."""

    def is_staff(self, people: sv.Detections, frame: Frame, table_index: np.ndarray) -> np.ndarray:
        return np.zeros(len(people), dtype=bool)


class HeuristicStaffClassifier:
    """TODO: tell waiters from guests without a trained model.

    Planned heuristics (ideas from RestuarentCCTV / TableVision, own implementation):
    * Roaming: a track that stops at >= 2 different tables without becoming a
      confirmed guest is staff. The decision sticks to the track id.
    * Uniform colour: share of upper-body pixels inside a configured HSV range,
      majority vote over ~25 frames per track.
    Later this can be replaced by a trained ``staff`` class in the detector.
    No per-employee data is kept: only the staff/guest flag per anonymous track.
    """

    def is_staff(self, people: sv.Detections, frame: Frame, table_index: np.ndarray) -> np.ndarray:
        raise NotImplementedError("staff classification is not implemented yet")
