"""NEEDS_CLEANING from a second detector trained on `table_dirty` (notebooks/finetune_colab.ipynb).

The model marks any table with dishes, also while guests eat, so it is asked only about
tables without guests. One model call per check covers every due table of the frame;
a dirty box belongs to the table that contains its centre (as dishes do in observe.py).
The boxes' extents are loose (labels vary on whether chairs are included), the centre
is not. Answers are confirmed over time by occupancy/cleanliness.py.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping

from app.config import CleanlinessSettings
from app.detection.base import Detector
from app.domain import Frame
from app.occupancy.cleanliness import CleanlinessVotes
from app.occupancy.models import TableObservation
from app.pipeline.observe import select_classes
from app.zones.assign import assign_to_tables
from app.zones.models import CameraZones

log = logging.getLogger(__name__)


class CleanlinessMonitor:
    """One per camera; the detector may be shared between cameras (it is thread-safe)."""

    def __init__(self, detector: Detector, cfg: CleanlinessSettings) -> None:
        self.detector = detector
        self.cfg = cfg
        self.votes = CleanlinessVotes(cfg.check_interval_seconds, cfg.confirm_checks)
        self.checks = 0  # model calls made (for tests and diagnostics)

    def dirty_tables(self, frame: Frame, zones: CameraZones) -> set[str]:
        detections = select_classes(
            self.detector.detect(frame.image), self.detector.class_names, self.cfg.dirty_classes
        )
        if len(detections) and detections.confidence is not None:
            detections = detections[detections.confidence >= self.cfg.confidence]
        index = assign_to_tables(detections.xyxy, zones, "center")
        return {zones.tables[i].id for i in index if i >= 0}

    def observe(
        self,
        frame: Frame,
        zones: CameraZones,
        observations: Mapping[str, TableObservation],
        now: float,
    ) -> dict[str, TableObservation]:
        """The observations with ``dirty`` set to each table's confirmed verdict."""
        self.votes.keep_only(t.id for t in zones.tables)
        due: list[str] = []
        for table in zones.tables:
            obs = observations.get(table.id)
            if obs is not None and obs.guests > 0:
                self.votes.reset(table.id)
            elif self.votes.due(table.id, now):
                due.append(table.id)
        if due:
            try:
                dirty = self.dirty_tables(frame, zones)
            except Exception:  # the main detection must go on; the verdicts just wait
                log.exception("Cleanliness check failed")
            else:
                self.checks += 1
                for table_id in due:
                    before = self.votes.verdict(table_id)
                    self.votes.add(table_id, table_id in dirty, now)
                    after = self.votes.verdict(table_id)
                    if after != before:
                        log.info(
                            "%s/%s: cleanliness model says %s",
                            zones.camera_id,
                            table_id,
                            "dirty" if after else "clean",
                        )
        return {
            table_id: dataclasses.replace(obs, dirty=self.votes.verdict(table_id))
            for table_id, obs in observations.items()
        }

    def reset(self) -> None:
        """Camera offline: the tables may have changed meanwhile."""
        self.votes.reset_all()
