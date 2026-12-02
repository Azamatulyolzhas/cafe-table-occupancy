"""Tracker interface: gives each detection a stable ``tracker_id`` across frames."""

from __future__ import annotations

from typing import Protocol

import supervision as sv


class Tracker(Protocol):
    def update(self, detections: sv.Detections, timestamp: float | None = None) -> sv.Detections:
        """Same detections with ``tracker_id`` set (-1 for tracks not confirmed yet)."""
        ...

    def reset(self) -> None: ...


class NullTracker:
    """No tracking: every detection gets id -1. Useful for tests."""

    def update(self, detections: sv.Detections, timestamp: float | None = None) -> sv.Detections:
        import numpy as np

        detections.tracker_id = np.full(len(detections), -1, dtype=int)
        return detections

    def reset(self) -> None:
        pass
