"""Detector interface. The pipeline only knows this Protocol, so the model can be swapped.

The common currency is ``supervision.Detections`` (MIT): RF-DETR returns it,
the ByteTrack tracker and polygon zones consume it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np
import supervision as sv


class Detector(Protocol):
    @property
    def class_names(self) -> Mapping[int, str]:
        """class_id -> name for the ids found in ``Detections.class_id``."""
        ...

    @property
    def device(self) -> str: ...

    def detect(self, image: np.ndarray) -> sv.Detections:
        """Detect objects in a BGR image (as delivered by OpenCV)."""
        ...


class FakeDetector:
    """Returns preset detections; for tests and dry runs without a model."""

    def __init__(self, class_names: Mapping[int, str], detections: sv.Detections | None = None) -> None:
        self._names = dict(class_names)
        self.next = detections if detections is not None else sv.Detections.empty()
        self.calls = 0

    @property
    def class_names(self) -> Mapping[int, str]:
        return self._names

    @property
    def device(self) -> str:
        return "fake"

    def detect(self, image: np.ndarray) -> sv.Detections:
        self.calls += 1
        return self.next
