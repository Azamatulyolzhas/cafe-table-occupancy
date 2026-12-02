"""Suggest table outlines from detected tables and chairs (TODO).

Idea (Restaurant-Table-Occupancy-Detection, MIT): detect ``dining table`` and
``chair`` boxes on a frame, grow each table box to cover the chairs and seated
people nearest to it, then cut overlapping regions apart so no person can
belong to two tables. The editor would offer the result as a starting layout.
"""

from __future__ import annotations

import numpy as np

from app.zones.models import Polygon


def suggest_table_outlines(
    table_boxes: np.ndarray, chair_boxes: np.ndarray, frame_size: tuple[int, int]
) -> list[Polygon]:
    """TODO: return one polygon per detected table, grown to include its chairs."""
    raise NotImplementedError("zone suggestion is not implemented yet")
