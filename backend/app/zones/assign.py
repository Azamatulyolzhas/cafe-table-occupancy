"""Assign detected objects to tables by their anchor point."""

from __future__ import annotations

import math

import numpy as np

from app.config import Anchor
from app.zones.geometry import anchor_points, points_in_polygon, polygon_centroid
from app.zones.models import CameraZones


def in_ignore_zones(xyxy: np.ndarray, zones: CameraZones, anchor: Anchor) -> np.ndarray:
    """(N,) bool: the object's anchor lies in any ignore zone."""
    points = anchor_points(xyxy, anchor)
    mask = np.zeros(len(points), dtype=bool)
    for zone in zones.ignore:
        mask |= points_in_polygon(points, zone.polygon)
    return mask


def assign_to_tables(xyxy: np.ndarray, zones: CameraZones, anchor: Anchor) -> np.ndarray:
    """Index of the table each object belongs to, or -1. Shape (N,).

    An object counts for at most one table: if its anchor is inside several
    overlapping polygons, the table whose centre is nearest wins.
    """
    points = anchor_points(xyxy, anchor)
    result = np.full(len(points), -1, dtype=int)
    if len(points) == 0 or not zones.tables:
        return result
    inside = np.stack([points_in_polygon(points, t.counting_polygon) for t in zones.tables], axis=1)
    centres = [polygon_centroid(t.counting_polygon) for t in zones.tables]
    for i, row in enumerate(inside):
        candidates = np.flatnonzero(row)
        if len(candidates) == 1:
            result[i] = candidates[0]
        elif len(candidates) > 1:
            px, py = points[i]
            result[i] = min(candidates, key=lambda c: math.dist((px, py), centres[c]))
    return result
