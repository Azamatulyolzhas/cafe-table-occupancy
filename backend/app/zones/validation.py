"""Checks for drawn zones, shared by the CLI calibrator, the API and the web editor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.config import ZoneSettings
from app.zones.geometry import compactness, overlap_fraction, polygon_area, self_intersects
from app.zones.models import CameraZones, Polygon


@dataclass(frozen=True)
class ZoneProblem:
    zone_id: str
    severity: Literal["error", "warning"]
    message: str


def polygon_problem(points: Polygon, frame_size: tuple[int, int], cfg: ZoneSettings) -> str | None:
    """Why a single polygon cannot be used, or None if it is fine."""
    if len(points) < 3:
        return "needs at least 3 corners"
    width, height = frame_size
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
        return "has corners outside the frame"
    if self_intersects(points):
        return "its edges cross each other"
    if polygon_area(points) < cfg.min_area_fraction * width * height:
        return "is too small"
    if compactness(points) < cfg.min_compactness:
        return "is too thin (corners almost in a line)"
    return None


def validate_zones(zones: CameraZones, cfg: ZoneSettings) -> list[ZoneProblem]:
    """Errors make the layout unusable; warnings are shown but allowed."""
    problems: list[ZoneProblem] = []
    size = zones.reference_size
    for table in zones.tables:
        if (reason := polygon_problem(table.counting_polygon, size, cfg)) is not None:
            problems.append(ZoneProblem(table.id, "error", f"counting polygon {reason}"))
        if table.display_polygon and (reason := polygon_problem(table.display_polygon, size, cfg)):
            problems.append(ZoneProblem(table.id, "warning", f"display polygon {reason}"))
    for zone in zones.ignore:
        if len(zone.polygon) < 3 or self_intersects(zone.polygon):
            problems.append(
                ZoneProblem(zone.id, "error", "ignore zone needs 3+ corners and no crossing edges")
            )

    tables = zones.tables
    for i, a in enumerate(tables):
        for b in tables[i + 1 :]:
            share = overlap_fraction(a.counting_polygon, b.counting_polygon)
            if share > cfg.max_overlap_fraction:
                problems.append(
                    ZoneProblem(
                        a.id, "warning", f"overlaps {b.id} by {share:.0%}; a person counts for one table only"
                    )
                )
        for ignore in zones.ignore:
            if overlap_fraction(a.counting_polygon, ignore.polygon) > cfg.max_overlap_fraction:
                problems.append(ZoneProblem(a.id, "warning", f"overlaps ignore zone {ignore.id}"))
    return problems
