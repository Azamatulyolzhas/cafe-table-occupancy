"""Draw table zones, people and status on a frame (OpenCV, BGR)."""

from __future__ import annotations

import time

import cv2
import numpy as np
import supervision as sv

from app.domain import SourceStatus, TableStatus
from app.occupancy.models import TableState
from app.zones.models import CameraZones

# BGR colours per status (FREE green, CHECKING yellow, OCCUPIED red, ...).
STATUS_COLORS: dict[TableStatus, tuple[int, int, int]] = {
    TableStatus.FREE: (80, 175, 76),
    TableStatus.CHECKING: (0, 200, 255),
    TableStatus.OCCUPIED: (54, 67, 244),
    TableStatus.NEEDS_CLEANING: (0, 120, 255),
    TableStatus.AWAY: (243, 150, 33),
    TableStatus.UNKNOWN: (158, 158, 158),
}
PERSON_COLOR = (255, 200, 0)
IGNORE_COLOR = (120, 120, 120)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _poly(points: list[tuple[float, float]]) -> np.ndarray:
    return np.rint(np.asarray(points)).astype(np.int32).reshape(-1, 1, 2)


def _label(
    img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float
) -> None:
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org
    y = max(y, h + 4)
    cv2.rectangle(img, (x, y - h - 4), (x + w + 6, y + base), color, -1)
    cv2.putText(img, text, (x + 3, y - 2), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return (
        f"{seconds // 60}:{seconds % 60:02d}"
        if seconds < 3600
        else f"{seconds // 3600}h{seconds % 3600 // 60:02d}"
    )


def draw_overlay(
    image: np.ndarray,
    zones: CameraZones | None,
    states: list[TableState],
    people: sv.Detections,
    *,
    scene_now: float | None = None,
    header: str = "",
    source_status: SourceStatus = SourceStatus.LIVE,
) -> np.ndarray:
    """Return an annotated copy of ``image``."""
    out = image.copy()
    scale = max(0.45, out.shape[0] / 1200)
    by_id = {s.table_id: s for s in states}
    now = scene_now if scene_now is not None else time.time()

    if zones is not None:
        for ignore in zones.ignore:
            cv2.polylines(out, [_poly(ignore.polygon)], True, IGNORE_COLOR, 1, cv2.LINE_AA)
        overlay = out.copy()
        for table in zones.tables:
            state = by_id.get(table.id)
            status = state.status if state else TableStatus.UNKNOWN
            color = STATUS_COLORS[status]
            cv2.fillPoly(overlay, [_poly(table.outline)], color)
            cv2.polylines(out, [_poly(table.counting_polygon)], True, color, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.18, out, 0.82, 0, dst=out)
        for table in zones.tables:
            state = by_id.get(table.id)
            status = state.status if state else TableStatus.UNKNOWN
            text = f"{table.label}: {status.value.upper()}"
            if state is not None:
                if state.session_started is not None:
                    text += f" {_duration(now - state.session_started)}"
                if state.people:
                    text += f" ({state.people})"
                if state.reserved:
                    text += " [R]"
            x = int(min(p[0] for p in table.outline))
            y = int(min(p[1] for p in table.outline))
            _label(out, text, (x, y), STATUS_COLORS[status], scale)

    if len(people):
        ids = people.tracker_id if people.tracker_id is not None else [None] * len(people)
        for (x1, y1, x2, y2), track_id in zip(people.xyxy.astype(int), ids, strict=True):
            cv2.rectangle(out, (x1, y1), (x2, y2), PERSON_COLOR, 2)
            if track_id is not None and track_id >= 0:
                cv2.putText(
                    out,
                    f"#{track_id}",
                    (x1 + 2, y1 + int(16 * scale * 2)),
                    FONT,
                    scale,
                    PERSON_COLOR,
                    1,
                    cv2.LINE_AA,
                )

    if source_status is not SourceStatus.LIVE:
        cv2.rectangle(out, (0, 0), (out.shape[1], out.shape[0]), STATUS_COLORS[TableStatus.UNKNOWN], 8)
        header = f"{source_status.value.upper()}  {header}"
    if header:
        _label(out, header, (8, int(30 * scale * 2)), (40, 40, 40), scale)
    return out
