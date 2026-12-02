"""Draw table and ignore zones with the mouse on a camera frame (OpenCV window).

    tocc calibrate --source data/videos/test.mp4 --camera-id cam1

Mouse: left click adds a corner.
Keys:  Enter  close the polygon (table, or ignore zone in ignore mode)
       Backspace  remove the last corner      Esc  drop the current polygon
       i  toggle table / ignore mode          z  delete the last saved polygon
       n  grab a newer frame                  s  validate and save      q  quit without saving
Existing zones of the camera are loaded, so you can continue a layout.
"""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from app.config import Settings
from app.sources.factory import make_source
from app.zones.io import load_zones_or_none, save_zones
from app.zones.models import CameraZones, IgnoreZone, Point, TableZone
from app.zones.validation import validate_zones

log = logging.getLogger(__name__)

WINDOW = "Calibrate zones"
MAX_DISPLAY_WIDTH = 1280
KEY_ENTER = (10, 13)
KEY_BACKSPACE = (8, 127)
KEY_ESC = 27


def grab_frame(source_str: str, settings: Settings, warmup_frames: int, timeout: float = 20.0) -> np.ndarray:
    """A frame after ``warmup_frames`` (webcams start dark while exposure adjusts)."""
    source = make_source("calibrate", source_str, settings.source)
    source.start()
    try:
        deadline = time.monotonic() + timeout
        frame, seen = None, 0
        while time.monotonic() < deadline:
            got = source.read_latest(timeout=1.0)
            if got is not None:
                frame, seen = got, seen + 1
                if seen > warmup_frames:
                    break
        if frame is None:
            raise RuntimeError(f"no frames from {source.label} within {timeout:.0f} s")
        return frame.image.copy()
    finally:
        source.close()


def calibrate(source_str: str, camera_id: str, settings: Settings, warmup_frames: int = 15) -> bool:
    image = grab_frame(source_str, settings, warmup_frames)
    height, width = image.shape[:2]
    scale = min(1.0, MAX_DISPLAY_WIDTH / width)
    path = settings.zones_path(camera_id)
    existing = load_zones_or_none(path)
    zones = (
        existing.scaled_to(width, height)
        if existing
        else CameraZones(camera_id=camera_id, reference_size=(width, height))
    )
    tables: list[TableZone] = list(zones.tables)
    ignores: list[IgnoreZone] = list(zones.ignore)
    current: list[Point] = []
    mode = "table"
    message = "click corners; Enter closes; i: ignore mode; s: save; q: quit"

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x / scale, y / scale))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            canvas = image.copy()
            for t in tables:
                pts = np.rint(np.asarray(t.counting_polygon)).astype(np.int32)
                cv2.polylines(canvas, [pts], True, (80, 175, 76), 2)
                cv2.putText(canvas, t.label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 175, 76), 2)
            for z in ignores:
                cv2.polylines(
                    canvas, [np.rint(np.asarray(z.polygon)).astype(np.int32)], True, (150, 150, 150), 2
                )
            color = (0, 200, 255) if mode == "table" else (150, 150, 150)
            for p in current:
                cv2.circle(canvas, (int(p[0]), int(p[1])), 5, color, -1)
            if len(current) > 1:
                cv2.polylines(canvas, [np.rint(np.asarray(current)).astype(np.int32)], False, color, 2)
            shown = cv2.resize(canvas, None, fx=scale, fy=scale) if scale < 1 else canvas
            cv2.putText(
                shown, f"[{mode}] {message}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return False  # window closed with the mouse
            if key in KEY_ENTER and len(current) >= 3:
                if mode == "table":
                    table_id = _next_id("T", [t.id for t in tables])
                    tables.append(TableZone(id=table_id, name=table_id, counting_polygon=list(current)))
                    message = f"added {table_id}"
                else:
                    zone_id = _next_id("ignore", [z.id for z in ignores])
                    ignores.append(IgnoreZone(id=zone_id, polygon=list(current)))
                    message = f"added {zone_id}"
                current.clear()
            elif key in KEY_BACKSPACE and current:
                current.pop()
            elif key == KEY_ESC:
                current.clear()
            elif key == ord("i"):
                mode = "ignore" if mode == "table" else "table"
            elif key == ord("z"):
                target = ignores if mode == "ignore" else tables
                if target:
                    message = f"removed {target.pop().id}"
            elif key == ord("n"):
                image = grab_frame(source_str, settings, 0)
            elif key == ord("s"):
                result = zones.model_copy(
                    update={"tables": tables, "ignore": ignores, "reference_size": (width, height)}
                )
                problems = validate_zones(result, settings.zones)
                errors = [p for p in problems if p.severity == "error"]
                for p in problems:
                    log.log(
                        logging.ERROR if p.severity == "error" else logging.WARNING,
                        "%s: %s",
                        p.zone_id,
                        p.message,
                    )
                if errors:
                    message = f"NOT saved: {errors[0].zone_id} {errors[0].message} (see terminal)"
                    continue
                save_zones(result, path)
                print(f"Saved {len(tables)} table(s), {len(ignores)} ignore zone(s) to {path}")
                return True
            elif key == ord("q"):
                return False
    finally:
        cv2.destroyWindow(WINDOW)


def _next_id(prefix: str, used: list[str]) -> str:
    n = 1
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"
