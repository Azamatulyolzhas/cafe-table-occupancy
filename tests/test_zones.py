from pathlib import Path

import numpy as np
import pytest

from app.config import ROOT_DIR, ZoneSettings
from app.zones import CameraZones, IgnoreZone, TableZone, copy_zones, load_zones, save_zones
from app.zones.assign import assign_to_tables, in_ignore_zones
from app.zones.geometry import (
    anchor_points,
    compactness,
    overlap_fraction,
    points_in_polygon,
    polygon_area,
    self_intersects,
    tidy_polygon,
)
from app.zones.validation import validate_zones

SQUARE = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
BOW_TIE = [(0.0, 0.0), (100.0, 100.0), (100.0, 0.0), (0.0, 100.0)]


def make_zones(**kwargs) -> CameraZones:
    defaults = dict(
        camera_id="cam1",
        reference_size=(400, 200),
        tables=[
            TableZone(id="T1", counting_polygon=SQUARE),
            TableZone(id="T2", counting_polygon=[(200, 0), (300, 0), (300, 100), (200, 100)]),
        ],
        ignore=[IgnoreZone(id="aisle", polygon=[(350, 0), (400, 0), (400, 200), (350, 200)])],
    )
    defaults.update(kwargs)
    return CameraZones(**defaults)


def test_anchor_points():
    boxes = np.array([[10, 20, 30, 60]])
    assert anchor_points(boxes, "bottom_center").tolist() == [[20, 60]]
    assert anchor_points(boxes, "center").tolist() == [[20, 40]]


def test_points_in_polygon():
    pts = np.array([[50, 50], [150, 50], [-1, 50], [99, 1]])
    assert points_in_polygon(pts, SQUARE).tolist() == [True, False, False, True]
    assert points_in_polygon(np.empty((0, 2)), SQUARE).shape == (0,)


def test_area_compactness_and_self_intersection():
    assert polygon_area(SQUARE) == 10_000
    assert compactness(SQUARE) == pytest.approx(np.pi / 4)
    assert compactness([(0, 0), (100, 0), (100, 1), (0, 1)]) < 0.1
    assert self_intersects(BOW_TIE)
    assert not self_intersects(SQUARE)
    assert not self_intersects(tidy_polygon(BOW_TIE))


def test_overlap_fraction():
    shifted = [(x + 50, y) for x, y in SQUARE]
    assert overlap_fraction(SQUARE, shifted) == pytest.approx(0.5, abs=0.02)
    assert overlap_fraction(SQUARE, [(x + 500, y) for x, y in SQUARE]) == 0


def test_scaling_keeps_relative_positions():
    zones = make_zones()
    scaled = zones.scaled_to(800, 400)
    assert scaled.reference_size == (800, 400)
    assert scaled.tables[0].counting_polygon[2] == (200.0, 200.0)
    assert scaled.ignore[0].polygon[0] == (700.0, 0.0)
    assert zones.scaled_to(400, 200) is zones


def test_assignment_and_ignore():
    zones = make_zones()
    boxes = np.array(
        [
            [40, 20, 60, 90],  # T1 (bottom centre 50,90)
            [240, 20, 260, 80],  # T2
            [150, 20, 170, 80],  # between tables
            [360, 20, 380, 80],  # aisle
        ]
    )
    assert assign_to_tables(boxes, zones, "bottom_center").tolist() == [0, 1, -1, -1]
    assert in_ignore_zones(boxes, zones, "bottom_center").tolist() == [False, False, False, True]


def test_overlapping_tables_pick_nearest_centre():
    zones = make_zones(
        tables=[
            TableZone(id="A", counting_polygon=SQUARE),
            TableZone(id="B", counting_polygon=[(80, 0), (180, 0), (180, 100), (80, 100)]),
        ],
        ignore=[],
    )
    boxes = np.array([[85, 40, 95, 60]])  # x=90 lies in both; closer to A's centre (50) than B's (130)
    assert assign_to_tables(boxes, zones, "center").tolist() == [0]


def test_validation_reports_errors_and_warnings():
    cfg = ZoneSettings()
    zones = make_zones(
        tables=[
            TableZone(id="ok", counting_polygon=SQUARE),
            TableZone(id="bowtie", counting_polygon=BOW_TIE),
            TableZone(id="tiny", counting_polygon=[(300, 150), (302, 150), (302, 152)]),
            TableZone(id="overlap", counting_polygon=[(50, 0), (150, 0), (150, 100), (50, 100)]),
        ]
    )
    problems = {(p.zone_id, p.severity) for p in validate_zones(zones, cfg)}
    assert ("bowtie", "error") in problems
    assert ("tiny", "error") in problems
    assert ("ok", "warning") in problems  # overlaps "overlap"
    assert not any(p[0] == "ok" and p[1] == "error" for p in problems)


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        make_zones(
            tables=[TableZone(id="T1", counting_polygon=SQUARE), TableZone(id="T1", counting_polygon=SQUARE)]
        )


def test_save_load_roundtrip_and_copy(tmp_path: Path):
    zones = make_zones()
    path = tmp_path / "zones" / "cam1.json"
    save_zones(zones, path)
    assert load_zones(path) == zones
    copied = copy_zones(zones, "cam2", frame_size=(800, 400))
    assert copied.camera_id == "cam2" and copied.reference_size == (800, 400)


def test_example_zone_file_is_valid():
    zones = load_zones(ROOT_DIR / "configs" / "zones" / "example.json")
    assert [t.id for t in zones.tables] == ["T1", "T2"]
    assert not [p for p in validate_zones(zones, ZoneSettings()) if p.severity == "error"]
