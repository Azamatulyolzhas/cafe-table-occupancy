"""Pipeline end to end on the simulated camera: no camera, no model, temporary SQLite."""

import time
from pathlib import Path

import numpy as np
import pytest
import supervision as sv

from app.config import ROOT_DIR, load_settings
from app.domain import Frame, SourceStatus, TableStatus
from app.events import EventBus
from app.pipeline.manager import PipelineManager, ZoneValidationError
from app.storage import Repository, init_db, make_engine
from app.zones import CameraZones, TableZone
from app.zones.io import load_zones


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def settings(tmp_path: Path):
    return load_settings(
        database={"url": f"sqlite:///{(tmp_path / 'p.db').as_posix()}"},
        zones={"dir": str(tmp_path / "zones")},
        occupancy={"enter_seconds": 1, "leave_seconds": 2, "presence_hold_seconds": 0.5, "clock": "video"},
        pipeline={"detect_fps": 20},
    )


def test_simulated_camera_reaches_occupied_and_logs_events(settings):
    repo = Repository(init_db(make_engine(settings.database.resolved_url())))
    bus = EventBus()
    received = []
    bus.add_callback(received.append)
    manager = PipelineManager(settings, bus, repo)
    worker = manager.start_simulation(speed=1.0, seed=1)
    worker.source.sim.seat_party(0, 2)  # type: ignore[attr-defined]
    try:
        assert wait_until(lambda: any(s.status is TableStatus.OCCUPIED for s in worker.snapshot()), 15)
        assert worker.status().source is SourceStatus.LIVE
        assert worker.status().detect_fps > 0
    finally:
        manager.stop()
    history = repo.history("sim", "T1")
    assert TableStatus.OCCUPIED.value in [h.new_status for h in history]
    assert any(e["type"] == "status_change" for e in received)
    assert any(e["type"] == "tables" for e in received)


class _FlakySource:
    """A source that delivers one frame and then goes silent (camera unplugged)."""

    camera_id = "cam1"

    def __init__(self) -> None:
        self.status = SourceStatus.LIVE
        self.native_fps = 10.0
        self._frame = Frame(np.zeros((100, 100, 3), np.uint8), 1, time.time(), None)
        self.last_frame_at = self._frame.wall_ts

    def start(self) -> None: ...
    def close(self) -> None: ...
    def peek(self):
        return self._frame

    def wait_newer(self, after_seq, timeout=1.0):
        if after_seq < 1:
            return self._frame
        time.sleep(min(timeout, 0.05))
        return None


def test_outage_marks_tables_unknown(settings):
    from app.detection.base import FakeDetector
    from app.pipeline.worker import CameraWorker
    from app.tracking.base import NullTracker

    settings = settings.model_copy(
        update={"source": settings.source.model_copy(update={"outage_seconds": 0.3})}
    )
    zones = CameraZones(
        camera_id="cam1",
        reference_size=(100, 100),
        tables=[TableZone(id="T1", counting_polygon=[(0, 0), (60, 0), (60, 60), (0, 60)])],
    )
    bus = EventBus()
    alerts = []
    bus.add_callback(lambda e: alerts.append(e) if e["type"] == "alert" else None)
    worker = CameraWorker(
        "cam1",
        _FlakySource(),
        FakeDetector({1: "person"}, sv.Detections.empty()),
        NullTracker(),
        settings,
        bus,
        None,
        zones,
    )
    worker.start()
    try:
        assert wait_until(lambda: [s.status for s in worker.snapshot()] == [TableStatus.UNKNOWN], 5)
        assert worker.status().source is SourceStatus.OFFLINE
        assert alerts and alerts[0]["kind"] == "camera_offline"
    finally:
        worker.stop()


def test_save_zones_validates_and_applies_live(settings):
    manager = PipelineManager(settings, EventBus(), None)
    bad = CameraZones(
        camera_id="cam1",
        reference_size=(100, 100),
        tables=[TableZone(id="T1", counting_polygon=[(0, 0), (100, 100), (100, 0), (0, 100)])],
    )
    with pytest.raises(ZoneValidationError):
        manager.save_zones(bad)
    good = load_zones(ROOT_DIR / "configs" / "zones" / "example.json").model_copy(
        update={"camera_id": "cam1"}
    )
    manager.save_zones(good)
    assert settings.zones_path("cam1").exists()
