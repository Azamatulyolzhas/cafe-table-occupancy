"""NEEDS_CLEANING from the table_dirty model: votes, state machine, monitor, manager. No model needed."""

from pathlib import Path

import numpy as np
import pytest
import supervision as sv

from app.config import CleanlinessSettings, OccupancySettings, load_settings
from app.detection.base import FakeDetector
from app.domain import Frame, ManualAction, TableStatus
from app.events import EventBus
from app.occupancy import TableObservation
from app.occupancy.cleanliness import CleanlinessVotes
from app.occupancy.state_machine import TableStateMachine
from app.pipeline.cleanliness import CleanlinessMonitor
from app.pipeline.manager import PipelineManager
from app.zones import CameraZones, TableZone

F, C, O, N = TableStatus.FREE, TableStatus.CHECKING, TableStatus.OCCUPIED, TableStatus.NEEDS_CLEANING
CFG = OccupancySettings(
    enter_seconds=2,
    leave_seconds=4,
    presence_hold_seconds=0.5,
    count_increase_delay=0,
    count_decrease_delay=0,
    count_empty_delay=0,
)


def feed(m: TableStateMachine, start: float, end: float, guests: int = 0, dirty: bool | None = None):
    changes, t = [], start
    while t <= end + 1e-9:
        changes += m.update(TableObservation("T1", guests=guests, dirty=dirty), t)
        t += 0.5
    return changes


def seated_then_left(cfg: OccupancySettings = CFG) -> TableStateMachine:
    """Guests sat from 0 to 5 s; at 5.5 they are gone and the leave timer runs."""
    m = TableStateMachine("cam1", "T1", "T1", cfg, now=0)
    feed(m, 0, 5, guests=2)
    assert m.status is O
    return m


# ------------------------------------------------------------------ votes


def test_votes_need_a_streak_and_hold_until_the_opposite_streak():
    v = CleanlinessVotes(check_interval_seconds=5, confirm_checks=3)
    assert v.due("T1", 0) and v.verdict("T1") is None
    v.add("T1", True, 0)
    assert not v.due("T1", 4.9) and v.due("T1", 5)
    v.add("T1", True, 5)
    assert v.verdict("T1") is None
    v.add("T1", True, 10)
    assert v.verdict("T1") is True
    v.add("T1", False, 15)  # one clean answer (e.g. a missed box) does not flip it
    v.add("T1", True, 20)
    v.add("T1", False, 25)
    v.add("T1", False, 30)
    assert v.verdict("T1") is True
    v.add("T1", False, 35)
    assert v.verdict("T1") is False
    v.reset("T1")
    assert v.verdict("T1") is None and v.due("T1", 35)


def test_votes_forget_tables_removed_from_layout():
    v = CleanlinessVotes(1, 1)
    v.add("T1", True, 0)
    v.add("T2", True, 0)
    v.keep_only(["T2"])
    assert v.verdict("T1") is None and v.verdict("T2") is True


# ------------------------------------------------------------------ state machine


@pytest.mark.parametrize(
    ("after_leave", "dirty", "expected"),
    [
        ("free", True, N),  # the model wins over the configured default
        ("needs_cleaning", False, F),
        ("free", None, F),  # no verdict: configured default
        ("needs_cleaning", None, N),
    ],
)
def test_status_after_leaving_follows_the_verdict(after_leave, dirty, expected):
    m = seated_then_left(CFG.model_copy(update={"after_leave_status": after_leave}))
    changes = feed(m, 5.5, 10, dirty=dirty)
    assert [c.new for c in changes] == [C, expected]
    assert changes[-1].max_people == 2


def test_free_table_becomes_dirty_and_clean_again_by_the_model():
    m = TableStateMachine("cam1", "T1", "T1", CFG, now=0)
    assert feed(m, 0, 1, dirty=None) == []
    changes = feed(m, 1.5, 2, dirty=True)
    assert [c.new for c in changes] == [N] and changes[0].source == "auto"
    changes = feed(m, 2.5, 3, dirty=False)
    assert [c.new for c in changes] == [F]


def test_guests_at_a_dirty_table_still_occupy_it():
    m = TableStateMachine("cam1", "T1", "T1", CFG, now=0)
    feed(m, 0, 1, dirty=True)
    assert m.status is N
    feed(m, 1.5, 4, guests=1)  # the monitor sends no verdict while guests sit
    assert m.status is O


def test_manual_cleaned_wins_until_the_model_sees_the_table_clean():
    m = TableStateMachine("cam1", "T1", "T1", CFG, now=0)
    feed(m, 0, 1, dirty=True)
    assert [c.new for c in m.manual(ManualAction.CLEANED, 1.2)] == [F]
    assert feed(m, 1.5, 5, dirty=True) == []  # a false "dirty" does not bring it back
    feed(m, 5.5, 5.5, dirty=False)
    assert [c.new for c in feed(m, 6, 6, dirty=True)] == [N]  # seen clean once: the model counts again


def test_manual_block_ends_when_new_guests_arrive():
    m = TableStateMachine("cam1", "T1", "T1", CFG, now=0)
    feed(m, 0, 0, dirty=True)
    m.manual(ManualAction.CLEANED, 0.2)
    feed(m, 0.5, 5.5, guests=2)
    assert [c.new for c in feed(m, 6, 12, dirty=True)] == [C, N]


# ------------------------------------------------------------------ monitor (CV side)


def zones() -> CameraZones:
    return CameraZones(
        camera_id="cam1",
        reference_size=(200, 100),
        tables=[
            TableZone(id="T1", counting_polygon=[(0, 0), (100, 0), (100, 100), (0, 100)]),
            TableZone(id="T2", counting_polygon=[(100, 0), (200, 0), (200, 100), (100, 100)]),
        ],
    )


def dirty_box(x1: float, conf: float = 0.9, class_id: int = 0) -> sv.Detections:
    """A loose box (wider than the table) whose centre lies in the table at x1..x1+100."""
    return sv.Detections(
        xyxy=np.array([[x1 - 20, 10, x1 + 110, 90]], dtype=float),
        confidence=np.array([conf]),
        class_id=np.array([class_id]),
    )


FRAME = Frame(np.zeros((100, 200, 3), np.uint8), 1, 0.0)
EMPTY = {"T1": TableObservation("T1"), "T2": TableObservation("T2")}


def monitor(detections: sv.Detections) -> tuple[CleanlinessMonitor, FakeDetector]:
    detector = FakeDetector({0: "table_dirty", 1: "chair"}, detections)
    cfg = CleanlinessSettings(enabled=True, check_interval_seconds=5, confirm_checks=2, confidence=0.5)
    return CleanlinessMonitor(detector, cfg), detector


def test_monitor_confirms_dirty_and_clean_tables_with_one_model_call_per_check():
    mon, detector = monitor(dirty_box(0))
    out = {}
    for t in (0, 1, 2, 5):  # checks at 0 and 5 only
        out = mon.observe(FRAME, zones(), EMPTY, t)
    assert detector.calls == 2 and mon.checks == 2
    assert out["T1"].dirty is True and out["T2"].dirty is False


def test_monitor_skips_tables_with_guests_and_low_confidence_or_other_classes():
    mon, detector = monitor(dirty_box(0, conf=0.3))
    seated = {"T1": TableObservation("T1", guests=2), "T2": TableObservation("T2")}
    for t in (0, 5):
        out = mon.observe(FRAME, zones(), seated, t)
    assert out["T1"].dirty is None  # guests: never asked
    detector.next = dirty_box(100, class_id=1)  # a chair, not a dirty table
    out = mon.observe(FRAME, zones(), EMPTY, 10)
    assert out["T2"].dirty is False


def test_monitor_survives_a_failing_model():
    mon, detector = monitor(dirty_box(0))

    def boom(image):
        raise RuntimeError("GPU lost")

    detector.detect = boom  # type: ignore[method-assign]
    out = mon.observe(FRAME, zones(), EMPTY, 0)
    assert out["T1"].dirty is None and mon.checks == 0


# ------------------------------------------------------------------ manager


def test_manager_builds_one_shared_cleanliness_model_only_when_enabled(tmp_path: Path):
    made = []

    def factory(settings):
        made.append(1)
        return FakeDetector({0: "table_dirty"})

    off = load_settings(zones={"dir": str(tmp_path)})
    assert PipelineManager(off, EventBus(), None, cleanliness_factory=factory)._cleanliness_monitor() is None
    on = load_settings(zones={"dir": str(tmp_path)}, cleanliness={"enabled": True})
    manager = PipelineManager(on, EventBus(), None, cleanliness_factory=factory)
    a, b = manager._cleanliness_monitor(), manager._cleanliness_monitor()
    assert a is not None and b is not None and a is not b and a.detector is b.detector
    assert made == [1]


def test_missing_cleanliness_weights_explain_what_to_do(tmp_path: Path):
    settings = load_settings(cleanliness={"enabled": True, "checkpoint": str(tmp_path / "none.pth")})
    with pytest.raises(FileNotFoundError, match="TASK = table_dirty"):
        PipelineManager(settings, EventBus(), None)._cleanliness_monitor()


def test_cleanliness_detection_settings_use_their_own_model():
    settings = load_settings(cleanliness={"backend": "openvino", "confidence": 0.6})
    cfg = settings.cleanliness.detection_settings(settings.detection)
    assert cfg.confidence == 0.6 and cfg.backend == "openvino"
    assert cfg.openvino_model_path().name == "rfdetr-nano-table_dirty.xml"
