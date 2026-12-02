import numpy as np
import pytest

from app.config import OccupancyOverrides, OccupancySettings
from app.domain import Frame, ManualAction, TableStatus
from app.occupancy import TableObservation, TimerOccupancyEngine
from app.occupancy.clock import VideoClock, WallClock
from app.occupancy.smoothing import CountSmoother
from app.occupancy.state_machine import TableStateMachine
from app.zones import CameraZones, TableZone

CFG = OccupancySettings(
    enter_seconds=5,
    leave_seconds=10,
    presence_hold_seconds=1,
    count_increase_delay=2,
    count_decrease_delay=4,
    count_empty_delay=4,
    count_history_size=5,
)
S, C, O, U = TableStatus.FREE, TableStatus.CHECKING, TableStatus.OCCUPIED, TableStatus.UNKNOWN


def feed(machine: TableStateMachine, guests: int, start: float, end: float, dt: float = 0.5):
    """Feed the same observation from start to end (inclusive); return all changes."""
    changes, t = [], start
    while t <= end + 1e-9:
        changes += machine.update(TableObservation("T1", guests=guests), t)
        t += dt
    return changes


def make(cfg: OccupancySettings = CFG) -> TableStateMachine:
    return TableStateMachine("cam1", "T1", "Table 1", cfg, now=0)


# ------------------------------------------------------------------ state machine


def test_guests_become_occupied_after_enter_seconds():
    m = make()
    changes = feed(m, 2, 0, 4.5)
    assert [c.new for c in changes] == [C]
    assert m.phase == "arriving"
    changes = feed(m, 2, 5, 5)
    assert [c.new for c in changes] == [O]
    assert changes[0].effective_at == 0  # session starts when guests arrived
    assert m.session_started == 0


def test_passer_by_does_not_occupy():
    m = make()
    feed(m, 1, 0, 2)
    changes = feed(m, 0, 2.5, 6)
    assert m.status is S
    assert [c.new for c in changes] == [S]


def test_short_detection_gaps_are_ignored():
    m = make()
    feed(m, 1, 0, 3)
    feed(m, 0, 3.5, 3.5)  # one missed frame, within presence_hold
    feed(m, 1, 4, 6)
    assert m.status is O


def test_leaving_needs_leave_seconds_and_effective_time_is_last_seen():
    m = make()
    feed(m, 2, 0, 20)
    changes = feed(m, 0, 20.5, 29.5)
    assert [c.new for c in changes] == [C] and m.phase == "leaving"
    assert changes[0].effective_at == 20  # last seen at 20
    changes = feed(m, 0, 30, 30)
    assert [c.new for c in changes] == [S]
    assert changes[0].effective_at == 20
    assert m.session_started is None


def test_guests_coming_back_keep_the_session():
    m = make()
    feed(m, 2, 0, 20)
    feed(m, 0, 20.5, 25)
    changes = feed(m, 1, 25.5, 26)
    assert [c.new for c in changes] == [O]
    assert m.session_started == 0


def test_zero_delays_pass_through_checking_in_one_update():
    m = make(CFG.model_copy(update={"enter_seconds": 0, "leave_seconds": 0, "presence_hold_seconds": 0}))
    assert [c.new for c in m.update(TableObservation("T1", 1), 0)] == [C, O]
    assert [c.new for c in m.update(TableObservation("T1", 0), 1)] == [C, S]


def test_after_leave_needs_cleaning_and_manual_cleaned():
    m = make(CFG.model_copy(update={"after_leave_status": "needs_cleaning"}))
    feed(m, 2, 0, 10)
    feed(m, 0, 10.5, 25)
    assert m.status is TableStatus.NEEDS_CLEANING
    # A passer-by must not "clean" the table.
    feed(m, 1, 26, 27)
    feed(m, 0, 27.5, 30)
    assert m.status is TableStatus.NEEDS_CLEANING
    changes = m.manual(ManualAction.CLEANED, 31)
    assert [(c.new, c.source) for c in changes] == [(S, "manual")]


def test_staff_presence_confirms_cleaning():
    m = make(CFG.model_copy(update={"after_leave_status": "needs_cleaning", "clean_confirm_seconds": 3}))
    feed(m, 2, 0, 10)
    feed(m, 0, 10.5, 25)
    t = 26.0
    while t <= 29:
        m.update(TableObservation("T1", guests=0, staff_present=True), t)
        t += 0.5
    assert m.status is S


def test_reserve_is_logged_without_status_change():
    m = make()
    changes = m.manual(ManualAction.RESERVE, 1)
    assert len(changes) == 1 and changes[0].old == changes[0].new == S and changes[0].reserved
    assert m.manual(ManualAction.RESERVE, 2) == []  # already reserved
    assert m.manual(ManualAction.UNRESERVE, 3)[0].reserved is False
    assert m.manual(ManualAction.CLEANED, 4) == []  # nothing to clean


def test_pause_and_resume():
    m = make()
    feed(m, 2, 0, 10)
    assert [c.new for c in m.pause(11)] == [U]
    assert m.update(TableObservation("T1", 3), 12) == []  # ignored while offline
    assert [c.new for c in m.resume(20)] == [S]  # known state after outage
    assert [c.new for c in feed(m, 2, 20, 25)] == [C, O]


# ------------------------------------------------------------------ smoothing


def test_count_smoother_delays():
    s = CountSmoother(increase_delay=2, decrease_delay=4, empty_delay=3, history_size=5)
    assert s.update(2, 0) == 0
    assert s.update(2, 1) == 0
    assert s.update(2, 2) == 2  # held for increase_delay
    assert s.update(1, 3) == 2  # one noisy reading cannot win the vote
    for t in range(4, 12):
        s.update(1, t)
    assert s.stable == 1  # after decrease_delay
    s.update(0, 12)
    s.update(0, 14)
    assert s.update(0, 15) == 0  # empty after empty_delay of zeros


# ------------------------------------------------------------------ engine


def zones_two_tables() -> CameraZones:
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    return CameraZones(
        camera_id="cam1",
        reference_size=(100, 100),
        tables=[
            TableZone(id="T1", counting_polygon=square),
            TableZone(id="T2", counting_polygon=square, overrides=OccupancyOverrides(enter_seconds=1)),
        ],
    )


def test_engine_per_table_overrides_and_layout_changes():
    engine = TimerOccupancyEngine("cam1", CFG)
    engine.set_zones(zones_two_tables(), 0)
    for t in (0, 0.5, 1.0, 1.5):
        engine.update({"T1": TableObservation("T1", 1), "T2": TableObservation("T2", 1)}, t)
    states = {s.table_id: s.status for s in engine.snapshot()}
    assert states == {"T1": C, "T2": O}  # T2 has enter_seconds=1

    # Editing the layout keeps the state of tables that still exist.
    zones = zones_two_tables()
    engine.set_zones(zones.model_copy(update={"tables": zones.tables[1:]}), 2)
    assert [(s.table_id, s.status) for s in engine.snapshot()] == [("T2", O)]
    with pytest.raises(KeyError):
        engine.manual("T1", ManualAction.RESERVE, 3)


# ------------------------------------------------------------------ clocks


def frame(wall: float, video: float | None = None) -> Frame:
    return Frame(np.zeros((1, 1, 3), np.uint8), 0, wall, video)


def test_wall_clock_time_scale():
    clock = WallClock(time_scale=60)
    assert clock.now(frame(100)) == 100
    assert clock.now(frame(101)) == 160


def test_video_clock_is_independent_of_processing_speed_and_survives_loops():
    clock = VideoClock(time_scale=10)
    assert clock.now(frame(100, 0.0)) == 100
    assert clock.now(frame(500, 1.0)) == 110  # wall time does not matter
    assert clock.now(frame(501, 2.0)) == 120
    assert clock.now(frame(502, 0.0)) == 130  # looped: keeps increasing by one step
