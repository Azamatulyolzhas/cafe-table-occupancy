"""End-to-end logic test on the simulator: real thresholds, no camera, no model."""

from app.config import ROOT_DIR, OccupancySettings
from app.domain import TableStatus
from app.simulation.run import simulate
from app.simulation.simulator import SimConfig, Simulator
from app.zones import load_zones

ZONES = load_zones(ROOT_DIR / "configs" / "zones" / "example.json")
OCC = OccupancySettings(enter_seconds=5, leave_seconds=20, presence_hold_seconds=1.5)


def test_scripted_party_occupies_and_frees_its_table():
    # Entrance bottom-left: the walk to T1 must not cross T2 (T2 has enter_seconds=3 in example.json,
    # so walking through it for ~3 s would occupy it - a known limit until SeatedFilter exists).
    cfg = SimConfig(arrivals_per_minute=0, staff_count=0, stay_seconds=(60, 60), entrance=(0.15, 0.98))
    sim = Simulator(ZONES, cfg, seed=1)
    sim.seat_party(0, 2)
    result = simulate(ZONES, OCC, "bottom_center", duration_s=150, simulator=sim)
    t1 = [e.new for e in result.events if e.table_id == "T1"]
    assert t1 == [TableStatus.CHECKING, TableStatus.OCCUPIED, TableStatus.CHECKING, TableStatus.FREE]
    # The party may cross T2's corner on the way, but only briefly: T2 never becomes OCCUPIED.
    assert not [e for e in result.events if e.table_id == "T2" and e.new is TableStatus.OCCUPIED]


def test_random_guests_match_ground_truth_outside_confirmation_delays():
    result = simulate(ZONES, OCC, "bottom_center", duration_s=1800, sim_cfg=SimConfig(staff_count=0), seed=7)
    assert result.samples > 1000
    assert result.agreement > 0.97
    assert any(e.new is TableStatus.OCCUPIED for e in result.events)


def test_single_short_waiter_stop_does_not_occupy():
    # A waiter stands 2.5 s at the edge of T1, then walks to the exit. Presence (stop + walk out +
    # presence_hold) stays below enter_seconds, so the table must not become OCCUPIED.
    sim = Simulator(ZONES, SimConfig(arrivals_per_minute=0, staff_count=0, miss_probability=0), seed=3)
    waiter = sim._spawn("staff", (400.0, 600.0), None)  # inside T1, near its bottom-right corner
    waiter.state, waiter.until = "seated", 2.5  # "seated" = stay until `until`, then leave
    result = simulate(ZONES, OCC, "bottom_center", duration_s=60, simulator=sim)
    assert TableStatus.OCCUPIED not in {e.new for e in result.events}
    # Known limitation until StaffClassifier exists: a waiter standing longer than
    # enter_seconds at one table does make it OCCUPIED (see occupancy/filters.py).
