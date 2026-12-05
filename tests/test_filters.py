"""Guest filters: settled (passers-by) and roaming staff (waiters)."""

import numpy as np
import supervision as sv

from app.config import ROOT_DIR, FilterSettings, OccupancySettings
from app.pipeline.guests import GuestSelector
from app.simulation.run import simulate
from app.simulation.simulator import SimConfig
from app.zones import CameraZones, IgnoreZone, TableZone, load_zones

CFG = FilterSettings(settle_seconds=3, visit_seconds=2, guest_confirm_seconds=30, move_ratio=0.35)
BOX_H = 100.0


def table(tid: str, x0: float) -> TableZone:
    return TableZone(id=tid, counting_polygon=[(x0, 0), (x0 + 200, 0), (x0 + 200, 300), (x0, 300)])


ZONES = CameraZones(
    camera_id="c",
    reference_size=(1000, 400),
    tables=[table("A", 0), table("B", 300), table("C", 600)],
    ignore=[IgnoreZone(id="bar", polygon=[(900, 0), (1000, 0), (1000, 400), (900, 400)])],
)


def person(track_id: int, x: float, y: float) -> tuple[int, float, float]:
    return track_id, x, y


def dets(*people: tuple[int, float, float]) -> sv.Detections:
    """Boxes whose bottom-centre is (x, y)."""
    if not people:
        return sv.Detections.empty()
    xyxy = np.array([[x - 20, y - BOX_H, x + 20, y] for _, x, y in people], dtype=float)
    return sv.Detections(
        xyxy=xyxy, tracker_id=np.array([t for t, _, _ in people]), class_id=np.zeros(len(people))
    )


def run(selector: GuestSelector, frames: list[tuple[float, list]]) -> list:
    return [(t, selector.select(dets(*ps), ZONES, t)) for t, ps in frames]


def timeline(points: list[tuple[float, float, float]], track_id: int = 1, dt: float = 0.5):
    """[(t_start, t_end, (x, y))] -> frames every dt with one person."""
    frames = []
    for start, end, (x, y) in points:
        t = start
        while t < end - 1e-9:
            frames.append((t, [person(track_id, x, y)]))
            t += dt
    return frames


def test_passer_by_never_counts_but_a_settled_guest_does():
    selector = GuestSelector(CFG, "bottom_center")
    # Walks across table A (x 20 -> 180 in 4 s): never still.
    walk = [(t * 0.5, [person(1, 20 + t * 20, 150)]) for t in range(8)]
    assert not any(sel.eligible[0] for _, sel in run(selector, walk))
    # Sits at table B: counts after settle_seconds, and keeps counting while shifting a little.
    sit = timeline([(10, 16, (400, 150))], track_id=2)
    results = run(selector, sit)
    assert [sel.eligible[0] for t, sel in results if t < 13] == [False] * 6
    assert all(sel.eligible[0] for t, sel in results if t >= 13)
    shift = run(selector, [(16.5, [person(2, 440, 150)])])  # moved 0.4 x box height
    assert shift[0][1].eligible[0]


def test_people_in_ignore_zones_never_count():
    selector = GuestSelector(CFG, "bottom_center")
    results = run(selector, timeline([(0, 10, (950, 150))]))
    assert not any(sel.eligible[0] for _, sel in results)


def test_waiter_visiting_two_tables_becomes_staff():
    selector = GuestSelector(CFG, "bottom_center")
    frames = timeline([(0, 3, (100, 150)), (3, 4, (250, 350)), (4, 7, (400, 150)), (7, 8, (550, 350))])
    frames += timeline([(8, 12, (700, 150))])
    results = run(selector, frames)
    staff_at = [t for t, sel in results if sel.staff[0]]
    assert staff_at and staff_at[0] == 7  # left the second table after standing still there
    assert all(sel.staff[0] for t, sel in results if t >= 7)  # sticky


def test_guest_walking_past_other_tables_is_not_staff():
    selector = GuestSelector(CFG, "bottom_center")
    # Walks through A and B without stopping, then sits at C for a long time.
    walk = [(t * 0.5, [person(1, 20 + t * 40, 150)]) for t in range(15)]
    sit = timeline([(7.5, 60, (700, 150))])
    results = run(selector, walk + sit)
    assert not any(sel.staff[0] for _, sel in results)
    assert results[-1][1].eligible[0]


def test_confirmed_guest_visiting_friends_stays_a_guest():
    selector = GuestSelector(CFG, "bottom_center")
    frames = timeline([(0, 40, (100, 150)), (40, 41, (250, 350)), (41, 45, (400, 150)), (45, 46, (550, 350))])
    frames += timeline([(46, 50, (700, 150))])
    assert not any(sel.staff[0] for _, sel in run(selector, frames))


def test_untracked_people_follow_config():
    on = GuestSelector(CFG, "bottom_center").select(dets(person(-1, 100, 150)), ZONES, 0)
    off_cfg = CFG.model_copy(update={"count_untracked": False})
    off = GuestSelector(off_cfg, "bottom_center").select(dets(person(-1, 100, 150)), ZONES, 0)
    assert on.eligible[0] and not off.eligible[0]


def test_filters_cut_false_occupancy_from_waiters_on_the_simulator():
    zones = load_zones(ROOT_DIR / "configs" / "zones" / "example.json")
    occ = OccupancySettings(enter_seconds=5, leave_seconds=20, presence_hold_seconds=1.5)
    sim = SimConfig(staff_count=2)
    raw = simulate(zones, occ, "bottom_center", 1800, sim_cfg=sim, seed=4)
    filtered = simulate(zones, occ, "bottom_center", 1800, sim_cfg=sim, seed=4, filters=FilterSettings())
    assert raw.false_occupied / raw.samples > 0.08  # waiters really do fool the raw count
    assert filtered.false_occupied < raw.false_occupied / 3
    assert filtered.missed_occupied / filtered.samples < 0.01  # without losing real guests
    assert filtered.agreement > 0.95


def test_model_staff_class_marks_staff_without_roaming():
    selector = GuestSelector(CFG, "bottom_center")
    people = dets(person(1, 100, 150), person(2, 120, 150))
    sel = selector.select(people, ZONES, 0, model_staff=np.array([False, True]))
    assert sel.staff.tolist() == [False, True]
