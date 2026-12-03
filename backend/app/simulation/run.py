"""Drive the real occupancy engine with simulated detections (no camera, no model)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.config import Anchor, FilterSettings, OccupancySettings
from app.domain import TableStatus
from app.occupancy.engine import TimerOccupancyEngine
from app.occupancy.models import StatusChange
from app.pipeline.guests import GuestSelector
from app.pipeline.observe import build_observations
from app.simulation.simulator import SimConfig, Simulator
from app.zones.models import CameraZones

log = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    events: list[StatusChange] = field(default_factory=list)
    samples: int = 0
    agree: int = 0  # samples where "occupied" (incl. confirming) matched the ground truth
    false_occupied: int = 0  # samples shown occupied while nobody sat there
    missed_occupied: int = 0  # samples shown free while guests sat there
    staff_flags: int = 0  # person-frames recognised as staff

    @property
    def agreement(self) -> float:
        return self.agree / self.samples if self.samples else 1.0


def simulate(
    zones: CameraZones,
    occupancy: OccupancySettings,
    anchor: Anchor,
    duration_s: float,
    fps: float = 2.0,
    sim_cfg: SimConfig | None = None,
    seed: int = 0,
    start_time: float = 1_700_000_000.0,
    simulator: Simulator | None = None,
    tolerance_s: float | None = None,
    walk_margin_s: float = 15.0,
    filters: FilterSettings | None = None,
) -> SimulationResult:
    """Run ``duration_s`` seconds of scene time at ``fps`` processed frames per second.

    A table counts as occupied in the output while OCCUPIED, AWAY or
    CHECKING(leaving). Agreement skips ``tolerance_s`` after every real change
    of a table (guests sat down / stood up): the confirmation delays and the
    walk to and from the table are expected latency, not errors. The default
    tolerance is enter + leave delay plus ``walk_margin_s``.

    ``filters`` runs the same guest selection as the live pipeline (settled
    filter, roaming-staff classifier); None counts everybody in a zone.
    """
    sim = simulator or Simulator(zones, sim_cfg or SimConfig(), seed=seed)
    engine = TimerOccupancyEngine(zones.camera_id, occupancy)
    engine.set_zones(zones, start_time)
    result = SimulationResult()
    dt = 1.0 / fps
    steps = int(duration_s * fps)
    tolerance = (
        tolerance_s
        if tolerance_s is not None
        else occupancy.enter_seconds + occupancy.leave_seconds + walk_margin_s
    )
    selector = GuestSelector(filters, anchor) if filters is not None else None
    last_truth: dict[str, bool] = {}
    changed_at: dict[str, float] = {}
    for i in range(steps):
        sim.step(dt)
        now = start_time + sim.time
        people = sim.detections()
        if selector is None:
            observations = build_observations(people, zones, anchor)
        else:
            selection = selector.select(people, zones, now)
            observations = build_observations(
                people,
                zones,
                anchor,
                selection.staff,
                eligible=selection.eligible,
                table_index=selection.table_index,
            )
            result.staff_flags += int(selection.staff.sum())
        result.events.extend(engine.update(observations, now))
        truth = sim.truth()
        for state in engine.snapshot():
            really = truth[state.table_id] > 0
            if last_truth.get(state.table_id) != really:
                last_truth[state.table_id], changed_at[state.table_id] = really, sim.time
            if sim.time - changed_at[state.table_id] < tolerance:
                continue
            occupied = state.status in (TableStatus.OCCUPIED, TableStatus.AWAY) or (
                state.status is TableStatus.CHECKING and state.phase == "leaving"
            )
            result.samples += 1
            result.agree += int(occupied == really)
            result.false_occupied += int(occupied and not really)
            result.missed_occupied += int(really and not occupied)
        if i and i % int(60 * fps) == 0:
            log.debug("t=%.0fs occupied=%s", sim.time, {k: v for k, v in truth.items() if v})
    return result
