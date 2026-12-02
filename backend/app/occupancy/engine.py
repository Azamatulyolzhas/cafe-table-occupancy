"""OccupancyStrategy interface and the default engine (one state machine per table)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Protocol

from app.config import OccupancySettings
from app.domain import ManualAction
from app.occupancy.models import StatusChange, TableObservation, TableState
from app.occupancy.state_machine import TableStateMachine
from app.zones.models import CameraZones

log = logging.getLogger(__name__)


class OccupancyStrategy(Protocol):
    """Decides table statuses for one camera. Swap it to change the logic without touching the pipeline."""

    def set_zones(self, zones: CameraZones, now: float) -> None: ...
    def update(self, observations: Mapping[str, TableObservation], now: float) -> list[StatusChange]: ...
    def pause(self, now: float) -> list[StatusChange]: ...
    def resume(self, now: float) -> list[StatusChange]: ...
    def manual(self, table_id: str, action: ManualAction, now: float) -> list[StatusChange]: ...
    def snapshot(self) -> list[TableState]: ...


class TimerOccupancyEngine:
    """Default strategy: enter/leave timers with count smoothing, per-table thresholds."""

    def __init__(self, camera_id: str, cfg: OccupancySettings) -> None:
        self.camera_id = camera_id
        self.cfg = cfg
        self._tables: dict[str, TableStateMachine] = {}

    def set_zones(self, zones: CameraZones, now: float) -> None:
        """Apply a (new) layout. Tables whose id is kept keep their status and timers."""
        old = self._tables
        self._tables = {}
        for zone in zones.tables:
            cfg = self.cfg.with_overrides(zone.overrides)
            machine = old.get(zone.id)
            if machine is None:
                machine = TableStateMachine(self.camera_id, zone.id, zone.label, cfg, now)
            else:
                machine.reconfigure(cfg, zone.label)
            self._tables[zone.id] = machine
        removed = set(old) - set(self._tables)
        if removed:
            log.info("%s: tables removed from layout: %s", self.camera_id, sorted(removed))

    def update(self, observations: Mapping[str, TableObservation], now: float) -> list[StatusChange]:
        changes: list[StatusChange] = []
        for table_id, machine in self._tables.items():
            obs = observations.get(table_id) or TableObservation(table_id)
            changes.extend(machine.update(obs, now))
        return changes

    def pause(self, now: float) -> list[StatusChange]:
        return [change for machine in self._tables.values() for change in machine.pause(now)]

    def resume(self, now: float) -> list[StatusChange]:
        return [change for machine in self._tables.values() for change in machine.resume(now)]

    def manual(self, table_id: str, action: ManualAction, now: float) -> list[StatusChange]:
        if table_id not in self._tables:
            raise KeyError(table_id)
        return self._tables[table_id].manual(action, now)

    def snapshot(self) -> list[TableState]:
        return [machine.snapshot() for machine in self._tables.values()]
