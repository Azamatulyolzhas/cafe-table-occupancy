"""Per-table occupancy state machine. Pure logic: no CV, no I/O, explicit time.

    FREE --guests seen--> CHECKING(arriving) --enter_seconds--> OCCUPIED
      ^                     |  guests gone (passer-by)              |  guests gone
      +---------------------+                                      v
    FREE / NEEDS_CLEANING <--leave_seconds-- CHECKING(leaving) <---+
                                                |  guests back: OCCUPIED, same session
    FREE --model: dirty--> NEEDS_CLEANING
    NEEDS_CLEANING --model: clean | staff for clean_confirm_seconds | manual "cleaned"--> FREE
    any --pause() (camera offline)--> UNKNOWN --resume()--> FREE (known state)

* Presence tolerates detection gaps shorter than ``presence_hold_seconds``.
* ``obs.dirty`` is the confirmed verdict of the cleanliness model (occupancy/cleanliness.py),
  None when it is off or has no verdict yet. After guests leave the table goes to
  NEEDS_CLEANING / FREE by that verdict, else to ``after_leave_status``.
* A manual "cleaned" wins over the model: the table stays FREE until the model sees it
  clean once or new guests arrive, so a false "dirty" cannot bring the status back.
* AWAY (guests away, belongings on the table) is a TODO hook: see ``_belongings_keep_table``.

Structure follows the enter/leave/presence-hold design of
Restaurant-Table-Occupancy-Detection (MIT, Copyright (c) 2026 Zihad),
rewritten for our statuses. See THIRD_PARTY_LICENSES.md.
"""

from __future__ import annotations

import logging

from app.config import OccupancySettings
from app.domain import ManualAction, TableStatus
from app.occupancy.models import EventSource, Phase, StatusChange, TableObservation, TableState
from app.occupancy.smoothing import CountSmoother

log = logging.getLogger(__name__)

_MAX_TRANSITIONS_PER_STEP = 4  # lets zero delays pass through CHECKING within one update


class TableStateMachine:
    def __init__(self, camera_id: str, table_id: str, name: str, cfg: OccupancySettings, now: float) -> None:
        self.camera_id = camera_id
        self.table_id = table_id
        self.name = name
        self.cfg = cfg
        self.status = TableStatus.FREE
        self.phase: Phase | None = None
        self.reserved = False
        self.status_since = now
        self.session_started: float | None = None
        self.raw_people = 0
        self.track_ids: tuple[int, ...] = ()
        self._smoother = self._make_smoother(cfg)
        self._last_seen: float | None = None
        self._presence_started: float | None = None
        self._absence_started: float | None = None
        self._staff_since: float | None = None
        self._before_arrival = TableStatus.FREE  # where a passer-by returns the table to
        self._dirty_blocked = False  # manual "cleaned": ignore the model's "dirty" for now
        self._session_max = 0

    @staticmethod
    def _make_smoother(cfg: OccupancySettings) -> CountSmoother:
        return CountSmoother(
            cfg.count_increase_delay, cfg.count_decrease_delay, cfg.count_empty_delay, cfg.count_history_size
        )

    def reconfigure(self, cfg: OccupancySettings, name: str) -> None:
        """New thresholds or name (zones edited) without losing the current status."""
        self.cfg, self.name = cfg, name

    # ------------------------------------------------------------------ updates

    def update(self, obs: TableObservation, now: float) -> list[StatusChange]:
        if self.status is TableStatus.UNKNOWN:
            return []  # paused until resume()
        self.raw_people = obs.guests
        self.track_ids = tuple(sorted(obs.track_ids))
        stable = self._smoother.update(obs.guests, now)
        if self.session_started is not None:
            self._session_max = max(self._session_max, stable)

        if obs.dirty is False or obs.guests > 0:
            self._dirty_blocked = False  # seen clean, or a new visit begins
        if obs.guests > 0:
            self._last_seen = now
        present = self._last_seen is not None and now - self._last_seen <= self.cfg.presence_hold_seconds
        if present:
            if self._presence_started is None:
                self._presence_started = now
            self._absence_started = None
        else:
            if self._absence_started is None:
                # Absence began when guests were last seen, not when the hold expired.
                self._absence_started = self._last_seen if self._last_seen is not None else now
            self._presence_started = None

        changes: list[StatusChange] = []
        for _ in range(_MAX_TRANSITIONS_PER_STEP):
            before = (self.status, self.phase)
            changes.extend(self._step(present, obs, now))
            if (self.status, self.phase) == before:
                break
        return changes

    def _step(self, present: bool, obs: TableObservation, now: float) -> list[StatusChange]:
        status, cfg = self.status, self.cfg
        if status in (TableStatus.FREE, TableStatus.NEEDS_CLEANING) and present:
            self._before_arrival = status
            return self._move(TableStatus.CHECKING, now, self._presence_started or now, phase="arriving")

        if status is TableStatus.CHECKING and self.phase == "arriving":
            if not present:
                return self._move(self._before_arrival, now, now)  # passer-by: back to what it was
            assert self._presence_started is not None
            if now - self._presence_started >= cfg.enter_seconds:
                self.session_started = self._presence_started
                self._session_max = max(self._smoother.stable, self.raw_people)
                return self._move(TableStatus.OCCUPIED, now, self._presence_started)

        if status in (TableStatus.OCCUPIED, TableStatus.AWAY) and not present:
            if self._belongings_keep_table(obs):
                return [] if status is TableStatus.AWAY else self._move(TableStatus.AWAY, now, now)
            return self._move(TableStatus.CHECKING, now, self._absence_started or now, phase="leaving")

        if status is TableStatus.AWAY and present:
            return self._move(TableStatus.OCCUPIED, now, now)

        if status is TableStatus.CHECKING and self.phase == "leaving":
            if present:
                return self._move(TableStatus.OCCUPIED, now, now)  # came back: same session
            assert self._absence_started is not None
            if now - self._absence_started >= cfg.leave_seconds:
                left_at = self._absence_started
                self.session_started = None
                self._smoother.reset()
                dirty = cfg.after_leave_status == "needs_cleaning" if obs.dirty is None else obs.dirty
                target = TableStatus.NEEDS_CLEANING if dirty else TableStatus.FREE
                return self._move(target, now, left_at, max_people=self._session_max)

        if status is TableStatus.FREE and obs.dirty is True and not self._dirty_blocked:
            return self._move(TableStatus.NEEDS_CLEANING, now, now)

        if status is TableStatus.NEEDS_CLEANING:
            if obs.dirty is False:
                return self._move(TableStatus.FREE, now, now)
            return self._check_cleaned_by_staff(obs, now)
        return []

    def _belongings_keep_table(self, obs: TableObservation) -> bool:
        """TODO (AWAY): keep the table while personal items stay on it.

        Planned rule: no guests, but at least one belonging (laptop, handbag,
        backpack, cell phone) inside the table zone -> AWAY instead of leaving,
        with its own timeout. Needs object detection of belongings to be
        reliable on the client's camera angle first.
        """
        return False

    def _check_cleaned_by_staff(self, obs: TableObservation, now: float) -> list[StatusChange]:
        """NEEDS_CLEANING -> FREE once staff stood at the table for clean_confirm_seconds.

        Needs ``staff_present`` (roaming-staff classifier or a model `staff` class).
        """
        if not obs.staff_present:
            self._staff_since = None
            return []
        if self._staff_since is None:
            self._staff_since = now
        if now - self._staff_since >= self.cfg.clean_confirm_seconds:
            self._staff_since = None
            return self._move(TableStatus.FREE, now, now)
        return []

    # ------------------------------------------------------------------ control

    def pause(self, now: float) -> list[StatusChange]:
        """Camera offline: status becomes UNKNOWN and all timers stop."""
        if self.status is TableStatus.UNKNOWN:
            return []
        session_max = self._session_max if self.session_started is not None else None
        changes = self._move(TableStatus.UNKNOWN, now, now, source="system", max_people=session_max)
        self._reset_timers()
        self.session_started = None
        return changes

    def resume(self, now: float) -> list[StatusChange]:
        """Camera back: start again from a known state (FREE). Timers start over."""
        if self.status is not TableStatus.UNKNOWN:
            return []
        self._reset_timers()
        return self._move(TableStatus.FREE, now, now, source="system")

    def manual(self, action: ManualAction, now: float) -> list[StatusChange]:
        if action is ManualAction.CLEANED:
            if self.status is not TableStatus.NEEDS_CLEANING:
                log.info("%s/%s: 'cleaned' ignored in status %s", self.camera_id, self.table_id, self.status)
                return []
            self._dirty_blocked = True
            return self._move(TableStatus.FREE, now, now, source="manual", action=action)
        reserved = action is ManualAction.RESERVE
        if reserved == self.reserved:
            return []
        self.reserved = reserved
        return [self._event(self.status, now, now, "manual", action)]

    def snapshot(self) -> TableState:
        return TableState(
            camera_id=self.camera_id,
            table_id=self.table_id,
            name=self.name,
            status=self.status,
            phase=self.phase,
            people=self._smoother.stable,
            raw_people=self.raw_people,
            track_ids=self.track_ids,
            reserved=self.reserved,
            status_since=self.status_since,
            session_started=self.session_started,
        )

    # ------------------------------------------------------------------ helpers

    def _reset_timers(self) -> None:
        self._last_seen = self._presence_started = self._absence_started = self._staff_since = None
        self._dirty_blocked = False
        self._smoother.reset()
        self.raw_people, self.track_ids = 0, ()

    def _move(
        self,
        new: TableStatus,
        now: float,
        effective_at: float,
        *,
        phase: Phase | None = None,
        source: EventSource = "auto",
        action: ManualAction | None = None,
        max_people: int | None = None,
    ) -> list[StatusChange]:
        old = self.status
        self.status, self.phase, self.status_since = new, phase, now
        event = self._event(old, now, effective_at, source, action, max_people)
        log.debug("%s/%s: %s -> %s (%s)", self.camera_id, self.table_id, old, new, phase or "-")
        return [event]

    def _event(
        self,
        old: TableStatus,
        now: float,
        effective_at: float,
        source: EventSource,
        action: ManualAction | None,
        max_people: int | None = None,
    ) -> StatusChange:
        return StatusChange(
            camera_id=self.camera_id,
            table_id=self.table_id,
            old=old,
            new=self.status,
            at=now,
            effective_at=effective_at,
            people=max(self._smoother.stable, self.raw_people),
            source=source,
            action=action,
            reserved=self.reserved,
            max_people=max_people,
        )
