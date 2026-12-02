"""Data access for events, runs and the current table state."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker

from app.occupancy.models import StatusChange, TableState
from app.storage.models import RunORM, StatusEventORM, TableORM
from app.storage.sessions import EventRow, RunRow, Session, rebuild_sessions
from app.zones.models import CameraZones

log = logging.getLogger(__name__)


class Repository:
    def __init__(self, session_factory: sessionmaker) -> None:
        self._sessions = session_factory

    # ------------------------------------------------------------------ runs

    def close_unfinished_runs(self) -> int:
        """Runs left open by a crash end at their last heartbeat. Call once at startup."""
        with self._sessions.begin() as s:
            runs = s.scalars(select(RunORM).where(RunORM.ended_at.is_(None))).all()
            for run in runs:
                run.ended_at, run.end_reason = run.last_seen_at, "interrupted"
            # Nothing is known about any table until a camera delivers frames again.
            s.execute(update(TableORM).values(status="unknown", people=0))
        if runs:
            log.warning("Closed %d run(s) left open by an interrupted start", len(runs))
        return len(runs)

    def start_run(self, camera_id: str, now: float) -> int:
        with self._sessions.begin() as s:
            run = RunORM(camera_id=camera_id, started_at=now, last_seen_at=now)
            s.add(run)
            s.flush()
            return run.id

    def touch_run(self, run_id: int, now: float) -> None:
        with self._sessions.begin() as s:
            s.execute(update(RunORM).where(RunORM.id == run_id).values(last_seen_at=now))

    def end_run(self, run_id: int, now: float, reason: str) -> None:
        with self._sessions.begin() as s:
            s.execute(
                update(RunORM)
                .where(RunORM.id == run_id)
                .values(ended_at=now, last_seen_at=now, end_reason=reason)
            )

    # ------------------------------------------------------------------ tables & events

    def sync_tables(self, zones: CameraZones) -> None:
        """Make the tables table match a camera's layout (names, active flags)."""
        with self._sessions.begin() as s:
            existing = {
                t.table_id: t
                for t in s.scalars(select(TableORM).where(TableORM.camera_id == zones.camera_id))
            }
            for zone in zones.tables:
                row = existing.pop(zone.id, None)
                if row is None:
                    s.add(
                        TableORM(
                            camera_id=zones.camera_id, table_id=zone.id, name=zone.label, status="unknown"
                        )
                    )
                else:
                    row.name, row.active = zone.label, True
            for row in existing.values():
                row.active = False

    def record(self, changes: Iterable[StatusChange], run_id: int | None) -> None:
        changes = list(changes)
        if not changes:
            return
        with self._sessions.begin() as s:
            for c in changes:
                s.add(
                    StatusEventORM(
                        run_id=run_id,
                        camera_id=c.camera_id,
                        table_id=c.table_id,
                        old_status=c.old.value,
                        new_status=c.new.value,
                        at=c.at,
                        effective_at=c.effective_at,
                        people=c.people,
                        max_people=c.max_people,
                        source=c.source,
                        action=c.action.value if c.action else None,
                        reserved=c.reserved,
                    )
                )
                s.execute(
                    update(TableORM)
                    .where(TableORM.camera_id == c.camera_id, TableORM.table_id == c.table_id)
                    .values(status=c.new.value, reserved=c.reserved, people=c.people, status_since=c.at)
                )

    def save_snapshot(self, states: Iterable[TableState]) -> None:
        """Persist live people counts (cheap; called on the status heartbeat)."""
        with self._sessions.begin() as s:
            for st in states:
                s.execute(
                    update(TableORM)
                    .where(TableORM.camera_id == st.camera_id, TableORM.table_id == st.table_id)
                    .values(
                        people=st.people,
                        status=st.status.value,
                        reserved=st.reserved,
                        status_since=st.status_since,
                    )
                )

    def tables(self, camera_id: str | None = None) -> list[TableORM]:
        with self._sessions() as s:
            query = (
                select(TableORM)
                .where(TableORM.active.is_(True))
                .order_by(TableORM.camera_id, TableORM.table_id)
            )
            if camera_id:
                query = query.where(TableORM.camera_id == camera_id)
            return list(s.scalars(query))

    def history(
        self,
        camera_id: str,
        table_id: str,
        since: float | None = None,
        until: float | None = None,
        limit: int = 200,
    ) -> list[StatusEventORM]:
        with self._sessions() as s:
            query = select(StatusEventORM).where(
                StatusEventORM.camera_id == camera_id, StatusEventORM.table_id == table_id
            )
            if since is not None:
                query = query.where(StatusEventORM.at >= since)
            if until is not None:
                query = query.where(StatusEventORM.at <= until)
            return list(s.scalars(query.order_by(StatusEventORM.at.desc()).limit(limit)))

    def recent_events(self, limit: int = 50) -> list[StatusEventORM]:
        with self._sessions() as s:
            return list(s.scalars(select(StatusEventORM).order_by(StatusEventORM.id.desc()).limit(limit)))

    def sessions(self, since: float, until: float, camera_id: str | None = None) -> list[Session]:
        """Occupied sessions overlapping [since, until], rebuilt from the log."""
        with self._sessions() as s:
            ev_q = select(StatusEventORM).where(StatusEventORM.at <= until)
            run_q = select(RunORM).where(RunORM.started_at <= until)
            if camera_id:
                ev_q = ev_q.where(StatusEventORM.camera_id == camera_id)
                run_q = run_q.where(RunORM.camera_id == camera_id)
            events = [
                EventRow(
                    e.camera_id,
                    e.table_id,
                    e.old_status,
                    e.new_status,
                    e.at,
                    e.effective_at,
                    e.people,
                    e.max_people,
                )
                for e in s.scalars(ev_q)
            ]
            runs = [RunRow(r.camera_id, r.started_at, r.ended_at or r.last_seen_at) for r in s.scalars(run_q)]
        return [x for x in rebuild_sessions(events, runs) if x.ended_at >= since]
