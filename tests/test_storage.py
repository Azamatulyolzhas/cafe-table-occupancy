from pathlib import Path

import pytest

from app.domain import ManualAction, TableStatus
from app.occupancy.models import StatusChange
from app.storage import Repository, init_db, make_engine
from app.storage.sessions import EventRow, RunRow, rebuild_sessions
from app.zones import CameraZones, TableZone

F, C, O, N, U = "free", "checking", "occupied", "needs_cleaning", "unknown"
SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


def ev(old, new, at, effective=None, people=2, max_people=None, table="T1"):
    return EventRow("cam1", table, old, new, at, at if effective is None else effective, people, max_people)


# ------------------------------------------------------------------ session rebuild (pure)


def test_session_uses_effective_times_and_max_people():
    events = [
        ev(F, C, 100),
        ev(C, O, 105, effective=100),
        ev(O, C, 200, effective=195),
        ev(C, F, 215, effective=195, people=0, max_people=4),
    ]
    [s] = rebuild_sessions(events, [RunRow("cam1", 0, 1000)])
    assert (s.started_at, s.ended_at, s.max_people, s.ended_by) == (100, 195, 4, "left")


def test_guests_returning_keep_one_session():
    events = [ev(C, O, 105, effective=100), ev(O, C, 150), ev(C, O, 155), ev(O, C, 200), ev(C, F, 220, 200)]
    sessions = rebuild_sessions(events, [RunRow("cam1", 0, 1000)])
    assert [(s.started_at, s.ended_at) for s in sessions] == [(100, 200)]


def test_offline_and_run_end_close_sessions():
    events = [ev(C, O, 105, effective=100), ev(O, U, 150, people=0), ev(C, O, 305, effective=300, table="T2")]
    runs = [RunRow("cam1", 0, 400)]
    sessions = {s.table_id: s for s in rebuild_sessions(events, runs)}
    assert (sessions["T1"].ended_at, sessions["T1"].ended_by) == (150, "offline")
    assert (sessions["T2"].ended_at, sessions["T2"].ended_by) == (400, "run_end")


def test_unwatched_time_is_not_counted():
    # Run crashed at 200 (last heartbeat); next run starts at 500 with the table FREE.
    events = [ev(C, O, 105, effective=100), ev(U, F, 500), ev(C, O, 610, effective=600)]
    runs = [RunRow("cam1", 0, 200), RunRow("cam1", 500, 700)]
    sessions = rebuild_sessions(events, runs)
    assert [(s.started_at, s.ended_at, s.ended_by) for s in sessions] == [
        (100, 200, "run_end"),
        (600, 700, "run_end"),
    ]


# ------------------------------------------------------------------ repository (temporary SQLite)


@pytest.fixture
def repo(tmp_path: Path) -> Repository:
    return Repository(init_db(make_engine(f"sqlite:///{(tmp_path / 't.db').as_posix()}")))


def change(old, new, at, **kw) -> StatusChange:
    return StatusChange(
        "cam1", "T1", TableStatus(old), TableStatus(new), at, kw.pop("effective_at", at), 2, **kw
    )


def test_repository_roundtrip(repo: Repository):
    repo.sync_tables(
        CameraZones(
            camera_id="cam1",
            reference_size=(100, 100),
            tables=[
                TableZone(id="T1", name="Window", counting_polygon=SQUARE),
                TableZone(id="T2", counting_polygon=SQUARE),
            ],
        )
    )
    run = repo.start_run("cam1", 0)
    repo.record([change(F, C, 10), change(C, O, 15, effective_at=10)], run)
    repo.record([change(O, O, 20, source="manual", action=ManualAction.RESERVE, reserved=True)], run)
    repo.touch_run(run, 50)

    tables = {t.table_id: t for t in repo.tables()}
    assert tables["T1"].status == O and tables["T1"].reserved and tables["T1"].name == "Window"
    assert tables["T2"].status == "unknown"
    history = repo.history("cam1", "T1")
    assert [h.new_status for h in history] == [O, O, C]
    assert history[0].action == "reserve"

    # Simulated crash: the run is still open at the next start.
    assert repo.close_unfinished_runs() == 1
    assert {t.status for t in repo.tables()} == {"unknown"}
    [session] = repo.sessions(0, 100)
    assert (session.started_at, session.ended_at, session.ended_by) == (10, 50, "run_end")


def test_layout_change_deactivates_removed_tables(repo: Repository):
    zones = CameraZones(
        camera_id="cam1",
        reference_size=(100, 100),
        tables=[TableZone(id="T1", counting_polygon=SQUARE), TableZone(id="T2", counting_polygon=SQUARE)],
    )
    repo.sync_tables(zones)
    repo.sync_tables(zones.model_copy(update={"tables": zones.tables[:1]}))
    assert [t.table_id for t in repo.tables()] == ["T1"]
