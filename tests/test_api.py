"""API on the simulated camera with a temporary SQLite database."""

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import ROOT_DIR, load_settings
from app.events import EventBus
from app.pipeline.manager import PipelineManager
from app.storage import Repository, init_db, make_engine
from app.zones.io import load_zones


@pytest.fixture
def client(tmp_path: Path):
    settings = load_settings(
        database={"url": f"sqlite:///{(tmp_path / 'api.db').as_posix()}"},
        zones={"dir": str(tmp_path / "zones")},
        occupancy={"enter_seconds": 0.5, "leave_seconds": 1, "presence_hold_seconds": 0.3, "clock": "video"},
        pipeline={"detect_fps": 20},
    )
    repo = Repository(init_db(make_engine(settings.database.resolved_url())))
    bus = EventBus()
    manager = PipelineManager(settings, bus, repo)
    worker = manager.start_simulation(seed=2)
    worker.source.sim.seat_party(0, 2)  # type: ignore[attr-defined]
    try:
        with TestClient(create_app(settings, bus, repo, manager)) as c:
            yield c
    finally:
        manager.stop()


def wait_for(client: TestClient, predicate, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get("/api/tables").json()
        if predicate(data):
            return data
        time.sleep(0.1)
    raise AssertionError("condition not reached")


def test_health_and_cameras(client: TestClient):
    assert client.get("/api/health").json()["status"] == "ok"
    cameras = client.get("/api/cameras").json()
    assert cameras[0]["camera_id"] == "sim" and cameras[0]["device"] == "simulation"


def test_tables_history_and_actions(client: TestClient):
    tables = wait_for(client, lambda d: any(t["table_id"] == "T1" and t["status"] == "occupied" for t in d))
    assert {t["table_id"] for t in tables} == {"T1", "T2"}
    assert all(t["live"] for t in tables)

    history = client.get("/api/tables/sim/T1/history").json()
    assert "occupied" in [h["new_status"] for h in history]

    assert client.post("/api/tables/sim/T2/actions", json={"action": "reserve"}).json() == {"applied": True}
    assert next(t for t in client.get("/api/tables").json() if t["table_id"] == "T2")["reserved"]
    assert client.post("/api/tables/sim/T9/actions", json={"action": "reserve"}).status_code == 404
    assert client.get("/api/events/recent").json()


def test_websocket_sends_snapshot_and_events(client: TestClient):
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        types = {ws.receive_json()["type"] for _ in range(3)}
        assert "tables" in types


def test_zone_api_validates_and_applies(client: TestClient):
    zones = client.get("/api/cameras/sim/zones").json()
    assert [t["id"] for t in zones["tables"]] == ["T1", "T2"]

    bad = {**zones, "tables": [{"id": "X", "counting_polygon": [[0, 0], [100, 100], [100, 0], [0, 100]]}]}
    assert client.post("/api/cameras/sim/zones/validate", json=bad).json()[0]["severity"] == "error"
    assert client.put("/api/cameras/sim/zones", json=bad).status_code == 422

    one_table = {**zones, "tables": zones["tables"][:1]}
    assert client.put("/api/cameras/sim/zones", json=one_table).status_code == 200
    wait_for(client, lambda d: [t["table_id"] for t in d if t["live"]] == ["T1"])


def test_snapshot_and_stubs(client: TestClient):
    deadline = time.monotonic() + 5
    while (
        r := client.get("/api/cameras/sim/snapshot.jpg")
    ).status_code != 200 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    assert client.get("/api/analytics/turnover").status_code == 501
    assert client.get("/api/analytics/sessions", params={"since": 0}).status_code == 200


def test_example_zone_file_loads():
    assert load_zones(ROOT_DIR / "configs" / "zones" / "example.json").camera_id == "example"
