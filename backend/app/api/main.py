"""FastAPI app: REST, WebSocket, MJPEG preview and the zone API.

The app does not own the pipeline: it receives a running PipelineManager (or
none, for a read-only API over the database), so browser connections never
start or restart processing.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.api.schemas import ActionIn, CameraOut, EventOut, ProblemOut, SessionOut, TableOut
from app.config import ROOT_DIR, Settings
from app.events import EventBus
from app.pipeline.manager import PipelineManager, ZoneValidationError
from app.pipeline.worker import CameraWorker, state_dict
from app.storage.repository import Repository
from app.visualization.privacy import blur_people
from app.zones.io import copy_zones, load_zones_or_none
from app.zones.models import CameraZones
from app.zones.validation import validate_zones

log = logging.getLogger(__name__)

MJPEG_BOUNDARY = "frame"
WS_PING_SECONDS = 20.0


def create_app(
    settings: Settings, bus: EventBus, repo: Repository | None, manager: PipelineManager | None
) -> FastAPI:
    app = FastAPI(title="Table Occupancy", version="0.1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.api.cors_origins, allow_methods=["*"], allow_headers=["*"]
    )

    def worker(camera_id: str) -> CameraWorker:
        if manager is None or camera_id not in manager.workers:
            raise HTTPException(404, f"camera {camera_id!r} is not running")
        return manager.workers[camera_id]

    def need_repo() -> Repository:
        if repo is None:
            raise HTTPException(503, "database is not configured")
        return repo

    def live_tables() -> list[dict]:
        if manager is None:
            return []
        return [state_dict(s) | {"live": True} for w in manager.workers.values() for s in w.snapshot()]

    # ------------------------------------------------------------------ health & cameras

    @app.get("/api/health")
    def health() -> dict:
        cameras = [w.status() for w in manager.workers.values()] if manager else []
        return {
            "status": "ok",
            "time": time.time(),
            "cameras": {c.camera_id: c.source.value for c in cameras},
        }

    @app.get("/api/cameras", response_model=list[CameraOut])
    def cameras() -> list[CameraOut]:
        if manager is None:
            return []
        return [
            CameraOut(**{**w.status().__dict__, "source": w.status().source.value})
            for w in manager.workers.values()
        ]

    @app.get("/api/cameras/{camera_id}/stream.mjpg")
    def stream(camera_id: str) -> StreamingResponse:
        w = worker(camera_id)

        def frames() -> Iterator[bytes]:
            w.add_viewer()
            seq = 0
            try:
                while True:
                    seq, jpeg = w.wait_jpeg(seq, timeout=2.0)
                    if jpeg is None:
                        if manager is None or camera_id not in manager.workers:
                            return
                        continue
                    yield (
                        (
                            f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpeg)}\r\n\r\n"
                        ).encode()
                        + jpeg
                        + b"\r\n"
                    )
            finally:
                w.remove_viewer()

        return StreamingResponse(frames(), media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")

    @app.get("/api/cameras/{camera_id}/snapshot.jpg")
    def snapshot(camera_id: str) -> Response:
        """A clean frame (people blurred if privacy is on) for drawing zones."""
        w = worker(camera_id)
        frame = w.latest_frame()
        if frame is None:
            raise HTTPException(503, "no frame yet")
        image = frame.image
        people = w.latest_people()
        if settings.privacy.blur_people and len(people):
            image = blur_people(image.copy(), people, settings.privacy.blur_kernel)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, settings.pipeline.jpeg_quality])
        if not ok:
            raise HTTPException(500, "could not encode frame")
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ tables & events

    @app.get("/api/tables", response_model=list[TableOut])
    def tables(camera_id: str | None = None) -> list[dict]:
        live = [t for t in live_tables() if camera_id in (None, t["camera_id"])]
        running = {t["camera_id"] for t in live}
        stored = []
        if repo is not None:
            stored = [
                {
                    "camera_id": t.camera_id,
                    "table_id": t.table_id,
                    "name": t.name,
                    "status": t.status,
                    "people": t.people,
                    "reserved": t.reserved,
                    "status_since": t.status_since,
                    "live": False,
                }
                for t in repo.tables(camera_id)
                if t.camera_id not in running
            ]
        return live + stored

    @app.get("/api/tables/{camera_id}/{table_id}/history", response_model=list[EventOut])
    def history(
        camera_id: str,
        table_id: str,
        since: float | None = None,
        until: float | None = None,
        limit: int = Query(200, le=5000),
    ) -> list:
        return need_repo().history(camera_id, table_id, since, until, limit)

    @app.post("/api/tables/{camera_id}/{table_id}/actions")
    def action(camera_id: str, table_id: str, body: ActionIn) -> dict:
        try:
            changes = worker(camera_id).manual(table_id, body.action)
        except KeyError:
            raise HTTPException(404, f"table {table_id!r} not found") from None
        return {"applied": bool(changes)}

    @app.get("/api/events/recent", response_model=list[EventOut])
    def recent_events(limit: int = Query(50, le=500)) -> list:
        return need_repo().recent_events(limit)

    # ------------------------------------------------------------------ zones

    @app.get("/api/cameras/{camera_id}/zones", response_model=CameraZones | None)
    def get_zones(camera_id: str) -> CameraZones | None:
        if manager is not None and camera_id in manager.workers and manager.workers[camera_id].zones:
            return manager.workers[camera_id].zones
        return load_zones_or_none(settings.zones_path(camera_id))

    @app.post("/api/cameras/{camera_id}/zones/validate", response_model=list[ProblemOut])
    def check_zones(camera_id: str, zones: CameraZones) -> list:
        return [p.__dict__ for p in validate_zones(zones, settings.zones)]

    @app.put("/api/cameras/{camera_id}/zones", response_model=list[ProblemOut])
    def put_zones(camera_id: str, zones: CameraZones) -> list:
        """Save and apply to the live stream immediately. 422 with the problems on errors."""
        if zones.camera_id != camera_id:
            raise HTTPException(400, "camera_id in body does not match the URL")
        if manager is None:
            raise HTTPException(503, "pipeline is not running")
        try:
            warnings = manager.save_zones(zones)
        except ZoneValidationError as exc:
            raise HTTPException(422, [p.__dict__ for p in exc.problems]) from None
        return [p.__dict__ for p in warnings]

    @app.post("/api/cameras/{camera_id}/zones/copy-from/{source_camera}", response_model=CameraZones)
    def copy_from(camera_id: str, source_camera: str) -> CameraZones:
        """Zones drawn on another video of the same view, scaled to this camera. Not saved until PUT."""
        source = load_zones_or_none(settings.zones_path(source_camera))
        if source is None:
            raise HTTPException(404, f"no zones for {source_camera!r}")
        size = None
        if manager is not None and camera_id in manager.workers:
            size = manager.workers[camera_id].status().frame_size
        return copy_zones(source, camera_id, size)

    # ------------------------------------------------------------------ analytics & alerts (stubs)

    @app.get("/api/analytics/sessions", response_model=list[SessionOut])
    def sessions(since: float, until: float | None = None, camera_id: str | None = None) -> list[dict]:
        rows = need_repo().sessions(since, until or time.time(), camera_id)
        return [{**s.__dict__, "duration": s.duration} for s in rows]

    @app.get("/api/analytics/{metric}")
    def analytics_stub(metric: str) -> dict:
        """TODO: hall load %, table turnover, average seating time, load by hour,
        time to first waiter visit, cleaning time. All derive from sessions + events."""
        raise HTTPException(501, f"analytics '{metric}' is not implemented yet")

    @app.get("/api/alerts")
    def alerts_stub() -> dict:
        """TODO: active alerts (no waiter for WAIT_ALERT_SEC, table not cleaned, camera offline)."""
        raise HTTPException(501, "alerts are not implemented yet")

    # ------------------------------------------------------------------ WebSocket

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        async with bus.subscribe() as queue:
            scene_now = {c: w.scene_time() for c, w in manager.workers.items()} if manager else {}
            await socket.send_json(
                {"type": "hello", "tables": live_tables(), "scene_now": scene_now, "time": time.time()}
            )
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=WS_PING_SECONDS)
                    except TimeoutError:
                        event = {"type": "ping", "time": time.time()}
                    await socket.send_json(event)
            except (WebSocketDisconnect, RuntimeError):
                pass

    # ------------------------------------------------------------------ dashboard (built frontend)

    dist: Path = ROOT_DIR / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
    return app
