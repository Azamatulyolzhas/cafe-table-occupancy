"""API response/request models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from app.domain import ManualAction


class CameraOut(BaseModel):
    camera_id: str
    source: str
    detect_fps: float
    render_fps: float
    frame_size: tuple[int, int] | None
    has_zones: bool
    device: str


class TableOut(BaseModel):
    camera_id: str
    table_id: str
    name: str
    status: str
    phase: str | None = None
    people: int
    reserved: bool
    status_since: float | None
    session_started: float | None = None
    live: bool  # False when read from the database (camera not running)


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: str
    table_id: str
    old_status: str
    new_status: str
    at: float
    effective_at: float
    people: int
    source: str
    action: str | None
    reserved: bool


class ActionIn(BaseModel):
    action: ManualAction


class ProblemOut(BaseModel):
    zone_id: str
    severity: str
    message: str


class SessionOut(BaseModel):
    camera_id: str
    table_id: str
    started_at: float
    ended_at: float
    duration: float
    max_people: int
    ended_by: str
