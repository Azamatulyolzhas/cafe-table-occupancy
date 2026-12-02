"""Table and ignore zones: model, geometry, validation, JSON storage."""

from app.zones.io import copy_zones, load_zones, load_zones_or_none, save_zones
from app.zones.models import CameraZones, IgnoreZone, TableZone

__all__ = [
    "CameraZones",
    "IgnoreZone",
    "TableZone",
    "copy_zones",
    "load_zones",
    "load_zones_or_none",
    "save_zones",
]
