"""Load and save zone files (configs/zones/<camera_id>.json)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

from app.zones.models import CameraZones

log = logging.getLogger(__name__)


def load_zones(path: Path) -> CameraZones:
    return CameraZones.model_validate_json(path.read_text(encoding="utf-8"))


def load_zones_or_none(path: Path) -> CameraZones | None:
    """None when the file does not exist yet (camera not calibrated)."""
    if not path.exists():
        log.warning("No zone file at %s; run calibration first", path)
        return None
    return load_zones(path)


def save_zones(zones: CameraZones, path: Path) -> None:
    """Atomic write: a crash never leaves a half-written zone file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(zones.model_dump(mode="json", exclude_none=True), indent=2, ensure_ascii=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    log.info("Saved %d table zone(s) for %s to %s", len(zones.tables), zones.camera_id, path)


def copy_zones(source: CameraZones, camera_id: str, frame_size: tuple[int, int] | None = None) -> CameraZones:
    """Reuse zones drawn on another video of the same camera view (optionally rescaled)."""
    copied = source.scaled_to(*frame_size) if frame_size else source
    return copied.model_copy(update={"camera_id": camera_id})
