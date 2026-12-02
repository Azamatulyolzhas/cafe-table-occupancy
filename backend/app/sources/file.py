"""Video file source: plays at the file's own frame rate, optionally in a loop."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from app.config import resolve_path
from app.sources.base import LatestFrameReader

log = logging.getLogger(__name__)


class FileSource(LatestFrameReader):
    paced = True
    finite = True
    reconnects = False

    def _open(self) -> cv2.VideoCapture | None:
        path: Path = resolve_path(self.source)
        if not path.is_file():
            log.error("Video file not found: %s", path)
            return None
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            log.error("Could not read %s as a video", path)
            cap.release()
            return None
        return cap
