"""Local webcam source (device index)."""

from __future__ import annotations

import logging
import os

import cv2

from app.sources.base import LatestFrameReader

log = logging.getLogger(__name__)


class WebcamSource(LatestFrameReader):
    def _open(self) -> cv2.VideoCapture | None:
        index = int(self.source)
        # DirectShow opens laptop webcams much faster than MSMF on Windows.
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            log.warning("Webcam %d could not be opened", index)
            cap.release()
            return None
        return cap
