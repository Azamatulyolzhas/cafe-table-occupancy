"""RTSP / HTTP stream source with reconnect.

Before handing a URL to FFmpeg a quick TCP check (and, for rtsp://, a DESCRIBE
request) tells whether anything is published there: on Windows FFmpeg would
otherwise wait for its whole open timeout on every retry.

Adapted from Restaurant-Table-Occupancy-Detection (backend/app/sources.py),
Copyright (c) 2026 Zihad, MIT License. See THIRD_PARTY_LICENSES.md.

TODO (production): sub-stream selection, credentials from .env per camera,
hardware decoding, health metrics per camera.
"""

from __future__ import annotations

import logging
import os
import socket
from urllib.parse import urlsplit, urlunsplit

import cv2

from app.sources.base import LatestFrameReader

log = logging.getLogger(__name__)

# RTSP over TCP avoids the packet loss (grey smearing) of UDP.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
_DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}


def stream_problem(url: str, timeout: float) -> str | None:
    """Why an rtsp:// URL cannot give video right now, or None if it is worth opening.

    Other schemes are not probed: an extra connection can use up a single-client
    HTTP server (e.g. ``ffmpeg -listen 1``), and OpenCV's own timeouts suffice there.
    """
    try:
        parts = urlsplit(url)
        port = parts.port or _DEFAULT_PORTS.get(parts.scheme.lower())
    except ValueError:
        return None
    if parts.scheme.lower() != "rtsp" or not parts.hostname or port is None:
        return None
    try:
        with socket.create_connection((parts.hostname, port), timeout=timeout) as conn:
            host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
            netloc = f"{host}:{parts.port}" if parts.port else host  # without user:password
            target = urlunsplit(("rtsp", netloc, parts.path, parts.query, ""))
            conn.sendall(f"DESCRIBE {target} RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n".encode())
            status = conn.recv(256).split(b"\r\n", 1)[0].decode("latin-1").split()
    except OSError:
        return "nothing answers at that address (camera or server down?)"
    if len(status) >= 2 and status[0].startswith("RTSP/") and status[1] == "404":
        return "no stream published at this path (fake camera not started?)"
    return None


class RtspSource(LatestFrameReader):
    def _open(self) -> cv2.VideoCapture | None:
        problem = stream_problem(self.source, self.cfg.open_timeout_seconds)
        if problem:
            log.debug("%s: %s", self.label, problem)
            return None
        cap = cv2.VideoCapture(
            self.source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                int(self.cfg.open_timeout_seconds * 1000),
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                int(self.cfg.read_timeout_seconds * 1000),
            ],
        )
        if not cap.isOpened():
            log.debug("%s: server answered but sent no video (wrong path or login?)", self.label)
            cap.release()
            return None
        return cap
