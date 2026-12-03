"""VideoSource interface and the latest-frame reader all sources share.

A background thread reads frames as fast as the source delivers them and keeps
only the newest one: no queue, so a slow consumer never falls behind a live
stream. Lost streams reconnect by themselves.

Adapted from Restaurant-Table-Occupancy-Detection (backend/app/sources.py),
Copyright (c) 2026 Zihad, MIT License. See THIRD_PARTY_LICENSES.md.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import Protocol

import cv2
import numpy as np

from app.config import SourceSettings
from app.domain import Frame, SourceStatus
from app.logging_setup import redact

log = logging.getLogger(__name__)

RETRY_WARNING_INTERVAL_S = 60.0  # while retrying, repeat the warning at most this often


class VideoSource(Protocol):
    camera_id: str

    @property
    def status(self) -> SourceStatus: ...
    @property
    def native_fps(self) -> float: ...
    @property
    def last_frame_at(self) -> float | None: ...
    def start(self) -> None: ...
    def read_latest(self, timeout: float = 1.0) -> Frame | None: ...
    def wait_newer(self, after_seq: int, timeout: float = 1.0) -> Frame | None: ...
    def close(self) -> None: ...


class LatestFrameReader(ABC):
    """Base for OpenCV-backed sources. Subclasses only know how to open a capture."""

    paced = False  # files: deliver frames at their own frame rate, like a camera
    finite = False  # files: may end
    reconnects = True  # webcams and streams: retry when lost

    def __init__(self, camera_id: str, source: str, cfg: SourceSettings) -> None:
        self.camera_id = camera_id
        self.source = source
        self.cfg = cfg
        self.label = f"{camera_id} ({redact(source)})"
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._seq = 0
        self._read_seq = 0
        self._status = SourceStatus.CONNECTING
        self._fps = 0.0
        self._last_frame_at: float | None = None
        self._failures = 0
        self._last_warning = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ public

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name=f"reader-{self.camera_id}", daemon=True)
            self._thread.start()

    def read_latest(self, timeout: float = 1.0) -> Frame | None:
        """Newest frame not returned by this method before, or None after ``timeout`` seconds."""
        frame = self.wait_newer(self._read_seq, timeout)
        if frame is not None:
            self._read_seq = frame.seq
        return frame

    def wait_newer(self, after_seq: int, timeout: float = 1.0) -> Frame | None:
        """Newest frame with ``seq > after_seq``. Each consumer keeps its own cursor,
        so the render and detection threads never take frames from each other."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._seq > after_seq or self._status in (SourceStatus.ENDED, SourceStatus.STOPPED),
                timeout,
            )
            if self._frame is None or self._seq <= after_seq:
                return None
            return self._frame

    def peek(self) -> Frame | None:
        """Newest frame regardless of whether it was read (for previews)."""
        return self._frame

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=self.cfg.open_timeout_seconds + self.cfg.read_timeout_seconds + 1)
            if self._thread.is_alive():
                log.warning("Reader for %s did not stop in time", self.label)
        with self._cond:
            self._status = SourceStatus.STOPPED
            self._cond.notify_all()

    @property
    def status(self) -> SourceStatus:
        return self._status

    @property
    def native_fps(self) -> float:
        return self._fps

    @property
    def last_frame_at(self) -> float | None:
        return self._last_frame_at

    # ------------------------------------------------------------------ subclass API

    @abstractmethod
    def _open(self) -> cv2.VideoCapture | None:
        """Open the capture or return None (log why)."""

    # ------------------------------------------------------------------ reader thread

    def _run(self) -> None:
        cap: cv2.VideoCapture | None = None
        frames_since_open = 0
        next_due = 0.0
        try:
            while not self._stop.is_set():
                try:
                    if cap is None:
                        cap = self._open()
                        if cap is None:
                            if not self.reconnects:
                                self._set_status(SourceStatus.ENDED)
                                return
                            self._retry_later(f"Could not open {self.label}")
                            continue
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        self._fps = (
                            fps if 0 < fps < 1000 else (self.cfg.fallback_file_fps if self.paced else 0.0)
                        )
                        log.info("Opened %s (%.1f fps)", self.label, self._fps)
                        frames_since_open, next_due = 0, time.monotonic()

                    ok, image = cap.read()
                    if not ok or image is None:
                        cap.release()
                        cap = None
                        if self.finite:
                            if self.cfg.loop_files and frames_since_open > 0:
                                log.debug("%s ended, starting again", self.label)
                                continue
                            log.info("%s ended", self.label)
                            self._set_status(SourceStatus.ENDED)
                            return
                        self._retry_later(f"Lost {self.label}")
                        continue

                    frames_since_open += 1
                    video_ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if self.finite else None
                    if self.paced:
                        next_due = self._wait_until_due(next_due)
                    self._publish(image, video_ts)
                except Exception:  # the reader must never die on an unexpected error
                    log.exception("Error while reading %s", self.label)
                    if cap is not None:
                        cap.release()
                        cap = None
                    self._retry_later(f"Restarting {self.label}")
        finally:
            if cap is not None:
                cap.release()

    def _wait_until_due(self, next_due: float) -> float:
        next_due += 1.0 / ((self._fps or self.cfg.fallback_file_fps) * self.cfg.playback_rate)
        delay = next_due - time.monotonic()
        if delay > 0:
            self._stop.wait(delay)
        elif delay < -1.0:  # fell far behind (machine busy): start the schedule over
            next_due = time.monotonic()
        return next_due

    def _publish(self, image: np.ndarray, video_ts: float | None) -> None:
        with self._cond:
            if self._stop.is_set():
                return
            if self._status is not SourceStatus.LIVE:
                again = f" again after {self._failures} failed attempt(s)" if self._failures else ""
                log.info("%s is live%s", self.label, again)
                self._failures = 0
            self._seq += 1
            now = time.time()
            self._frame = Frame(image=image, seq=self._seq, wall_ts=now, video_ts=video_ts)
            self._last_frame_at = now
            self._status = SourceStatus.LIVE
            self._cond.notify_all()

    def _retry_later(self, reason: str) -> None:
        if self._stop.is_set():
            return
        self._failures += 1
        now = time.monotonic()
        if self._failures == 1 or now - self._last_warning >= RETRY_WARNING_INTERVAL_S:
            attempts = f" ({self._failures} attempts so far)" if self._failures > 1 else ""
            log.warning("%s%s; retrying every %g s", reason, attempts, self.cfg.reconnect_seconds)
            self._last_warning = now
        self._set_status(SourceStatus.RECONNECTING)
        self._stop.wait(self.cfg.reconnect_seconds)

    def _set_status(self, status: SourceStatus) -> None:
        with self._cond:
            if not self._stop.is_set():
                self._status = status
            self._cond.notify_all()
