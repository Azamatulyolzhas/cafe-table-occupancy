"""Clocks that give the occupancy logic its notion of "now".

* ``WallClock`` - live streams: time of reading the frame.
* ``VideoClock`` - files: the frame's position in the video, so results do not
  depend on processing speed and runs are reproducible.

Both support ``time_scale`` for timelapses: with ``time_scale=60`` one second
of footage counts as one minute of scene time, so a 15 s timelapse of a lunch
service exercises the same 5 s / 20 s thresholds as the real thing.
Scene time starts at the wall time of the first frame, so stored timestamps are
plain Unix times when ``time_scale == 1``.
"""

from __future__ import annotations

from typing import Protocol

from app.config import ClockMode
from app.domain import Frame


class Clock(Protocol):
    def now(self, frame: Frame) -> float: ...


class WallClock:
    def __init__(self, time_scale: float = 1.0) -> None:
        self.time_scale = time_scale
        self._origin: float | None = None

    def now(self, frame: Frame) -> float:
        if self._origin is None:
            self._origin = frame.wall_ts
        return self._origin + (frame.wall_ts - self._origin) * self.time_scale


class VideoClock:
    """Scene time from video timestamps; survives file loops (time keeps increasing)."""

    def __init__(self, time_scale: float = 1.0) -> None:
        self.time_scale = time_scale
        self._origin: float | None = None
        self._offset = 0.0  # video seconds accumulated over previous loops
        self._last_video_ts: float | None = None
        self._last_step = 0.0

    def now(self, frame: Frame) -> float:
        if self._origin is None:
            self._origin = frame.wall_ts
        if frame.video_ts is None:  # not a file: behave like a wall clock
            return self._origin + (frame.wall_ts - self._origin) * self.time_scale
        if self._last_video_ts is not None:
            if frame.video_ts < self._last_video_ts:  # the file looped
                self._offset += self._last_video_ts + self._last_step
            else:
                self._last_step = frame.video_ts - self._last_video_ts
        self._last_video_ts = frame.video_ts
        return self._origin + (self._offset + frame.video_ts) * self.time_scale


def make_clock(mode: ClockMode, time_scale: float) -> Clock:
    return VideoClock(time_scale) if mode == "video" else WallClock(time_scale)
