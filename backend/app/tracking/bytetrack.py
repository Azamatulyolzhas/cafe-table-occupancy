"""ByteTrack from Roboflow ``trackers`` (Apache-2.0).

ByteTrack moved out of supervision into the separate ``trackers`` package.
Frame timestamps are passed in, so tracking behaves the same at 2 FPS
processing as at the camera's native rate.
"""

from __future__ import annotations

import supervision as sv
from trackers import ByteTrackTracker

from app.config import TrackingSettings

_TRACKERS_BUFFER_FPS = 30.0  # `lost_track_buffer` is counted in 30 FPS frames by the library


class ByteTrack:
    def __init__(self, cfg: TrackingSettings, frame_rate: float) -> None:
        self.cfg = cfg
        self.frame_rate = frame_rate if frame_rate > 0 else _TRACKERS_BUFFER_FPS
        self._tracker = self._make()

    def _make(self) -> ByteTrackTracker:
        return ByteTrackTracker(
            lost_track_buffer=int(self.cfg.lost_track_buffer_seconds * _TRACKERS_BUFFER_FPS),
            frame_rate=self.frame_rate,
            track_activation_threshold=self.cfg.activation_threshold,
            minimum_consecutive_frames=self.cfg.minimum_consecutive_frames,
            minimum_iou_threshold=self.cfg.minimum_iou,
            high_conf_det_threshold=self.cfg.high_conf_threshold,
        )

    def update(self, detections: sv.Detections, timestamp: float | None = None) -> sv.Detections:
        """All detections come back; tentative tracks have tracker_id -1 (still counted as people)."""
        return self._tracker.update(detections, timestamp=timestamp)

    def reset(self) -> None:
        self._tracker.reset()
