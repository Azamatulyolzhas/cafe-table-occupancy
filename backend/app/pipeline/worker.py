"""One camera: frames in; table statuses, events and an annotated MJPEG preview out.

Two threads share the latest data (design from Restaurant-Table-Occupancy-Detection, MIT):

* detection thread - takes the newest frame at ``pipeline.detect_fps``, runs
  detection, tracking, filters, zone assignment and the occupancy strategy,
  stores status changes and publishes events;
* render thread - draws the latest results on every frame at the source's own
  frame rate, so the preview stays smooth even when detection is slow. It only
  encodes JPEGs while someone is watching.

Processing never depends on browser connections. Source outages longer than
``source.outage_seconds`` make every table UNKNOWN, pause timers and close the
run; when frames return, a new run starts from a known state.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv

from app.config import Anchor, Settings
from app.detection.base import Detector
from app.domain import Frame, ManualAction, SourceStatus
from app.events import EventBus
from app.occupancy.clock import Clock, make_clock
from app.occupancy.engine import OccupancyStrategy, TimerOccupancyEngine
from app.occupancy.filters import StaffClassifier
from app.occupancy.models import StatusChange, TableState
from app.pipeline.cleanliness import CleanlinessMonitor
from app.pipeline.guests import GuestSelector
from app.pipeline.observe import build_observations, select_classes
from app.sources.base import VideoSource
from app.storage.repository import Repository
from app.tracking.base import Tracker
from app.visualization.draw import draw_overlay
from app.visualization.privacy import blur_people
from app.zones.models import CameraZones

log = logging.getLogger(__name__)

RUN_HEARTBEAT_SECONDS = 10.0
FPS_WINDOW_SECONDS = 10.0  # long enough to show slow CPU detection (< 1 fps)


class RateMeter:
    """Events per second over a sliding window (thread-safe enough for display)."""

    def __init__(self, window: float = FPS_WINDOW_SECONDS) -> None:
        self.window = window
        self._times: list[float] = []

    def tick(self) -> None:
        now = time.monotonic()
        self._times = [t for t in self._times if now - t <= self.window] + [now]

    @property
    def rate(self) -> float:
        if len(self._times) < 2 or time.monotonic() - self._times[-1] > self.window:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


@dataclass(frozen=True)
class Results:
    """Latest detection results, shared between threads (immutable)."""

    zones: CameraZones | None = None  # scaled to the live frame size
    states: list[TableState] = field(default_factory=list)
    people: sv.Detections = field(default_factory=sv.Detections.empty)
    scene_now: float | None = None


@dataclass(frozen=True)
class CameraStatus:
    camera_id: str
    source: SourceStatus
    detect_fps: float
    render_fps: float
    frame_size: tuple[int, int] | None
    has_zones: bool
    device: str


class CameraWorker:
    def __init__(
        self,
        camera_id: str,
        source: VideoSource,
        detector: Detector,
        tracker: Tracker,
        settings: Settings,
        bus: EventBus,
        repo: Repository | None = None,
        zones: CameraZones | None = None,
        strategy: OccupancyStrategy | None = None,
        clock: Clock | None = None,
        staff_classifier: StaffClassifier | None = None,
        cleanliness: CleanlinessMonitor | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.settings = settings
        self.bus = bus
        self.repo = repo
        self.strategy = strategy or TimerOccupancyEngine(camera_id, settings.occupancy)
        self.clock = clock or make_clock(settings.occupancy.clock, settings.occupancy.time_scale)
        self._staff_override = staff_classifier  # None = from settings.filters
        self.cleanliness = cleanliness  # None = no cleanliness model (cleanliness.enabled: false)

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._zones = zones  # in reference coordinates
        self._zones_dirty = zones is not None
        self._scaled: CameraZones | None = None
        self._results = Results()
        self._frame_size: tuple[int, int] | None = None
        self._jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._jpeg_ready = threading.Condition(self._lock)
        self._annotated: np.ndarray | None = None
        self._viewers = 0
        self.keep_annotated = False  # set by the CLI window (--show)
        self._detect_rate = RateMeter()
        self._render_rate = RateMeter()
        self._run_id: int | None = None
        self._run_heartbeat = 0.0
        self._offline = False
        self._last_scene_now: float | None = None
        self._last_wall: float | None = None
        self._last_status_push = 0.0
        self._guests = GuestSelector(settings.filters, self._anchor(), staff_classifier)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self.source.start()
        for target, name in ((self._detect_loop, "detect"), (self._render_loop, "render")):
            thread = threading.Thread(target=target, name=f"{name}-{self.camera_id}", daemon=True)
            thread.start()
            self._threads.append(thread)
        log.info("Camera %s started", self.camera_id)

    def stop(self) -> None:
        self._stop.set()
        with self._jpeg_ready:
            self._jpeg_ready.notify_all()
        self.source.close()
        for thread in self._threads:
            thread.join(timeout=5)
        if self._run_id is not None and self.repo is not None:
            self.repo.end_run(self._run_id, self._last_scene_now or time.time(), "stopped")
            self._run_id = None
        log.info("Camera %s stopped", self.camera_id)

    # ------------------------------------------------------------------ public API (any thread)

    def set_zones(self, zones: CameraZones | None) -> None:
        """New layout; applied by the detection thread at the next frame (live, no restart)."""
        with self._lock:
            self._zones, self._zones_dirty = zones, True

    @property
    def zones(self) -> CameraZones | None:
        return self._zones

    def manual(self, table_id: str, action: ManualAction) -> list[StatusChange]:
        with self._lock:
            now = self._current_scene_time()
            changes = self.strategy.manual(table_id, action, now)
            self._results = Results(self._results.zones, self.strategy.snapshot(), self._results.people, now)
        self._emit(changes)
        return changes

    def snapshot(self) -> list[TableState]:
        return list(self._results.states)

    def status(self) -> CameraStatus:
        source = SourceStatus.OFFLINE if self._offline else self.source.status
        return CameraStatus(
            camera_id=self.camera_id,
            source=source,
            detect_fps=round(self._detect_rate.rate, 1),
            render_fps=round(self._render_rate.rate, 1),
            frame_size=self._frame_size,
            has_zones=self._zones is not None and bool(self._zones.tables),
            device=self.detector.device,
        )

    def latest_frame(self) -> Frame | None:
        peek = getattr(self.source, "peek", None)
        return peek() if callable(peek) else None

    def scene_time(self) -> float:
        """Current scene time (differs from wall time with time_scale or in simulation)."""
        return self._current_scene_time()

    def latest_people(self) -> sv.Detections:
        return self._results.people

    def latest_annotated(self) -> np.ndarray | None:
        return self._annotated

    def wait_jpeg(self, after_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        """Next JPEG newer than ``after_seq`` (for MJPEG streaming)."""
        with self._jpeg_ready:
            self._jpeg_ready.wait_for(lambda: self._jpeg_seq > after_seq or self._stop.is_set(), timeout)
            return self._jpeg_seq, self._jpeg

    def add_viewer(self) -> None:
        with self._lock:
            self._viewers += 1

    def remove_viewer(self) -> None:
        with self._lock:
            self._viewers = max(0, self._viewers - 1)

    # ------------------------------------------------------------------ detection thread

    def _detect_loop(self) -> None:
        interval = 1.0 / self.settings.pipeline.detect_fps if self.settings.pipeline.detect_fps > 0 else 0.0
        last_seq = 0
        while not self._stop.is_set():
            started = time.monotonic()
            frame = self.source.wait_newer(last_seq, timeout=0.5)
            if frame is None:
                self._check_outage()
                continue
            last_seq = frame.seq
            try:
                self._process(frame)
            except Exception:  # keep the camera alive; log and go on with the next frame
                log.exception("Processing failed on %s", self.camera_id)
            remaining = interval - (time.monotonic() - started)
            if remaining > 0:
                self._stop.wait(remaining)

    def _process(self, frame: Frame) -> None:
        now = self.clock.now(frame)
        self._last_scene_now, self._last_wall = now, time.time()
        if self._offline:
            self._offline = False
            log.info("%s is back online", self.camera_id)
            self._emit(self.strategy.resume(now))
            self._publish_camera_status()
        self._ensure_run(now)
        zones = self._apply_zones(frame.size, now)

        detections = self.detector.detect(frame.image)
        names = self.detector.class_names
        cfg = self.settings.detection
        # Track everyone (aisles included) so a waiter keeps one id; filters decide who counts.
        people = select_classes(detections, names, cfg.person_classes)
        people = self.tracker.update(people, timestamp=frame.wall_ts)
        self._detect_rate.tick()

        changes: list[StatusChange] = []
        if zones is not None and zones.tables:
            staff_ids = [cid for cid, n in names.items() if n in set(cfg.staff_classes)]
            model_staff = (
                np.isin(people.class_id, staff_ids) if staff_ids and people.class_id is not None else None
            )
            selection = self._guests.select(people, zones, now, frame, model_staff)
            observations = build_observations(
                people,
                zones,
                self._anchor(),
                selection.staff,
                items=select_classes(detections, names, cfg.item_classes),
                belongings=select_classes(detections, names, cfg.belonging_classes),
                class_names=names,
                eligible=selection.eligible,
                table_index=selection.table_index,
            )
            if self.cleanliness is not None:
                observations = self.cleanliness.observe(frame, zones, observations, now)
            with self._lock:
                changes = self.strategy.update(observations, now)
        with self._lock:
            self._results = Results(zones, self.strategy.snapshot(), people, now)
        self._emit(changes)
        self._heartbeat(now)

    def _apply_zones(self, size: tuple[int, int], now: float) -> CameraZones | None:
        with self._lock:
            if self._zones_dirty or self._frame_size != size:
                self._frame_size = size
                zones = self._zones
                self._scaled = zones.scaled_to(*size) if zones is not None else None
                if self._zones_dirty and zones is not None:
                    self.strategy.set_zones(zones, now)
                    self._guests = GuestSelector(self.settings.filters, self._anchor(), self._staff_override)
                    if self.repo is not None:
                        self.repo.sync_tables(zones)
                self._zones_dirty = False
            return self._scaled

    def _anchor(self) -> Anchor:
        zones = self._zones
        return (zones.anchor if zones and zones.anchor else None) or self.settings.zones.anchor

    def _check_outage(self) -> None:
        if self._offline or self.source.status in (SourceStatus.CONNECTING,):
            return
        last = self.source.last_frame_at
        if last is None or time.time() - last < self.settings.source.outage_seconds:
            return
        self._offline = True
        now = self._current_scene_time()
        log.warning("%s: no frames for %.0f s, marking tables UNKNOWN", self.camera_id, time.time() - last)
        if self.cleanliness is not None:
            self.cleanliness.reset()
        with self._lock:
            changes = self.strategy.pause(now)
            self._results = Results(self._results.zones, self.strategy.snapshot(), sv.Detections.empty(), now)
        self._emit(changes)
        if self._run_id is not None and self.repo is not None:
            self.repo.end_run(self._run_id, self._last_scene_now or now, "offline")
            self._run_id = None
        self._publish_camera_status()
        self.bus.publish({"type": "alert", "kind": "camera_offline", "camera_id": self.camera_id, "at": now})

    def _current_scene_time(self) -> float:
        """Scene time now, extrapolated from the last processed frame."""
        if self._last_scene_now is None or self._last_wall is None:
            return time.time()
        return self._last_scene_now + (time.time() - self._last_wall) * self.settings.occupancy.time_scale

    def _ensure_run(self, now: float) -> None:
        if self.repo is not None and self._run_id is None:
            self._run_id = self.repo.start_run(self.camera_id, now)
            self._run_heartbeat = time.monotonic()

    def _heartbeat(self, now: float) -> None:
        mono = time.monotonic()
        if (
            self.repo is not None
            and self._run_id is not None
            and mono - self._run_heartbeat >= RUN_HEARTBEAT_SECONDS
        ):
            self.repo.touch_run(self._run_id, now)
            self.repo.save_snapshot(self._results.states)
            self._run_heartbeat = mono
        if mono - self._last_status_push >= self.settings.pipeline.status_heartbeat_seconds:
            self._last_status_push = mono
            self._publish_tables()

    def _emit(self, changes: list[StatusChange]) -> None:
        if not changes:
            return
        if self.repo is not None:
            self.repo.record(changes, self._run_id)
        for change in changes:
            log.info("%s/%s: %s -> %s", change.camera_id, change.table_id, change.old.value, change.new.value)
            self.bus.publish({"type": "status_change", **_change_dict(change)})
        self._publish_tables()

    def _publish_tables(self) -> None:
        self.bus.publish(
            {
                "type": "tables",
                "camera_id": self.camera_id,
                "scene_now": self._results.scene_now,
                "tables": [state_dict(s) for s in self._results.states],
            }
        )

    def _publish_camera_status(self) -> None:
        status = self.status()
        self.bus.publish({"type": "camera", "camera_id": self.camera_id, "source": status.source.value})

    # ------------------------------------------------------------------ render thread

    def _render_loop(self) -> None:
        min_interval = 1.0 / self.settings.pipeline.render_max_fps
        last_seq = 0
        quality = [cv2.IMWRITE_JPEG_QUALITY, self.settings.pipeline.jpeg_quality]
        while not self._stop.is_set():
            frame = self.source.wait_newer(last_seq, timeout=0.5)
            if frame is None:
                continue
            last_seq = frame.seq
            if self._viewers == 0 and not self.keep_annotated:
                continue
            started = time.monotonic()
            annotated = self._annotate(frame)
            self._annotated = annotated
            ok, buf = cv2.imencode(".jpg", annotated, quality) if self._viewers else (False, None)
            with self._jpeg_ready:
                if ok:
                    self._jpeg, self._jpeg_seq = buf.tobytes(), self._jpeg_seq + 1
                    self._jpeg_ready.notify_all()
            self._render_rate.tick()
            spare = min_interval - (time.monotonic() - started)
            if spare > 0:
                self._stop.wait(spare)

    def _annotate(self, frame: Frame) -> np.ndarray:
        results = self._results
        image = frame.image
        if self.settings.privacy.blur_people and len(results.people):
            image = blur_people(image.copy(), results.people, self.settings.privacy.blur_kernel)
        status = self.status()
        header = f"{self.camera_id}  det {status.detect_fps:.1f} fps  video {status.render_fps:.0f} fps"
        return draw_overlay(
            image,
            results.zones,
            results.states,
            results.people,
            scene_now=self._current_scene_time(),
            header=header,
            source_status=status.source,
        )


def state_dict(state: TableState) -> dict:
    return {
        "camera_id": state.camera_id,
        "table_id": state.table_id,
        "name": state.name,
        "status": state.status.value,
        "phase": state.phase,
        "people": state.people,
        "reserved": state.reserved,
        "status_since": state.status_since,
        "session_started": state.session_started,
    }


def _change_dict(change: StatusChange) -> dict:
    return {
        "camera_id": change.camera_id,
        "table_id": change.table_id,
        "old": change.old.value,
        "new": change.new.value,
        "at": change.at,
        "effective_at": change.effective_at,
        "people": change.people,
        "source": change.source,
        "action": change.action.value if change.action else None,
        "reserved": change.reserved,
    }
