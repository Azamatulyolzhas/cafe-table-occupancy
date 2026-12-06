"""Runs one CameraWorker per configured camera and owns the shared detector."""

from __future__ import annotations

import logging
from collections.abc import Callable

from app.config import CameraConfig, DetectionSettings, Settings, resolve_path
from app.detection.base import Detector
from app.events import EventBus
from app.occupancy.clock import VideoClock
from app.pipeline.cleanliness import CleanlinessMonitor
from app.pipeline.worker import CameraWorker
from app.simulation.simulator import SimConfig, Simulator
from app.simulation.source import SimulatedDetector, SimulatedSource
from app.sources.factory import make_source
from app.storage.repository import Repository
from app.tracking.bytetrack import ByteTrack
from app.zones.io import load_zones, load_zones_or_none, save_zones
from app.zones.models import CameraZones
from app.zones.validation import ZoneProblem, validate_zones

log = logging.getLogger(__name__)


class ZoneValidationError(ValueError):
    def __init__(self, problems: list[ZoneProblem]) -> None:
        super().__init__("; ".join(f"{p.zone_id}: {p.message}" for p in problems))
        self.problems = problems


def make_detector(cfg: DetectionSettings) -> Detector:
    # Heavy imports: only when a real model is needed.
    if cfg.backend == "openvino":
        from app.detection.openvino import OpenVinoDetector

        return OpenVinoDetector(cfg)
    from app.detection.rfdetr import RfDetrDetector

    return RfDetrDetector(cfg)


def default_detector_factory(settings: Settings) -> Detector:
    return make_detector(settings.detection)


def default_cleanliness_factory(settings: Settings) -> Detector:
    cfg = settings.cleanliness.detection_settings(settings.detection)
    path = (
        cfg.openvino_model_path()
        if cfg.backend == "openvino"
        else resolve_path(settings.cleanliness.checkpoint)
    )
    if not path.exists():
        hint = (
            "export it: python -m app.cli export-model --cleanliness"
            if cfg.backend == "openvino"
            else "train it with notebooks/finetune_colab.ipynb (TASK = table_dirty) and put it there"
        )
        raise FileNotFoundError(
            f"cleanliness model not found: {path}; {hint}, or set cleanliness.enabled: false"
        )
    return make_detector(cfg)


class PipelineManager:
    def __init__(
        self,
        settings: Settings,
        bus: EventBus,
        repo: Repository | None,
        detector_factory: Callable[[Settings], Detector] = default_detector_factory,
        cleanliness_factory: Callable[[Settings], Detector] = default_cleanliness_factory,
    ) -> None:
        self.settings = settings
        self.bus = bus
        self.repo = repo
        self._detector_factory = detector_factory
        self._detector: Detector | None = None
        self._cleanliness_factory = cleanliness_factory
        self._cleanliness_detector: Detector | None = None
        self.workers: dict[str, CameraWorker] = {}

    # ------------------------------------------------------------------ lifecycle

    def start(self, cameras: list[CameraConfig] | None = None) -> None:
        if self.repo is not None:
            self.repo.close_unfinished_runs()
        for camera in cameras or [c for c in self.settings.cameras if c.enabled]:
            self.start_camera(camera)

    def start_camera(self, camera: CameraConfig) -> CameraWorker:
        if self._detector is None:
            self._detector = self._detector_factory(self.settings)
        source = make_source(camera.id, camera.source, self.settings.source)
        zones = load_zones_or_none(self.settings.zones_path(camera.id))
        worker = CameraWorker(
            camera.id,
            source,
            self._detector,
            self._tracker(),
            self.settings,
            self.bus,
            self.repo,
            zones,
            cleanliness=self._cleanliness_monitor(),
        )
        return self._add(worker)

    def _cleanliness_monitor(self) -> CleanlinessMonitor | None:
        """One monitor per camera around one shared model; None when cleanliness is off."""
        if not self.settings.cleanliness.enabled:
            return None
        if self._cleanliness_detector is None:
            self._cleanliness_detector = self._cleanliness_factory(self.settings)
        return CleanlinessMonitor(self._cleanliness_detector, self.settings.cleanliness)

    def start_simulation(
        self, zones_file: str | None = None, speed: float = 1.0, seed: int = 0
    ) -> CameraWorker:
        """A simulated camera ``sim`` using the example layout (or ``zones_file``)."""
        from app.config import ROOT_DIR, resolve_path

        path = resolve_path(zones_file) if zones_file else ROOT_DIR / "configs" / "zones" / "example.json"
        zones = load_zones(path).model_copy(update={"camera_id": "sim"})
        if self.repo is not None:
            self.repo.close_unfinished_runs()
        sim = Simulator(zones, SimConfig(), seed=seed)
        source = SimulatedSource("sim", sim, speed=speed)
        worker = CameraWorker(
            "sim",
            source,
            SimulatedDetector(source),
            self._tracker(),
            self.settings,
            self.bus,
            self.repo,
            zones,
            clock=VideoClock(self.settings.occupancy.time_scale),
        )
        return self._add(worker)

    def _tracker(self) -> ByteTrack:
        return ByteTrack(self.settings.tracking, self.settings.pipeline.detect_fps)

    def _add(self, worker: CameraWorker) -> CameraWorker:
        if worker.camera_id in self.workers:
            raise ValueError(f"camera {worker.camera_id} already running")
        self.workers[worker.camera_id] = worker
        worker.start()
        return worker

    def stop(self) -> None:
        for worker in self.workers.values():
            worker.stop()
        self.workers.clear()

    # ------------------------------------------------------------------ zones

    def get(self, camera_id: str) -> CameraWorker:
        try:
            return self.workers[camera_id]
        except KeyError:
            raise KeyError(f"camera {camera_id!r} is not running") from None

    def save_zones(self, zones: CameraZones) -> list[ZoneProblem]:
        """Validate, save to configs/zones/<camera>.json and apply to the live stream at once.

        Raises ZoneValidationError on errors; returns the warnings otherwise.
        """
        problems = validate_zones(zones, self.settings.zones)
        errors = [p for p in problems if p.severity == "error"]
        if errors:
            raise ZoneValidationError(errors)
        save_zones(zones, self.settings.zones_path(zones.camera_id))
        if zones.camera_id in self.workers:
            self.workers[zones.camera_id].set_zones(zones)
        return problems
