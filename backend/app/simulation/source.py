"""Simulated camera + detector: run the full pipeline, API and dashboard with no camera or model.

``SimulatedSource`` steps a Simulator in real time and renders a simple
top-down picture; ``SimulatedDetector`` returns the simulator's (noisy)
detections for exactly the frame it is given.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Mapping

import cv2
import numpy as np
import supervision as sv

from app.domain import Frame, SourceStatus
from app.simulation.simulator import PERSON_CLASS_ID, Simulator

_KEEP_FRAMES = 8
_BACKGROUND = (210, 214, 218)
_TABLE_COLOR = (96, 128, 160)
_PERSON_COLORS = {"guest": (70, 90, 200), "staff": (40, 40, 40)}


class SimulatedSource:
    def __init__(self, camera_id: str, simulator: Simulator, fps: float = 10.0, speed: float = 1.0) -> None:
        self.camera_id = camera_id
        self.sim = simulator
        self.fps = fps
        self.speed = speed  # >1 = fast-forward the simulated restaurant
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._seq = 0
        self._status = SourceStatus.CONNECTING
        self._last_frame_at: float | None = None
        self._detections: OrderedDict[int, sv.Detections] = OrderedDict()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # VideoSource -------------------------------------------------------

    @property
    def status(self) -> SourceStatus:
        return self._status

    @property
    def native_fps(self) -> float:
        return self.fps

    @property
    def last_frame_at(self) -> float | None:
        return self._last_frame_at

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name=f"sim-{self.camera_id}", daemon=True)
            self._thread.start()

    def read_latest(self, timeout: float = 1.0) -> Frame | None:
        return self.wait_newer(0, timeout)

    def wait_newer(self, after_seq: int, timeout: float = 1.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._seq > after_seq or self._stop.is_set(), timeout)
            return self._frame if self._frame is not None and self._seq > after_seq else None

    def peek(self) -> Frame | None:
        return self._frame

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._status = SourceStatus.STOPPED
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2)

    # internals ------------------------------------------------------------

    def detections_for(self, image: np.ndarray) -> sv.Detections:
        with self._cond:
            return self._detections.get(id(image), sv.Detections.empty())

    def _run(self) -> None:
        dt = 1.0 / self.fps
        while not self._stop.is_set():
            self.sim.step(dt * self.speed)
            detections = self.sim.detections()
            image = self._render()
            with self._cond:
                self._seq += 1
                now = time.time()
                self._frame = Frame(image, self._seq, now, self.sim.time)
                self._detections[id(image)] = detections
                while len(self._detections) > _KEEP_FRAMES:
                    self._detections.popitem(last=False)
                self._last_frame_at = now
                self._status = SourceStatus.LIVE
                self._cond.notify_all()
            self._stop.wait(dt)

    def _render(self) -> np.ndarray:
        width, height = self.sim.width, self.sim.height
        image = np.full((height, width, 3), _BACKGROUND, np.uint8)
        for table in self.sim.zones.tables:
            outline = np.rint(np.asarray(table.outline)).astype(np.int32)
            cv2.fillPoly(image, [outline], _TABLE_COLOR)
        box_w = self.sim.cfg.person_size[0] * width
        box_h = self.sim.cfg.person_size[1] * height
        for person in self.sim.people:
            x, y = person.pos
            h = box_h * (0.65 if person.state == "seated" else 1.0)
            center = (int(x), int(y - h / 2))
            cv2.ellipse(
                image, center, (int(box_w / 2), int(h / 2)), 0, 0, 360, _PERSON_COLORS[person.role], -1
            )
        cv2.putText(
            image,
            f"SIMULATION t={self.sim.time:.0f}s",
            (10, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )
        return image


class SimulatedDetector:
    def __init__(self, source: SimulatedSource) -> None:
        self.source = source

    @property
    def class_names(self) -> Mapping[int, str]:
        return {PERSON_CLASS_ID: "person"}

    @property
    def device(self) -> str:
        return "simulation"

    def detect(self, image: np.ndarray) -> sv.Detections:
        return self.source.detections_for(image)
