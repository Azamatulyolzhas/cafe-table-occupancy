"""RF-DETR exported to OpenVINO (Apache-2.0): the fast path on Intel hardware.

Same Detector protocol as RfDetrDetector, so the pipeline does not change.
Create the model once with ``tocc export-model``. On an i5-13420H laptop
(RF-DETR Nano, 1080p frames) it measured 139 ms/frame on the integrated
Intel UHD GPU and 363 ms on the CPU, against 667 ms for PyTorch on the CPU,
with identical detections.

Device: ``gpu`` (Intel integrated/discrete graphics), ``cpu``, ``npu`` (Core
Ultra) or ``auto`` (OpenVINO picks). Pre/post-processing come from rfdetr's
own runtime (``RFDETRInference``), so results match the PyTorch model.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import supervision as sv

from app.config import DetectionSettings

# OpenVINO's tools send usage statistics unless opted out; we never want that on a client's machine.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

log = logging.getLogger(__name__)

METADATA_SUFFIX = ".rfdetr.json"  # written by rfdetr next to the exported model


def load_class_names(model_path: Path) -> dict[int, str]:
    """class_id -> name from the metadata rfdetr writes next to the exported model."""
    meta_path = model_path.with_name(model_path.name + METADATA_SUFFIX)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))["metadata"]
    return {int(k): v for k, v in metadata["class_id_to_name"].items()}


class OpenVinoDetector:
    """Thread-safe: one compiled model can serve several camera workers."""

    def __init__(self, cfg: DetectionSettings) -> None:
        path = cfg.openvino_model_path()
        if not path.is_file():
            hint = f"tocc export-model --size {cfg.model_size}"
            raise FileNotFoundError(f"OpenVINO model not found: {path}. Create it once with: {hint}")
        from rfdetr import RFDETRInference

        self.cfg = cfg
        self._device = cfg.device.lower()
        log.info("Loading OpenVINO model %s on %s", path, self._device.upper())
        self._predictor = RFDETRInference(str(path), device=self._device)
        self._names = load_class_names(path)
        self._lock = threading.Lock()

    @property
    def class_names(self) -> Mapping[int, str]:
        return self._names

    @property
    def device(self) -> str:
        return f"openvino-{self._device}"

    def detect(self, image: np.ndarray) -> sv.Detections:
        rgb = np.ascontiguousarray(image[:, :, ::-1])  # OpenCV BGR -> RGB expected by RF-DETR
        with self._lock:
            detections = self._predictor.predict(rgb, threshold=self.cfg.confidence)
        if len(detections):
            detections = detections.with_nms(threshold=self.cfg.nms_iou, class_agnostic=False)
        return detections
