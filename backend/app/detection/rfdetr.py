"""RF-DETR detector (Apache-2.0, COCO weights). Nano / Small / Medium only:
larger RF-DETR weights are under a different license.

``rfdetr`` (and torch) are imported lazily so modules and tests that do not
run a model stay light.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping

import numpy as np
import supervision as sv

from app.config import DetectionSettings, resolve_path

log = logging.getLogger(__name__)


def _pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RfDetrDetector:
    """Thread-safe: one model instance can serve several camera workers."""

    def __init__(self, cfg: DetectionSettings) -> None:
        import rfdetr
        from rfdetr.utilities.class_names import prediction_labels

        model_cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium}
        self.cfg = cfg
        self._device = _pick_device(cfg.device)
        if self._device == "cpu" and cfg.cpu_threads:
            import torch

            torch.set_num_threads(cfg.cpu_threads)
        kwargs: dict[str, object] = {"device": self._device}
        if cfg.resolution:
            kwargs["resolution"] = cfg.resolution
        if cfg.checkpoint is not None:
            path = resolve_path(cfg.checkpoint)
            log.info("Loading fine-tuned RF-DETR %s on %s", path, self._device)
            self._model = rfdetr.RFDETR.from_checkpoint(path, device=self._device)
        else:
            log.info("Loading RF-DETR %s on %s (weights download on first use)", cfg.model_size, self._device)
            self._model = model_cls[cfg.model_size](**kwargs)
        # COCO weights use sparse COCO category ids (person = 1); fine-tuned models use 0..N-1.
        # rfdetr's own mapping handles both, so a custom model needs no code change here.
        self._names: dict[int, str] = dict(prediction_labels(self._model).class_id_to_name)
        self._lock = threading.Lock()

    @property
    def class_names(self) -> Mapping[int, str]:
        return self._names

    @property
    def device(self) -> str:
        return self._device

    def detect(self, image: np.ndarray) -> sv.Detections:
        rgb = np.ascontiguousarray(image[:, :, ::-1])  # OpenCV BGR -> RGB expected by RF-DETR
        with self._lock:
            detections = self._model.predict(rgb, threshold=self.cfg.confidence)
        if len(detections):
            detections = detections.with_nms(threshold=self.cfg.nms_iou, class_agnostic=False)
        return detections
