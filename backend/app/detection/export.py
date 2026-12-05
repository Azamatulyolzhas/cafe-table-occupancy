"""Export the detector for faster inference.

* ``openvino`` (implemented): Intel CPUs, integrated GPUs and NPUs, the likely
  hardware of a cafe mini-PC. Used by OpenVinoDetector.
* ``onnx`` (exported, no detector yet): for onnxruntime (MIT) on other hardware.
  TODO: OnnxDetector, and TensorRT for NVIDIA / Jetson.

TODO: INT8 quantisation with calibration frames from the client's camera
(rfdetr ``quantization=`` / ``calibration_data=``); keep per-model metadata
next to the weights: the confidence threshold with the best F1 on a validation
split made of whole time blocks, not random frames.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal

from app.config import DetectionSettings, resolve_path

log = logging.getLogger(__name__)

ExportFormat = Literal["openvino", "onnx"]


def export_model(
    cfg: DetectionSettings, fmt: ExportFormat = "openvino", output_dir: Path | None = None
) -> Path:
    """Export the configured RF-DETR size; returns the model file (.xml for OpenVINO, .onnx for ONNX)."""
    # The OpenVINO converter sends usage statistics unless opted out.
    os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
    import rfdetr

    model_cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium}
    name = cfg.model_name()
    if output_dir is None:
        output_dir = (
            cfg.openvino_model_path().parent
            if fmt == "openvino"
            else resolve_path(Path("data/models") / f"{name}-onnx")
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, object] = {"device": "cpu"}
    if cfg.resolution:
        kwargs["resolution"] = cfg.resolution
    log.info("Exporting %s to %s in %s", name, fmt, output_dir)
    if cfg.checkpoint is not None:
        model = rfdetr.RFDETR.from_checkpoint(resolve_path(cfg.checkpoint), device="cpu")
    else:
        model = model_cls[cfg.model_size](**kwargs)
    path = Path(model.export(output_dir=str(output_dir), format=fmt, verbose=False, output_name=name))
    log.info("Exported %s", path)
    return path
