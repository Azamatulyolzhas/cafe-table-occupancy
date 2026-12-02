"""Model export for faster CPU / edge inference (TODO).

Plan:
* ONNX: RF-DETR models expose ``model.export()`` which writes an ONNX graph;
  run it with onnxruntime (MIT) behind an ``OnnxDetector`` that implements the
  same Detector protocol (pre/post-processing must match RF-DETR's).
* OpenVINO (Apache-2.0): convert the ONNX file for Intel CPUs / iGPUs, which
  is the likely hardware of a cafe mini-PC.
* Keep per-model metadata next to the weights: input resolution, class names
  and the confidence threshold with the best F1 on the validation split
  (validation split by whole time blocks, not random frames).
"""

from __future__ import annotations

from pathlib import Path

from app.config import DetectionSettings


def export_onnx(cfg: DetectionSettings, output: Path) -> Path:
    """TODO: export the configured RF-DETR model to ONNX."""
    raise NotImplementedError("ONNX export is not implemented yet")


def export_openvino(onnx_path: Path, output_dir: Path) -> Path:
    """TODO: convert an ONNX model to OpenVINO IR."""
    raise NotImplementedError("OpenVINO export is not implemented yet")
