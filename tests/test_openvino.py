"""OpenVINO detector. The model test runs only where the exported model and the test video exist."""

import json
from pathlib import Path

import cv2
import pytest

from app.config import ROOT_DIR, DetectionSettings
from app.detection.openvino import METADATA_SUFFIX, OpenVinoDetector, load_class_names

VIDEO = ROOT_DIR / "data" / "videos" / "test.mp4"


def test_default_model_path_follows_size():
    path = DetectionSettings(model_size="small").openvino_model_path()
    assert path == ROOT_DIR / "data" / "models" / "rfdetr-small-openvino" / "rfdetr-small.xml"
    assert DetectionSettings(model_path=Path("x/m.xml")).openvino_model_path() == ROOT_DIR / "x" / "m.xml"


def test_class_names_come_from_export_metadata(tmp_path: Path):
    model = tmp_path / "m.xml"
    meta = {"metadata": {"class_id_to_name": {"1": "person", "47": "cup"}}}
    model.with_name(model.name + METADATA_SUFFIX).write_text(json.dumps(meta), encoding="utf-8")
    assert load_class_names(model) == {1: "person", 47: "cup"}


def test_missing_model_explains_how_to_export(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="tocc export-model"):
        OpenVinoDetector(DetectionSettings(backend="openvino", model_path=tmp_path / "none.xml"))


@pytest.mark.skipif(
    not (DetectionSettings().openvino_model_path().is_file() and VIDEO.is_file()),
    reason="needs `tocc export-model` and data/videos/test.mp4",
)
def test_detects_people_on_cpu():
    detector = OpenVinoDetector(DetectionSettings(backend="openvino", device="cpu"))
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_MSEC, 7000)
    ok, image = cap.read()
    assert ok
    detections = detector.detect(image)
    people = [c for c in detections.class_id if detector.class_names[int(c)] == "person"]
    assert len(people) >= 2  # two guests at the middle table in this frame


def test_fine_tuned_checkpoint_names_its_export():
    cfg = DetectionSettings(checkpoint=Path("data/models/rfdetr-nano-cafe.pth"))
    assert cfg.model_name() == "rfdetr-nano-cafe"
    expected = ROOT_DIR / "data" / "models" / "rfdetr-nano-cafe-openvino" / "rfdetr-nano-cafe.xml"
    assert cfg.openvino_model_path() == expected
    assert DetectionSettings().model_name() == "rfdetr-nano"
