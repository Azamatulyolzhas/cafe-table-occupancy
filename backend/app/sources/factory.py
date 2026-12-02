"""Pick the right source from a string: "0" (webcam), "rtsp://..." (stream) or a file path."""

from __future__ import annotations

from app.config import SourceSettings
from app.sources.base import LatestFrameReader
from app.sources.file import FileSource
from app.sources.rtsp import RtspSource
from app.sources.webcam import WebcamSource


def make_source(camera_id: str, source: str, cfg: SourceSettings) -> LatestFrameReader:
    source = source.strip()
    if source.isdigit():
        return WebcamSource(camera_id, source, cfg)
    if "://" in source:
        return RtspSource(camera_id, source, cfg)
    return FileSource(camera_id, source, cfg)
