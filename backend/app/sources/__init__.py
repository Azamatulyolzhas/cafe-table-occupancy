"""Video sources behind one interface: file, webcam, RTSP."""

from app.sources.base import LatestFrameReader, VideoSource
from app.sources.factory import make_source

__all__ = ["LatestFrameReader", "VideoSource", "make_source"]
