"""Save every N-th second of a video as JPEG, for labelling a fine-tuning dataset later.

Frames are named <video>_<seconds>.jpg, so a validation split can be made by
whole time blocks (e.g. last 20 % of every video) instead of random frames,
which would leak near-identical neighbours between train and validation.
These are raw frames: keep them on the client's premises and delete them after labelling.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

log = logging.getLogger(__name__)


def extract_frames(video: Path, out_dir: Path, every_seconds: float, jpeg_quality: int = 90) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(every_seconds * fps))
    saved = index = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if index % step == 0:
                ok, image = cap.retrieve()
                if ok:
                    seconds = index / fps
                    cv2.imwrite(
                        str(out_dir / f"{video.stem}_{seconds:08.1f}.jpg"),
                        image,
                        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                    )
                    saved += 1
            index += 1
    finally:
        cap.release()
    log.info("Saved %d frame(s) from %s to %s", saved, video, out_dir)
    return saved
