"""Privacy for previews: blur people before a frame leaves the pipeline (on by default).

Only the preview is blurred; nothing is stored anyway (no frames in the DB).
TODO: head-only blur once a keypoint model is available (keeps posture visible).
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv


def blur_people(image: np.ndarray, people: sv.Detections, kernel: int) -> np.ndarray:
    """Blur every person box in place and return the image."""
    if len(people) == 0:
        return image
    k = kernel | 1  # odd kernel size
    height, width = image.shape[:2]
    for x1, y1, x2, y2 in people.xyxy.astype(int):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = image[y1:y2, x1:x2]
        # Downscale + blur is much cheaper than a huge kernel and just as anonymous.
        small = cv2.resize(
            roi, (max(1, (x2 - x1) // 8), max(1, (y2 - y1) // 8)), interpolation=cv2.INTER_LINEAR
        )
        small = cv2.GaussianBlur(small, (k // 4 | 1, k // 4 | 1), 0)
        image[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    return image
