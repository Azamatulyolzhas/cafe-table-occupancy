"""Polygon geometry: anchors, point-in-polygon, area, shape checks.

NumPy only (no OpenCV), so the occupancy logic and its tests stay light.

``polygon_area``, ``compactness`` and ``self_intersects`` are adapted from
Restaurant-Table-Occupancy-Detection (backend/app/geometry.py),
Copyright (c) 2026 Zihad, MIT License. See THIRD_PARTY_LICENSES.md.
"""

from __future__ import annotations

import math

import numpy as np

from app.config import Anchor

Point = tuple[float, float]


def anchor_points(xyxy: np.ndarray, anchor: Anchor) -> np.ndarray:
    """Reference point of every box: (N, 4) xyxy -> (N, 2)."""
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    x = (xyxy[:, 0] + xyxy[:, 2]) / 2
    y = xyxy[:, 3] if anchor == "bottom_center" else (xyxy[:, 1] + xyxy[:, 3]) / 2
    return np.stack([x, y], axis=1)


def points_in_polygon(points: np.ndarray, polygon: list[Point]) -> np.ndarray:
    """Vectorised even-odd ray casting: (N, 2) points -> (N,) bool. Points on an edge may go either way."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=float)
    if len(pts) == 0 or len(poly) < 3:
        return np.zeros(len(pts), dtype=bool)
    px, py = pts[:, 0:1], pts[:, 1:2]
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    crosses = (y1 > py) != (y2 > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_at = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
    inside = crosses & (px < x_at)
    return (inside.sum(axis=1) % 2) == 1


def polygon_area(points: list[Point]) -> float:
    """Area enclosed by the polygon (shoelace formula)."""
    if len(points) < 3:
        return 0.0
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2)


def polygon_centroid(points: list[Point]) -> Point:
    """Mean of the vertices (good enough to break ties between overlapping zones)."""
    arr = np.asarray(points, dtype=float)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def compactness(points: list[Point]) -> float:
    """4*pi*area / perimeter^2: 1 for a circle, ~0.79 for a square, ~0 for a sliver."""
    n = len(points)
    perimeter = sum(math.dist(points[i], points[(i + 1) % n]) for i in range(n))
    if perimeter == 0:
        return 0.0
    return 4 * math.pi * polygon_area(points) / perimeter**2


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    d1, d2 = _orientation(q1, q2, p1), _orientation(q1, q2, p2)
    d3, d4 = _orientation(p1, p2, q1), _orientation(p1, p2, q2)
    return d1 * d2 < 0 and d3 * d4 < 0


def self_intersects(points: list[Point]) -> bool:
    """True if two non-neighbouring edges cross (a "bow tie")."""
    n = len(points)
    edges = [(points[i], points[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:  # first and last edge share a corner
                continue
            if _segments_cross(*edges[i], *edges[j]):
                return True
    return False


def convex_hull(points: list[Point]) -> list[Point]:
    """Monotone-chain convex hull, counter-clockwise."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def half(seq: list[Point]) -> list[Point]:
        hull: list[Point] = []
        for p in seq:
            while len(hull) >= 2 and _orientation(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        return hull

    lower, upper = half(pts), half(list(reversed(pts)))
    return lower[:-1] + upper[:-1]


def tidy_polygon(points: list[Point]) -> list[Point]:
    """Fix corners clicked in criss-cross order by taking their convex hull."""
    return convex_hull(points) if len(points) >= 4 and self_intersects(points) else list(points)


def overlap_fraction(a: list[Point], b: list[Point], grid: int = 200) -> float:
    """Approximate shared area as a fraction of the smaller polygon (sampled on a grid)."""
    pa, pb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    lo = np.maximum(pa.min(axis=0), pb.min(axis=0))
    hi = np.minimum(pa.max(axis=0), pb.max(axis=0))
    if np.any(hi <= lo):
        return 0.0
    xs = np.linspace(lo[0], hi[0], grid)
    ys = np.linspace(lo[1], hi[1], grid)
    gx, gy = np.meshgrid(xs, ys)
    samples = np.stack([gx.ravel(), gy.ravel()], axis=1)
    both = points_in_polygon(samples, a) & points_in_polygon(samples, b)
    cell = ((hi[0] - lo[0]) / (grid - 1)) * ((hi[1] - lo[1]) / (grid - 1))
    shared = both.sum() * cell
    smaller = min(polygon_area(a), polygon_area(b))
    return float(min(1.0, shared / smaller)) if smaller > 0 else 0.0
