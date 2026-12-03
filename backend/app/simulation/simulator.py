"""Restaurant simulator: synthetic people detections without a camera or a model.

Guests arrive in parties at the entrance, walk to a free table, sit for a
while and leave; waiters walk between tables and stop briefly. The detector is
imperfect: boxes jitter and are sometimes missed. The output is ``sv.Detections``
in the camera's pixel coordinates, so it can drive the real occupancy engine,
the pipeline (via SimulatedSource + SimulatedDetector) and the dashboard demo.

Everything is seeded, so a scenario is reproducible in tests.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import supervision as sv

from app.zones.geometry import points_in_polygon, polygon_centroid
from app.zones.models import CameraZones

Role = Literal["guest", "staff"]
PERSON_CLASS_ID = 0
SEAT_AREA_SHRINK = 0.8  # seats are sampled in the zone shrunk towards its centre


@dataclass
class SimConfig:
    arrivals_per_minute: float = 1.5
    stay_seconds: tuple[float, float] = (90.0, 240.0)
    staff_count: int = 1
    staff_stop_seconds: tuple[float, float] = (2.0, 8.0)  # taking an order, serving, clearing
    staff_stop_radius: tuple[float, float] = (0.6, 1.3)  # x table half-size: often inside the zone
    id_switch_probability: float = 0.002  # per person and frame: the tracker gives a new id
    walk_speed_px: float = 120.0
    miss_probability: float = 0.1  # a person is not detected in a frame
    jitter_px: float = 3.0
    person_size: tuple[float, float] = (0.04, 0.16)  # box (width / frame width, height / frame height)
    entrance: tuple[float, float] = (0.5, 0.98)  # fraction of frame (x, y)


@dataclass
class Person:
    pid: int
    role: Role
    pos: np.ndarray
    target: np.ndarray
    table: int | None = None
    state: Literal["walking", "seated", "stopped", "leaving", "gone"] = "walking"
    until: float = 0.0


@dataclass
class Simulator:
    zones: CameraZones
    cfg: SimConfig = field(default_factory=SimConfig)
    seed: int = 0
    time: float = 0.0

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.width, self.height = self.zones.reference_size
        self.people: list[Person] = []
        self.occupied: dict[int, int] = {}  # table index -> party size (ground truth)
        self._next_id = 1
        self.entrance = np.array([self.cfg.entrance[0] * self.width, self.cfg.entrance[1] * self.height])
        for _ in range(self.cfg.staff_count):
            self._spawn("staff", self._random_table_point(), None)

    # ----------------------------------------------------------------- scenario

    def seat_party(self, table: int, size: int) -> None:
        """Make a party walk to ``table`` now (scripted scenarios and tests)."""
        self.occupied[table] = size
        stay = self.rng.uniform(*self.cfg.stay_seconds)
        for _ in range(size):
            person = self._spawn("guest", self._point_in_table(table), table)
            person.pos = self.entrance + self.rng.uniform(-15, 15)
            person.until = stay

    def step(self, dt: float) -> None:
        self.time += dt
        if self.rng.random() < self.cfg.arrivals_per_minute * dt / 60:
            free = [i for i in range(len(self.zones.tables)) if i not in self.occupied]
            if free:
                table = self.rng.choice(free)
                capacity = self.zones.tables[table].capacity or 4
                self.seat_party(table, self.rng.randint(1, capacity))
        for person in self.people:
            self._advance(person, dt)
        self.people = [p for p in self.people if p.state != "gone"]

    def _advance(self, p: Person, dt: float) -> None:
        if p.state in ("walking", "leaving"):
            delta = p.target - p.pos
            dist = float(np.hypot(*delta))
            stepped = self.cfg.walk_speed_px * dt
            if dist <= stepped:
                p.pos = p.target.copy()
                self._arrive(p)
            else:
                p.pos = p.pos + delta / dist * stepped
        elif p.state == "seated" and self.time >= p.until:
            p.state, p.target = "leaving", self.entrance.copy()
        elif p.state == "stopped" and self.time >= p.until:
            p.state, p.target = "walking", np.array(self._random_table_point(), dtype=float)

    def _arrive(self, p: Person) -> None:
        if p.state == "leaving":
            p.state = "gone"
            if p.table is not None and not any(
                q.table == p.table and q.state != "gone" and q is not p for q in self.people
            ):
                self.occupied.pop(p.table, None)
        elif p.role == "guest":
            p.state = "seated"
            p.until = self.time + p.until  # relative stay -> absolute
        else:
            p.state = "stopped"
            p.until = self.time + self.rng.uniform(*self.cfg.staff_stop_seconds)

    # ----------------------------------------------------------------- output

    def detections(self) -> sv.Detections:
        """What an imperfect detector would report for the current moment."""
        box_w = self.cfg.person_size[0] * self.width
        box_h = self.cfg.person_size[1] * self.height
        boxes, ids = [], []
        for p in self.people:
            if self.rng.random() < self.cfg.id_switch_probability:
                p.pid, self._next_id = self._next_id, self._next_id + 1
            if self.rng.random() < self.cfg.miss_probability:
                continue
            ids.append(p.pid)
            x, y = p.pos + np.array(
                [self.rng.gauss(0, self.cfg.jitter_px), self.rng.gauss(0, self.cfg.jitter_px)]
            )
            h = box_h * (0.65 if p.state == "seated" else 1.0)
            boxes.append([x - box_w / 2, y - h, x + box_w / 2, y])
        if not boxes:
            return sv.Detections.empty()
        xyxy = np.clip(
            np.array(boxes, dtype=np.float32), 0, [self.width, self.height, self.width, self.height]
        )
        n = len(xyxy)
        return sv.Detections(
            xyxy=xyxy,
            confidence=np.full(n, 0.9, dtype=np.float32),
            class_id=np.full(n, PERSON_CLASS_ID),
            tracker_id=np.array(ids, dtype=int),  # a near-perfect tracker (see id_switch_probability)
        )

    def truth(self) -> dict[str, int]:
        """Ground truth: seated guests per table id."""
        counts = {t.id: 0 for t in self.zones.tables}
        for p in self.people:
            if p.role == "guest" and p.state == "seated" and p.table is not None:
                counts[self.zones.tables[p.table].id] += 1
        return counts

    # ----------------------------------------------------------------- helpers

    def _spawn(self, role: Role, target: tuple[float, float], table: int | None) -> Person:
        person = Person(
            self._next_id, role, np.array(target, dtype=float), np.array(target, dtype=float), table
        )
        self._next_id += 1
        self.people.append(person)
        return person

    def _point_in_table(self, table: int) -> tuple[float, float]:
        """A seat inside the table zone, away from its edge (guests sit on chairs, not on the outline)."""
        polygon = self.zones.tables[table].counting_polygon
        cx, cy = polygon_centroid(polygon)
        inner = [(cx + (x - cx) * SEAT_AREA_SHRINK, cy + (y - cy) * SEAT_AREA_SHRINK) for x, y in polygon]
        xs, ys = [p[0] for p in inner], [p[1] for p in inner]
        for _ in range(200):
            point = (self.rng.uniform(min(xs), max(xs)), self.rng.uniform(min(ys), max(ys)))
            if points_in_polygon(np.array([point]), inner)[0]:
                return point
        return cx, cy

    def _random_table_point(self) -> tuple[float, float]:
        """Where a waiter stands at a random table: at its edge, often inside the zone."""
        table = self.zones.tables[self.rng.randrange(len(self.zones.tables))]
        cx, cy = polygon_centroid(table.counting_polygon)
        angle = self.rng.uniform(0, 2 * math.pi)
        radius = max(abs(cx - x) for x, _ in table.counting_polygon) * self.rng.uniform(
            *self.cfg.staff_stop_radius
        )
        return (
            min(max(cx + radius * math.cos(angle), 0), self.width - 1),
            min(max(cy + radius * math.sin(angle), 0), self.height - 1),
        )
