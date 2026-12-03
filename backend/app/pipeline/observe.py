"""Turn detections of one frame into per-table observations (CV side -> pure logic side)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

import numpy as np
import supervision as sv

from app.config import Anchor
from app.occupancy.models import TableObservation
from app.zones.assign import assign_to_tables
from app.zones.models import CameraZones


def select_classes(
    detections: sv.Detections, class_names: Mapping[int, str], wanted: Iterable[str]
) -> sv.Detections:
    """Detections whose class name is in ``wanted``."""
    wanted_ids = [cid for cid, name in class_names.items() if name in set(wanted)]
    if len(detections) == 0 or detections.class_id is None:
        return detections[np.zeros(len(detections), dtype=bool)]
    return detections[np.isin(detections.class_id, wanted_ids)]


def _objects_per_table(
    objects: sv.Detections | None, zones: CameraZones, anchor: Anchor, class_names: Mapping[int, str]
) -> list[Counter[str]]:
    per_table: list[Counter[str]] = [Counter() for _ in zones.tables]
    if objects is None or len(objects) == 0 or objects.class_id is None:
        return per_table
    # Objects lie on the table: their centre is the right anchor regardless of the person anchor.
    for index, class_id in zip(
        assign_to_tables(objects.xyxy, zones, "center"), objects.class_id, strict=True
    ):
        if index >= 0:
            per_table[index][class_names.get(int(class_id), str(class_id))] += 1
    return per_table


def build_observations(
    people: sv.Detections,
    zones: CameraZones,
    anchor: Anchor,
    staff_mask: np.ndarray | None = None,
    items: sv.Detections | None = None,
    belongings: sv.Detections | None = None,
    class_names: Mapping[int, str] | None = None,
    eligible: np.ndarray | None = None,
    table_index: np.ndarray | None = None,
) -> dict[str, TableObservation]:
    """One TableObservation per table.

    ``staff_mask`` marks staff; ``eligible`` marks people who passed the guest filters
    (see pipeline/guests.py). A guest is at the table, eligible and not staff.
    """
    names = class_names or {}
    if table_index is None:
        table_index = assign_to_tables(people.xyxy, zones, anchor)
    staff = staff_mask if staff_mask is not None else np.zeros(len(people), dtype=bool)
    ok = eligible if eligible is not None else np.ones(len(people), dtype=bool)
    track_ids = people.tracker_id if people.tracker_id is not None else np.full(len(people), -1)
    item_counts = _objects_per_table(items, zones, anchor, names)
    belonging_counts = _objects_per_table(belongings, zones, anchor, names)

    observations: dict[str, TableObservation] = {}
    for i, table in enumerate(zones.tables):
        here = table_index == i
        guests = here & ~staff & ok
        observations[table.id] = TableObservation(
            table_id=table.id,
            guests=int(guests.sum()),
            track_ids=frozenset(int(t) for t in track_ids[guests] if t >= 0),
            staff_present=bool((here & staff).any()),
            items=dict(item_counts[i]),
            belongings=dict(belonging_counts[i]),
        )
    return observations
