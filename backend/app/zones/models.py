"""Zone data model.

A camera has a list of table zones and ignore zones. Coordinates are pixels of
the camera's *reference* resolution (the frame size used while drawing) and
are scaled to the live frame size with :meth:`CameraZones.scaled_to`.

Each table has a ``counting_polygon`` that decides which people belong to it
(drawn around the table together with its chairs) and an optional
``display_polygon`` that is only drawn (e.g. just the table top).
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from app.config import Anchor, OccupancyOverrides

Point = tuple[float, float]
Polygon = list[Point]


def scale_polygon(polygon: Polygon, sx: float, sy: float) -> Polygon:
    return [(x * sx, y * sy) for x, y in polygon]


class TableZone(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    name: str = ""
    counting_polygon: Polygon = Field(min_length=3)
    display_polygon: Polygon | None = None
    capacity: int | None = Field(None, ge=1)
    overrides: OccupancyOverrides | None = None

    @property
    def label(self) -> str:
        return self.name or self.id

    @property
    def outline(self) -> Polygon:
        """The polygon to draw."""
        return self.display_polygon or self.counting_polygon


class IgnoreZone(BaseModel):
    """Area where detected people are not counted (aisles, bar, cashier, posters)."""

    id: str
    name: str = ""
    polygon: Polygon = Field(min_length=3)


class CameraZones(BaseModel):
    camera_id: str
    reference_size: tuple[int, int] = Field(description="(width, height) the polygons were drawn on")
    anchor: Anchor | None = None  # None = use the global zones.anchor
    tables: list[TableZone] = []
    ignore: list[IgnoreZone] = []

    @model_validator(mode="after")
    def _unique_ids(self) -> CameraZones:
        ids = [table.id for table in self.tables]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"duplicate table ids: {sorted(duplicates)}")
        return self

    def scaled_to(self, width: int, height: int) -> CameraZones:
        """A copy with every polygon scaled to a frame of ``width`` x ``height``."""
        ref_w, ref_h = self.reference_size
        if (ref_w, ref_h) == (width, height):
            return self
        sx, sy = width / ref_w, height / ref_h
        return self.model_copy(
            update={
                "reference_size": (width, height),
                "tables": [
                    table.model_copy(
                        update={
                            "counting_polygon": scale_polygon(table.counting_polygon, sx, sy),
                            "display_polygon": (
                                scale_polygon(table.display_polygon, sx, sy)
                                if table.display_polygon
                                else None
                            ),
                        }
                    )
                    for table in self.tables
                ],
                "ignore": [
                    zone.model_copy(update={"polygon": scale_polygon(zone.polygon, sx, sy)})
                    for zone in self.ignore
                ],
            }
        )

    def table(self, table_id: str) -> TableZone:
        for table in self.tables:
            if table.id == table_id:
                return table
        raise KeyError(table_id)
