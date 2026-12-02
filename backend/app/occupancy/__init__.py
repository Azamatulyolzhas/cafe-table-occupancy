"""Occupancy logic: clocks, count smoothing, per-table state machine, filters.

The state machine and engine are pure logic (no OpenCV, no I/O) and get time
passed in explicitly, so they are fully covered by unit tests and the simulator.
"""

from app.occupancy.engine import OccupancyStrategy, TimerOccupancyEngine
from app.occupancy.models import StatusChange, TableObservation, TableState

__all__ = ["OccupancyStrategy", "StatusChange", "TableObservation", "TableState", "TimerOccupancyEngine"]
