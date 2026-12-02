"""Stabilise a table's people count against per-frame detection noise.

Adapted from Restaurant-Analysis (src/counting/logged_count.py),
Copyright (c) 2026 Raafat Nagy, MIT License. See THIRD_PARTY_LICENSES.md.

* The candidate count is the majority vote of the last ``history_size``
  readings (ties prefer the current stable count, then the lowest value).
* A new candidate replaces the stable count only after it has stayed the
  winner for ``increase_delay`` (count goes up) or ``decrease_delay`` (down).
* Dropping to zero is handled separately: only after ``empty_delay`` seconds
  of continuous zero readings.

Time is the ``now`` passed in (scene time), never frame counts.
"""

from __future__ import annotations

from collections import Counter, deque

_EPS = 1e-9  # tolerate float rounding of timestamps


class CountSmoother:
    def __init__(
        self, increase_delay: float, decrease_delay: float, empty_delay: float, history_size: int
    ) -> None:
        self.increase_delay = increase_delay
        self.decrease_delay = decrease_delay
        self.empty_delay = empty_delay
        self._history: deque[int] = deque(maxlen=history_size)
        self.stable = 0
        self._candidate: int | None = None
        self._candidate_since: float | None = None
        self._empty_since: float | None = None

    def update(self, raw: int, now: float) -> int:
        raw = max(0, int(raw))
        self._history.append(raw)

        if self.stable > 0 and raw == 0:
            if self._empty_since is None:
                self._empty_since = now
            if now - self._empty_since + _EPS >= self.empty_delay:
                self.reset()
                return self.stable
        else:
            self._empty_since = None

        candidate = self._majority()
        if candidate == 0 and self.stable > 0:
            candidate = self.stable  # drops to zero belong to the empty check above
        if candidate == self.stable:
            self._candidate = self._candidate_since = None
            return self.stable
        if candidate != self._candidate:
            self._candidate, self._candidate_since = candidate, now
            return self.stable

        required = self.increase_delay if candidate > self.stable else self.decrease_delay
        assert self._candidate_since is not None
        if now - self._candidate_since + _EPS >= required:
            self.stable = candidate
            self._candidate = self._candidate_since = None
            self._history.clear()
        return self.stable

    def reset(self) -> None:
        self.stable = 0
        self._candidate = self._candidate_since = self._empty_since = None
        self._history.clear()

    def _majority(self) -> int:
        counts = Counter(self._history)
        top = max(counts.values())
        tied = [value for value, n in counts.items() if n == top]
        return self.stable if self.stable in tied else min(tied)
