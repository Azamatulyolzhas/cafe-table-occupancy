"""Compare the system's output with hand-labelled ground truth.

Ground truth CSV, one row per observation (times in seconds from the start of the video):

    time,table_id,status
    0,T1,free
    95,T1,occupied
    1500,T1,free

A row says "from this time on, the table has this status" (until its next row).
Predictions are the stored status events of one run of a camera. CHECKING is
scored as the status it is confirming away from (arriving = still free,
leaving = still occupied), i.e. as the dashboard's last confirmed state.

Reports accuracy, precision/recall per status (sampled every ``step`` seconds)
and the switching delay: how long after a true change the system confirmed it.
"""

from __future__ import annotations

import bisect
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

from app.domain import TableStatus

CHECKING = TableStatus.CHECKING.value


@dataclass(frozen=True)
class Change:
    t: float  # seconds from run / video start
    status: str


@dataclass
class EvalReport:
    samples: int = 0
    correct: int = 0
    per_status: dict[str, dict[str, int]] = field(default_factory=dict)  # status -> tp, fp, fn
    delays: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    missed_changes: int = 0

    @property
    def accuracy(self) -> float:
        return self.correct / self.samples if self.samples else 0.0

    def precision(self, status: str) -> float:
        c = self.per_status.get(status, {})
        return c.get("tp", 0) / max(1, c.get("tp", 0) + c.get("fp", 0))

    def recall(self, status: str) -> float:
        c = self.per_status.get(status, {})
        return c.get("tp", 0) / max(1, c.get("tp", 0) + c.get("fn", 0))

    def format(self) -> str:
        lines = [f"accuracy {self.accuracy:.1%} over {self.samples} samples"]
        for status in sorted(self.per_status):
            lines.append(
                f"  {status:15} precision {self.precision(status):.1%}  recall {self.recall(status):.1%}"
            )
        for status, values in sorted(self.delays.items()):
            stats = f"mean {mean(values):.1f}s  median {median(values):.1f}s  n={len(values)}"
            lines.append(f"  delay to {status:9} {stats}")
        lines.append(f"  true changes never confirmed: {self.missed_changes}")
        return "\n".join(lines)


def load_truth(path: Path) -> dict[str, list[Change]]:
    truth: dict[str, list[Change]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            status = row["status"].strip().lower()
            TableStatus(status)  # validate
            truth[row["table_id"].strip()].append(Change(float(row["time"]), status))
    for changes in truth.values():
        changes.sort(key=lambda c: c.t)
    return dict(truth)


def confirmed_status(new: str, old: str) -> str:
    """CHECKING counts as the stable status it came from."""
    return old if new == CHECKING else new


def status_at(changes: list[Change], t: float) -> str | None:
    i = bisect.bisect_right([c.t for c in changes], t) - 1
    return changes[i].status if i >= 0 else None


def evaluate(
    truth: dict[str, list[Change]],
    predicted: dict[str, list[Change]],
    step: float = 1.0,
    max_delay: float = 120.0,
) -> EvalReport:
    report = EvalReport()
    for table_id, true_changes in truth.items():
        pred = predicted.get(table_id, [])
        end = true_changes[-1].t
        t = true_changes[0].t
        while t <= end:
            expected, got = status_at(true_changes, t), status_at(pred, t) or TableStatus.FREE.value
            if expected is not None:
                report.samples += 1
                report.correct += int(expected == got)
                for status in {expected, got}:
                    counts = report.per_status.setdefault(status, {"tp": 0, "fp": 0, "fn": 0})
                    if status == expected == got:
                        counts["tp"] += 1
                    elif status == got:
                        counts["fp"] += 1
                    else:
                        counts["fn"] += 1
            t += step
        for prev, change in pairwise(true_changes):
            if change.status == prev.status:
                continue
            confirmed = next((p for p in pred if p.status == change.status and p.t >= change.t), None)
            if confirmed is None or confirmed.t - change.t > max_delay:
                report.missed_changes += 1
            else:
                report.delays[change.status].append(confirmed.t - change.t)
    return report


def predictions_from_events(
    events: list, run_start: float, time_scale: float = 1.0
) -> dict[str, list[Change]]:
    """Stored events -> per-table changes in video seconds (``time_scale`` undoes timelapse scaling)."""
    out: dict[str, list[Change]] = defaultdict(list)
    for e in sorted(events, key=lambda e: e.at):
        out[e.table_id].append(
            Change((e.at - run_start) / time_scale, confirmed_status(e.new_status, e.old_status))
        )
    return dict(out)
