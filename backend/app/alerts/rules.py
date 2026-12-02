"""Alert rules and delivery channels (TODO).

Rules (thresholds in ``alerts`` settings):
* ``service_wait`` - guests at a table and no waiter visit for WAIT_ALERT_SEC
  (needs StaffClassifier to know when a waiter came);
* ``uncleaned_table`` - NEEDS_CLEANING for longer than CLEAN_ALERT_SEC;
* ``camera_offline`` - already published by CameraWorker as an "alert" event.

Channels: dashboard (EventBus -> WebSocket, works today for camera_offline),
Telegram (bot module), webhook (POST JSON to ``alerts.webhook_url``).
No per-employee metrics: alerts are about tables, never about people.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from app.config import AlertSettings
from app.occupancy.models import TableState

AlertKind = Literal["service_wait", "uncleaned_table", "camera_offline"]


@dataclass(frozen=True)
class Alert:
    kind: AlertKind
    camera_id: str
    table_id: str | None
    since: float
    message: str


class AlertRule(Protocol):
    def evaluate(self, states: list[TableState], now: float) -> list[Alert]: ...


class AlertChannel(Protocol):
    def send(self, alert: Alert) -> None: ...


class UncleanedTableRule:
    """TODO: alert when a table stays NEEDS_CLEANING longer than clean_alert_seconds."""

    def __init__(self, cfg: AlertSettings) -> None:
        self.cfg = cfg

    def evaluate(self, states: list[TableState], now: float) -> list[Alert]:
        raise NotImplementedError


class ServiceWaitRule:
    """TODO: alert when guests wait longer than wait_alert_seconds without a waiter visit."""

    def __init__(self, cfg: AlertSettings) -> None:
        self.cfg = cfg

    def evaluate(self, states: list[TableState], now: float) -> list[Alert]:
        raise NotImplementedError


class WebhookChannel:
    """TODO: POST alerts as JSON to alerts.webhook_url (with retries)."""

    def __init__(self, url: str) -> None:
        self.url = url

    def send(self, alert: Alert) -> None:
        raise NotImplementedError
