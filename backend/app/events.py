"""In-process event bus between the pipeline threads and async consumers (WebSocket, bot, alerts).

Pipeline threads call ``publish`` from any thread; each async subscriber gets
its own bounded queue on the event loop. A slow consumer loses its oldest
events instead of blocking the pipeline.

TODO: swap for Redis pub/sub when API and pipeline run as separate processes;
only this module would change.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncIterator, Callable
from typing import Any

log = logging.getLogger(__name__)

Event = dict[str, Any]  # JSON-ready: {"type": "...", ...}
QUEUE_SIZE = 256


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Event]]] = set()
        self._callbacks: list[Callable[[Event], None]] = []

    def publish(self, event: Event) -> None:
        """Thread-safe; never blocks."""
        with self._lock:
            queues = list(self._queues)
            callbacks = list(self._callbacks)
        for loop, queue in queues:
            if loop.is_closed():
                continue
            with contextlib.suppress(RuntimeError):  # loop shutting down
                loop.call_soon_threadsafe(_put_dropping_oldest, queue, event)
        for callback in callbacks:
            try:
                callback(event)
            except Exception:
                log.exception("Event callback failed")

    def add_callback(self, callback: Callable[[Event], None]) -> None:
        """Synchronous subscriber (called in the publishing thread; must be fast)."""
        with self._lock:
            self._callbacks.append(callback)

    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[Event]]:
        """``async with bus.subscribe() as queue: event = await queue.get()``."""
        entry = (asyncio.get_running_loop(), asyncio.Queue[Event](maxsize=QUEUE_SIZE))
        with self._lock:
            self._queues.add(entry)
        try:
            yield entry[1]
        finally:
            with self._lock:
                self._queues.discard(entry)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._queues)


def _put_dropping_oldest(queue: asyncio.Queue[Event], event: Event) -> None:
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    queue.put_nowait(event)
