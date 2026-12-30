"""Thread-safe dashboard state and server-sent-event fan-out."""
from __future__ import annotations

import queue
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any


class EventBroker:
    def __init__(self) -> None:
        self._subscribers: set[queue.Queue] = set()
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=50)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, name: str, payload: Any) -> None:
        with self._lock:
            subscribers = tuple(self._subscribers)
        for q in subscribers:
            try:
                q.put_nowait((name, payload))
            except queue.Full:  # slow client: drop its oldest message
                try:
                    q.get_nowait()
                    q.put_nowait((name, payload))
                except (queue.Empty, queue.Full):
                    pass


class AppState:
    """Monitor status, the people currently tracked, and the event log shown on the dashboard."""

    def __init__(self, max_events: int = 200) -> None:
        self.broker = EventBroker()
        self._lock = threading.Lock()
        self._events: deque[dict] = deque(maxlen=max_events)
        self._next_id = 0
        self._status: dict[str, Any] = {"status": "starting", "message": "Loading models", "fps": 0.0,
                                        "source": None, "people": [], "updated": _now()}

    def update(self, **changes: Any) -> dict:
        with self._lock:
            self._status.update(changes, updated=_now())
            snap = self._snapshot()
        self.broker.publish("status", snap)
        return snap

    def snapshot(self) -> dict:
        with self._lock:
            return self._snapshot()

    def _snapshot(self) -> dict:
        alerts = sum(e["level"] == "critical" for e in self._events)
        return dict(self._status, alert_count=alerts, event_count=len(self._events))

    def events(self) -> list[dict]:
        with self._lock:
            return list(reversed(self._events))

    def add_event(self, record: dict) -> dict:
        """record: a pipeline event (t, track_id, level, kind, message, box, frame[, snapshot])."""
        with self._lock:
            self._next_id += 1
            event = dict(record, id=self._next_id, created_at=_now())
            self._events.append(event)
        self.broker.publish("event", event)
        return event

    def clear_events(self) -> None:
        with self._lock:
            self._events.clear()
        self.broker.publish("cleared", {})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
