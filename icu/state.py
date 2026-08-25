"""Thread-safe application state and server-sent event fan-out."""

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
        subscriber: queue.Queue = queue.Queue(maxsize=20)
        with self._lock:
            self._subscribers.add(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: queue.Queue) -> None:
        with self._lock:
            self._subscribers.discard(subscriber)

    def publish(self, event_name: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subscribers = tuple(self._subscribers)
        for subscriber in subscribers:
            try:
                subscriber.put_nowait((event_name, payload))
            except queue.Full:
                try:
                    subscriber.get_nowait()
                    subscriber.put_nowait((event_name, payload))
                except queue.Empty:
                    pass


class AppState:
    def __init__(self, max_alerts: int = 50) -> None:
        self.broker = EventBroker()
        self._lock = threading.RLock()
        self._alerts: deque[dict[str, Any]] = deque(maxlen=max_alerts)
        self._alert_id = 0
        self._snapshot: dict[str, Any] = {
            "status": "offline",
            "message": "Waiting for video source",
            "confidence": 0.0,
            "pose_visible": False,
            "monitor_running": False,
            "mode": "idle",
            "fps": 0.0,
            "last_update": None,
        }

    def update(self, **changes: Any) -> dict[str, Any]:
        with self._lock:
            self._snapshot.update(changes)
            self._snapshot["last_update"] = _utc_now()
            snapshot = dict(self._snapshot)
        self.broker.publish("status", snapshot)
        return snapshot

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot = dict(self._snapshot)
            snapshot["alert_count"] = len(self._alerts)
            return snapshot

    def alerts(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(reversed(self._alerts))

    def record_alert(
        self,
        kind: str,
        message: str,
        confidence: float,
        source: str = "pose detector",
    ) -> dict[str, Any]:
        with self._lock:
            self._alert_id += 1
            alert = {
                "id": self._alert_id,
                "kind": kind,
                "message": message,
                "confidence": round(float(confidence), 3),
                "source": source,
                "created_at": _utc_now(),
            }
            self._alerts.append(alert)
            self._snapshot.update(
                status="emergency",
                message=message,
                confidence=alert["confidence"],
                last_update=alert["created_at"],
            )
        self.broker.publish("alert", alert)
        self.broker.publish("status", self.snapshot())
        return alert

    def clear_alerts(self) -> None:
        with self._lock:
            self._alerts.clear()
        self.broker.publish("alerts_cleared", {"ok": True})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
