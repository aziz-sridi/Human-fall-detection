"""ICU Flask application factory."""

from __future__ import annotations

import json
import queue
from collections.abc import Iterator

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from .state import AppState


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        LOCATION_LABEL="Demo room",
        EMERGENCY_CONTACTS="Not configured",
        TESTING=False,
    )
    if config:
        app.config.update(config)

    state = AppState()
    app.extensions["icu_state"] = state
    app.extensions["icu_monitor"] = None

    @app.get("/")
    def dashboard() -> str:
        return render_template(
            "dashboard.html",
            location=app.config["LOCATION_LABEL"],
            contacts=app.config["EMERGENCY_CONTACTS"],
        )

    @app.get("/api/health")
    def health() -> Response:
        snapshot = state.snapshot()
        return jsonify(
            ok=True,
            monitor_running=snapshot["monitor_running"],
            mode=snapshot["mode"],
        )

    @app.get("/api/status")
    def status() -> Response:
        return jsonify(state.snapshot())

    @app.get("/api/alerts")
    def alerts() -> Response:
        return jsonify(alerts=state.alerts())

    @app.post("/api/demo/alert")
    def demo_alert() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        kind = payload.get("kind", "fall")
        if kind not in {"fall", "distress"}:
            return jsonify(error="kind must be 'fall' or 'distress'"), 400

        messages = {
            "fall": "Possible fall detected. Check the live feed now.",
            "distress": "Possible cardiac distress detected. Check the live feed now.",
        }
        alert = state.record_alert(kind, messages[kind], confidence=0.96, source="manual demo")
        return jsonify(alert=alert), 201

    @app.delete("/api/alerts")
    def clear_alerts() -> Response:
        state.clear_alerts()
        return jsonify(ok=True)

    @app.get("/api/events")
    def events() -> Response:
        subscriber = state.broker.subscribe()

        def stream() -> Iterator[str]:
            try:
                yield _sse("status", state.snapshot())
                while True:
                    try:
                        event_name, payload = subscriber.get(timeout=15)
                        yield _sse(event_name, payload)
                    except queue.Empty:
                        yield ": keep-alive\n\n"
            finally:
                state.broker.unsubscribe(subscriber)

        return Response(
            stream_with_context(stream()),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.get("/video_feed")
    def video_feed() -> Response:
        monitor = app.extensions.get("icu_monitor")
        if monitor is None:
            return Response(status=503)
        return Response(
            monitor.mjpeg_stream(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.after_request
    def set_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    return app


def _sse(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
