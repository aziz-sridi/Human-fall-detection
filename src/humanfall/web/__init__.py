"""Caregiver dashboard: live annotated feed, per-person status and alerts over server-sent events."""
from __future__ import annotations

import json
import queue

from flask import Flask, Response, abort, jsonify, render_template, send_from_directory, stream_with_context

from .state import AppState
from .stream import StreamWorker


def create_app(cfg: dict, start_monitor: bool = True, location: str = "Monitored room") -> Flask:
    app = Flask(__name__)
    state = AppState()
    worker = StreamWorker(cfg, state)
    app.extensions["humanfall"] = {"state": state, "worker": worker}
    if start_monitor:
        worker.start()

    @app.get("/")
    def dashboard():
        return render_template("dashboard.html", location=location)

    @app.get("/api/status")
    def status():
        return jsonify(state.snapshot())

    @app.get("/api/events")
    def events():
        return jsonify(events=state.events())

    @app.delete("/api/events")
    def clear_events():
        state.clear_events()
        return jsonify(ok=True)

    @app.get("/api/stream")
    def stream():
        sub = state.broker.subscribe()

        def gen():
            try:
                yield _sse("status", state.snapshot())
                while True:
                    try:
                        yield _sse(*sub.get(timeout=15))
                    except queue.Empty:
                        yield ": keep-alive\n\n"
            finally:
                state.broker.unsubscribe(sub)

        return Response(stream_with_context(gen()), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/video_feed")
    def video_feed():
        return Response(worker.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/snapshots/<path:name>")
    def snapshot(name: str):
        if worker.run_dir is None:
            abort(404)
        return send_from_directory(worker.run_dir / "snapshots", name)  # rejects paths outside the folder

    @app.after_request
    def security_headers(resp: Response) -> Response:
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    return app


def _sse(name: str, payload) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
