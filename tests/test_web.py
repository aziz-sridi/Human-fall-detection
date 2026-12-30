import json
from pathlib import Path

import pytest

from humanfall.web import create_app
from humanfall.web.stream import people_summary

EVENT = {"t": 12.3, "track_id": 1, "level": "critical", "kind": "fall_confirmed",
         "message": "FALL: person still down on the floor after 5s", "box": [1.0, 2.0, 3.0, 4.0], "frame": 369}


@pytest.fixture
def app(cfg):
    return create_app(cfg, start_monitor=False)


@pytest.fixture
def client(app):
    return app.test_client()


def test_dashboard_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"HumanFall monitor" in r.data
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_events_roundtrip(app, client):
    state = app.extensions["humanfall"]["state"]
    state.add_event(EVENT)
    state.add_event(dict(EVENT, level="info", kind="got_up"))
    events = client.get("/api/events").get_json()["events"]
    assert [e["kind"] for e in events] == ["got_up", "fall_confirmed"]  # newest first
    assert client.get("/api/status").get_json()["alert_count"] == 1
    assert client.delete("/api/events").get_json() == {"ok": True}
    assert client.get("/api/events").get_json()["events"] == []


def test_stream_publishes_events(app):
    state = app.extensions["humanfall"]["state"]
    sub = state.broker.subscribe()
    state.add_event(EVENT)
    name, payload = sub.get_nowait()
    assert name == "event" and payload["kind"] == "fall_confirmed"
    json.dumps(payload)  # must be serialisable for SSE


def test_snapshots_are_confined_to_the_run_folder(app, client, tmp_path, monkeypatch):
    assert client.get("/snapshots/x.jpg").status_code == 404  # no run yet
    worker = app.extensions["humanfall"]["worker"]
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "a.jpg").write_bytes(b"jpg")
    (tmp_path / "secret.txt").write_text("no")
    monkeypatch.chdir(tmp_path.parent)  # the pipeline's run_dir is relative to the working directory
    worker.pipe = type("P", (), {"run_dir": Path(tmp_path.name)})()
    assert client.get("/snapshots/a.jpg").data == b"jpg"
    assert client.get("/snapshots/../secret.txt").status_code == 404
    assert client.get("/snapshots/%2e%2e/secret.txt").status_code == 404


def test_people_summary(clock):
    from conftest import standing
    clock.hold(standing(hand_on_chest=True), 4.0)
    rows = people_summary(clock.monitor)
    assert rows == [{"id": 1, "state": "normal", "posture": "standing", "distress": True, "surface": None,
                     "action": None, "visible": True}]
    json.dumps(rows)
