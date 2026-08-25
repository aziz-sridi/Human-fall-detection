from icu import create_app


def test_dashboard_and_health_endpoints() -> None:
    app = create_app({"TESTING": True})
    client = app.test_client()

    dashboard = client.get("/")
    health = client.get("/api/health")

    assert dashboard.status_code == 200
    assert b"Caregiver Dashboard" in dashboard.data
    assert health.get_json() == {"mode": "idle", "monitor_running": False, "ok": True}


def test_demo_alert_lifecycle() -> None:
    app = create_app({"TESTING": True})
    client = app.test_client()

    created = client.post("/api/demo/alert", json={"kind": "fall"})
    alerts = client.get("/api/alerts").get_json()["alerts"]
    cleared = client.delete("/api/alerts")

    assert created.status_code == 201
    assert alerts[0]["kind"] == "fall"
    assert cleared.get_json() == {"ok": True}
    assert client.get("/api/alerts").get_json() == {"alerts": []}


def test_rejects_unknown_demo_alert_kind() -> None:
    app = create_app({"TESTING": True})
    response = app.test_client().post("/api/demo/alert", json={"kind": "unknown"})
    assert response.status_code == 400
