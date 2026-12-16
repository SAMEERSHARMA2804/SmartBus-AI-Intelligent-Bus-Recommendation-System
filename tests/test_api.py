from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_reports_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_routes_endpoint_returns_demo_routes():
    response = client.get("/routes")
    assert response.status_code == 200
    assert len(response.json()["routes"]) > 0


def test_unknown_demo_route_returns_404():
    response = client.post("/recommend", json={
        "source": "Unknown Place",
        "destination": "Nowhere",
        "traffic_level": 2,
        "time_of_day": 9,
    })
    assert response.status_code == 404
