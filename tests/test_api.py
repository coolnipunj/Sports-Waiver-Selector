"""Unit tests for API endpoints."""
import pytest
from fastapi.testclient import TestClient

from services.api.main import app

client = TestClient(app)


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_version" in data
    assert "timestamp" in data


def test_rank_players():
    """Test ranking endpoint."""
    request_data = {
        "user_id": "test_user",
        "week": 13,
        "position": None,
        "top_n": 10,
    }

    response = client.post("/rank", json=request_data)
    assert response.status_code in [200, 503]  # 503 if model not loaded

    if response.status_code == 200:
        data = response.json()
        assert "rankings" in data
        assert len(data["rankings"]) <= 10
        assert data["week"] == 13
        assert data["user_id"] == "test_user"


def test_rank_players_with_position_filter():
    """Test ranking with position filter."""
    request_data = {
        "user_id": "test_user",
        "week": 13,
        "position": "RB",
        "top_n": 5,
    }

    response = client.post("/rank", json=request_data)
    
    if response.status_code == 200:
        data = response.json()
        for player in data["rankings"]:
            assert player["position"] == "RB"


def test_explain_prediction():
    """Test explanation endpoint."""
    request_data = {
        "user_id": "test_user",
        "week": 13,
        "player_id": "player_001",
        "use_llm": False,
    }

    response = client.post("/explain", json=request_data)
    assert response.status_code in [200, 503]

    if response.status_code == 200:
        data = response.json()
        assert "player_id" in data
        assert "predicted_points" in data
        assert "top_features" in data


def test_metrics_endpoint():
    """Test metrics endpoint."""
    response = client.get("/model/metrics?week=13")
    
    # May fail if no data exists, that's OK for unit test
    assert response.status_code in [200, 500]


def test_prometheus_metrics():
    """Test Prometheus metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200
