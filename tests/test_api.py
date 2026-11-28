"""Tests for the FastAPI endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


class TestSearchEndpoint:
    def test_post_search_returns_attractor(self, client: TestClient) -> None:
        resp = client.post("/api/search")
        assert resp.status_code == 200
        data = resp.json()
        assert "code" in data
        assert len(data["code"]) == 12
        assert "lyapunov" in data
        assert "dimension" in data
        assert "x" in data
        assert "y" in data
        assert data["lyapunov"] > 0
        assert data["dimension"] >= 1.0

    def test_get_search_returns_attractor(self, client: TestClient) -> None:
        resp = client.get("/api/search")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["code"]) == 12

    def test_search_respects_max_attempts(self, client: TestClient) -> None:
        # Very low max_attempts might not find anything
        resp = client.get("/api/search?max_attempts=100")
        # Could be 200 or 404
        assert resp.status_code in (200, 404)


class TestAttractorEndpoint:
    def test_known_code(self, client: TestClient) -> None:
        resp = client.get("/api/attractor/FIRCDERRPVLD")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == "FIRCDERRPVLD"
        assert data["lyapunov"] > 0
        assert len(data["x"]) == data["num_points"]
        assert len(data["y"]) == data["num_points"]

    def test_with_e_prefix(self, client: TestClient) -> None:
        resp = client.get("/api/attractor/EFIRCDERRPVLD")
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] == "FIRCDERRPVLD"

    def test_invalid_code_format(self, client: TestClient) -> None:
        resp = client.get("/api/attractor/SHORT")
        assert resp.status_code == 400
        assert "Invalid code format" in resp.json()["detail"]

    def test_invalid_letter_z(self, client: TestClient) -> None:
        resp = client.get("/api/attractor/ZAAAAAAAAAAA")
        assert resp.status_code == 400

    def test_divergent_code(self, client: TestClient) -> None:
        resp = client.get("/api/attractor/YYYYYYYYYYYY")
        assert resp.status_code == 404
        assert "diverges" in resp.json()["detail"]


class TestRootEndpoint:
    def test_serves_html(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
