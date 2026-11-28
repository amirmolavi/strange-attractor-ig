"""Tests for the binary ("f32") orbit format and response compression."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.engine import decode
from app.main import BINARY_MEDIA_TYPE, app

CODE = "JESDOXQTHQCP"


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def decode_f32(body: bytes) -> tuple[dict, np.ndarray, np.ndarray]:
    """Mirror of readOrbit() in index.html."""
    (meta_len,) = struct.unpack_from("<I", body, 0)
    meta = json.loads(body[4:4 + meta_len])
    offset = 4 + meta_len + (-(4 + meta_len)) % 4
    assert offset % 4 == 0
    n = meta["num_points"]
    x = np.frombuffer(body, "<f4", n, offset)
    y = np.frombuffer(body, "<f4", n, offset + 4 * n)
    assert len(body) == offset + 8 * n
    return meta, x, y


def test_binary_matches_json(client: TestClient) -> None:
    js = client.get(f"/api/attractor/{CODE}?points=3000").json()
    resp = client.get(f"/api/attractor/{CODE}?points=3000&format=f32")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == BINARY_MEDIA_TYPE
    meta, x, y = decode_f32(resp.content)
    for key in ("code", "on_grid", "nearest_code", "coefficients",
                "lyapunov", "num_points"):
        assert meta[key] == js[key]
    # Correlation dimension samples random pairs, so it varies run to run.
    assert meta["dimension"] == pytest.approx(js["dimension"], abs=0.2)
    np.testing.assert_allclose(x, js["x"], atol=1e-5)
    np.testing.assert_allclose(y, js["y"], atol=1e-5)


def test_binary_for_search_and_coefficients(client: TestClient) -> None:
    meta, x, _ = decode_f32(client.post("/api/search?points=2000&format=f32").content)
    assert meta["num_points"] == len(x) == 2000
    coeffs = decode(CODE)
    resp = client.post("/api/coefficients?points=2000&format=f32",
                       json={"coefficients": coeffs})
    meta, x, _ = decode_f32(resp.content)
    assert meta["code"] == CODE and len(x) == 2000


def test_binary_errors_stay_json(client: TestClient) -> None:
    resp = client.get("/api/attractor/YYYYYYYYYYYY?format=f32")
    assert resp.status_code == 404
    assert "diverges" in resp.json()["detail"]


def test_json_is_gzipped_binary_is_not(client: TestClient) -> None:
    gz = {"Accept-Encoding": "gzip"}
    js = client.get(f"/api/attractor/{CODE}?points=5000", headers=gz)
    assert js.headers.get("content-encoding") == "gzip"
    b = client.get(f"/api/attractor/{CODE}?points=5000&format=f32", headers=gz)
    assert b.headers.get("content-encoding") in (None, "identity")
    decode_f32(b.content)


def test_unknown_format_rejected(client: TestClient) -> None:
    assert client.get(f"/api/attractor/{CODE}?format=xml").status_code == 422
