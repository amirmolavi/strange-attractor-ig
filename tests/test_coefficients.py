"""Tests for exact-coefficient entry — the advanced, off-grid path."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.engine import (
    decode,
    generate_from_coefficients,
    is_on_grid,
    nearest_code,
)
from app.main import app

# The off-grid fit to the reference photograph (see tattoos/ATTRACTORS.md).
OFF_GRID = [
    -0.28796, -0.88347, 0.60494, -0.85577, 0.16573, 0.97558,
    0.33321, 0.72554, -0.50655, 0.50046, -1.08496, 0.31775,
]
ON_GRID = decode("JESDOXQTHQCP")


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


class TestGridDetection:
    def test_decoded_code_is_on_grid(self) -> None:
        assert is_on_grid(ON_GRID)

    def test_off_grid_values_are_detected(self) -> None:
        assert not is_on_grid(OFF_GRID)

    def test_value_outside_the_range_is_off_grid(self) -> None:
        assert not is_on_grid([1.5] + ON_GRID[1:])

    def test_tiny_float_drift_still_counts_as_on_grid(self) -> None:
        """0.1 steps are not exactly representable in binary floating point."""
        drifted = [a + 1e-12 for a in ON_GRID]
        assert is_on_grid(drifted)

    def test_nearest_code_snaps_each_coefficient(self) -> None:
        assert nearest_code(ON_GRID) == "JESDOXQTHQCP"
        # a10 is the coefficient that has drifted past the half-step
        assert nearest_code(OFF_GRID) == "JDSDOWPTHRBP"

    def test_nearest_code_clamps_out_of_range_values(self) -> None:
        assert nearest_code([99.0] + ON_GRID[1:])[0] == "Y"
        assert nearest_code([-99.0] + ON_GRID[1:])[0] == "A"


class TestGenerateFromCoefficients:
    def test_on_grid_input_gets_a_code(self) -> None:
        result = generate_from_coefficients(ON_GRID, num_points=2000)
        assert result is not None
        assert result.code == "JESDOXQTHQCP"

    def test_off_grid_input_has_no_code(self) -> None:
        result = generate_from_coefficients(OFF_GRID, num_points=2000)
        assert result is not None
        assert result.code is None
        assert result.lyapunov > 0

    def test_diverging_input_returns_none(self) -> None:
        assert generate_from_coefficients([1.2] * 12, num_points=2000) is None

    def test_wrong_count_raises(self) -> None:
        with pytest.raises(ValueError, match="12 coefficients"):
            generate_from_coefficients([0.1] * 11)

    def test_generate_from_code_still_agrees(self) -> None:
        from app.engine import generate_from_code

        a = generate_from_code("JESDOXQTHQCP", num_points=2000)
        b = generate_from_coefficients(ON_GRID, num_points=2000)
        assert a is not None and b is not None
        assert a.code == b.code
        assert a.lyapunov == pytest.approx(b.lyapunov)


class TestCoefficientsEndpoint:
    def test_off_grid_plots_without_a_code(self, client: TestClient) -> None:
        resp = client.post("/api/coefficients?points=3000",
                           json={"coefficients": OFF_GRID})
        assert resp.status_code == 200
        data = resp.json()
        assert data["code"] is None
        assert data["on_grid"] is False
        assert data["nearest_code"] == "JDSDOWPTHRBP"
        assert data["num_points"] == 3000
        assert data["coefficients"] == OFF_GRID

    def test_on_grid_input_reports_its_code(self, client: TestClient) -> None:
        resp = client.post("/api/coefficients?points=3000",
                           json={"coefficients": ON_GRID})
        data = resp.json()
        assert data["code"] == "JESDOXQTHQCP"
        assert data["on_grid"] is True
        assert data["nearest_code"] is None

    def test_diverging_coefficients_are_404(self, client: TestClient) -> None:
        resp = client.post("/api/coefficients", json={"coefficients": [1.2] * 12})
        assert resp.status_code == 404
        assert "diverge" in resp.json()["detail"]

    @pytest.mark.parametrize("payload", [[0.1] * 11, [0.1] * 13, []])
    def test_wrong_count_is_422(self, client: TestClient, payload: list[float]) -> None:
        resp = client.post("/api/coefficients", json={"coefficients": payload})
        assert resp.status_code == 422

    def test_out_of_bounds_value_is_422(self, client: TestClient) -> None:
        resp = client.post("/api/coefficients",
                           json={"coefficients": [99.0] + [0.1] * 11})
        assert resp.status_code == 422
        assert "within" in resp.json()["detail"]

    def test_non_finite_value_is_422_not_a_crash(self, client: TestClient) -> None:
        """`1e400` decodes to inf; the error response must stay JSON-serialisable."""
        body = '{"coefficients": [1e400, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]}'
        resp = client.post("/api/coefficients", content=body,
                           headers={"content-type": "application/json"})
        assert resp.status_code == 422
        assert "finite" in resp.json()["detail"]

    def test_validation_errors_report_a_string_detail(self, client: TestClient) -> None:
        """The custom handler flattens FastAPI's list-of-dicts into one message."""
        resp = client.post("/api/coefficients", json={"coefficients": [0.1] * 11})
        assert isinstance(resp.json()["detail"], str)

    def test_point_count_is_honoured(self, client: TestClient) -> None:
        resp = client.post("/api/coefficients?points=12345",
                           json={"coefficients": OFF_GRID})
        assert resp.json()["num_points"] == 12345

    def test_code_endpoints_still_report_on_grid(self, client: TestClient) -> None:
        data = client.get("/api/attractor/EJESDOXQTHQCP?points=2000").json()
        assert data["on_grid"] is True
        assert data["code"] == "JESDOXQTHQCP"
