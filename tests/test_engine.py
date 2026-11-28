"""Tests for app.engine — the core math functions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.engine import (
    COEFF_MAX,
    COEFF_MIN,
    COEFF_STEP,
    LYAPUNOV_ACCEPT_THRESHOLD,
    NUM_COEFFICIENTS,
    NUM_LEVELS,
    correlation_dimension,
    decode,
    encode,
    generate_from_code,
    iterate,
    lyapunov,
    random_coefficients,
    search,
    step,
)


# ---------------------------------------------------------------------------
# Encode / Decode
# ---------------------------------------------------------------------------


class TestEncode:
    def test_basic_encode(self) -> None:
        coeffs = [0.0] * 12
        assert encode(coeffs) == "M" * 12

    def test_min_values(self) -> None:
        coeffs = [-1.2] * 12
        assert encode(coeffs) == "A" * 12

    def test_max_values(self) -> None:
        coeffs = [1.2] * 12
        assert encode(coeffs) == "Y" * 12

    def test_mixed_values(self) -> None:
        coeffs = [-1.2, -1.1, -1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1]
        code = encode(coeffs)
        assert code == "ABCDEFGHIJKL"

    def test_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="Expected 12"):
            encode([0.0] * 11)

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            encode([2.0] + [0.0] * 11)


class TestDecode:
    def test_basic_decode(self) -> None:
        assert decode("MMMMMMMMMMMM") == [0.0] * 12

    def test_min_decode(self) -> None:
        assert decode("AAAAAAAAAAAA") == [-1.2] * 12

    def test_max_decode(self) -> None:
        assert decode("YYYYYYYYYYYY") == [1.2] * 12

    def test_e_prefix_stripped(self) -> None:
        result = decode("EMMMMMMMMMMMM")
        assert result == [0.0] * 12

    def test_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="Expected 12"):
            decode("ABCDE")

    def test_invalid_char_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid character"):
            decode("ZAAAAAAAAAAA")


class TestRoundTrip:
    def test_all_grid_values(self) -> None:
        """Every valid coefficient round-trips through encode/decode."""
        for i in range(NUM_LEVELS):
            val = round(COEFF_MIN + i * COEFF_STEP, 1)
            coeffs = [val] * 12
            assert decode(encode(coeffs)) == coeffs

    def test_random_round_trip(self) -> None:
        """Random coefficients always round-trip."""
        for _ in range(100):
            coeffs = random_coefficients()
            assert decode(encode(coeffs)) == coeffs


# ---------------------------------------------------------------------------
# Random coefficients
# ---------------------------------------------------------------------------


class TestRandomCoefficients:
    def test_length(self) -> None:
        assert len(random_coefficients()) == 12

    def test_on_grid(self) -> None:
        for _ in range(200):
            for c in random_coefficients():
                assert COEFF_MIN <= c <= COEFF_MAX
                # Check it's on the 0.1 grid
                index = round((c - COEFF_MIN) / COEFF_STEP)
                assert 0 <= index < NUM_LEVELS


# ---------------------------------------------------------------------------
# Step function
# ---------------------------------------------------------------------------


class TestStep:
    def test_zero_coefficients(self) -> None:
        """All-zero coefficients: map always returns (0, 0)."""
        x, y = step(1.0, 1.0, [0.0] * 12)
        assert x == 0.0
        assert y == 0.0

    def test_identity_like(self) -> None:
        """a2=1, a11=1, rest zero: approximately identity for x,y."""
        coeffs = [0.0] * 12
        coeffs[1] = 1.0  # a2*x
        coeffs[10] = 1.0  # a11*y
        x, y = step(0.5, 0.7, coeffs)
        assert x == pytest.approx(0.5)
        assert y == pytest.approx(0.7)

    def test_constant_map(self) -> None:
        """Only a1 and a7 nonzero: constant map."""
        coeffs = [0.0] * 12
        coeffs[0] = 0.3  # a1
        coeffs[6] = -0.5  # a7
        x, y = step(99.0, 99.0, coeffs)
        assert x == pytest.approx(0.3)
        assert y == pytest.approx(-0.5)


# ---------------------------------------------------------------------------
# Iterate
# ---------------------------------------------------------------------------


class TestIterate:
    def test_divergent_orbit(self) -> None:
        """All 1.2 coefficients should diverge."""
        result = iterate([1.2] * 12, num_steps=100, transient=10)
        assert result is None

    def test_known_attractor(self) -> None:
        """FIRCDERRPVLD is a known bounded attractor."""
        coeffs = decode("FIRCDERRPVLD")
        result = iterate(coeffs, num_steps=1000, transient=100)
        assert result is not None
        xs, ys = result
        assert len(xs) == 1000
        assert len(ys) == 1000
        # Should be bounded
        assert np.all(np.abs(xs) < 10)
        assert np.all(np.abs(ys) < 10)

    def test_returns_numpy_arrays(self) -> None:
        coeffs = decode("FIRCDERRPVLD")
        result = iterate(coeffs, num_steps=100, transient=10)
        assert result is not None
        xs, ys = result
        assert isinstance(xs, np.ndarray)
        assert isinstance(ys, np.ndarray)
        assert xs.dtype == np.float64


# ---------------------------------------------------------------------------
# Lyapunov exponent
# ---------------------------------------------------------------------------


class TestLyapunov:
    def test_divergent_returns_none(self) -> None:
        result = lyapunov([1.2] * 12, num_steps=100, transient=10)
        assert result is None

    def test_known_chaotic(self) -> None:
        """FIRCDERRPVLD should have positive Lyapunov."""
        coeffs = decode("FIRCDERRPVLD")
        lyap = lyapunov(coeffs, num_steps=5000, transient=500)
        assert lyap is not None
        assert lyap > LYAPUNOV_ACCEPT_THRESHOLD

    def test_fixed_point_low_lyapunov(self) -> None:
        """A map that converges to a fixed point should have L <= 0."""
        # a1=0.1, a2=0.5, a7=0.2, a11=0.3, rest zero => stable fixed point
        coeffs = [0.1, 0.5, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3, 0.0]
        lyap = lyapunov(coeffs, num_steps=2000, transient=200)
        if lyap is not None:
            assert lyap < LYAPUNOV_ACCEPT_THRESHOLD


# ---------------------------------------------------------------------------
# Correlation dimension
# ---------------------------------------------------------------------------


class TestCorrelationDimension:
    def test_known_attractor_range(self) -> None:
        """A 2D quadratic attractor should have 1 < D < 2."""
        coeffs = decode("FIRCDERRPVLD")
        result = iterate(coeffs, num_steps=5000, transient=500)
        assert result is not None
        xs, ys = result
        dim = correlation_dimension(xs, ys)
        assert 1.0 < dim < 2.0

    def test_line_has_dimension_near_one(self) -> None:
        """Points on a line should have correlation dimension ~1."""
        t = np.linspace(0, 1, 1000)
        xs = t
        ys = 0.5 * t + 0.1  # Linear
        dim = correlation_dimension(xs, ys, num_samples=500, num_pairs=5000)
        assert 0.8 < dim < 1.3  # Allow some noise

    def test_uniform_square_dimension_near_two(self) -> None:
        """Uniform random points in a square should have D ~ 2."""
        rng = np.random.default_rng(42)
        xs = rng.uniform(0, 1, 10000)
        ys = rng.uniform(0, 1, 10000)
        dim = correlation_dimension(xs, ys, num_samples=2000, num_pairs=50000)
        assert 1.5 < dim < 2.5  # Wider tolerance for stochastic estimator


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class TestSearch:
    def test_finds_attractor(self) -> None:
        """Should find an attractor within 10000 attempts."""
        result = search(max_attempts=10000)
        assert result is not None
        assert len(result.code) == 12
        assert result.lyapunov >= LYAPUNOV_ACCEPT_THRESHOLD
        assert result.correlation_dim >= 1.0
        assert len(result.xs) > 0
        assert len(result.ys) > 0
        assert len(result.coefficients) == 12

    def test_code_matches_coefficients(self) -> None:
        """The returned code should decode back to the coefficients."""
        result = search(max_attempts=10000)
        assert result is not None
        decoded = decode(result.code)
        assert decoded == result.coefficients


# ---------------------------------------------------------------------------
# Generate from code
# ---------------------------------------------------------------------------


class TestGenerateFromCode:
    def test_known_attractor(self) -> None:
        result = generate_from_code("FIRCDERRPVLD")
        assert result is not None
        assert result.code == "FIRCDERRPVLD"
        assert result.lyapunov > 0
        assert result.correlation_dim > 0
        assert len(result.xs) == 11000

    def test_divergent_code(self) -> None:
        result = generate_from_code("YYYYYYYYYYYY")
        assert result is None

    def test_invalid_code_raises(self) -> None:
        with pytest.raises(ValueError):
            generate_from_code("INVALID")
