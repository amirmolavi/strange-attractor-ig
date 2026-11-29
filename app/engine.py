"""Core math engine for 2D quadratic strange attractor generation.

Implements Sprott (1993): iterated quadratic map, Lyapunov exponent via
two-trajectory renormalization, correlation dimension via Grassberger-Procaccia,
A-Y 12-letter encoding, and random search.
"""

from __future__ import annotations

import math
import random
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_COEFFICIENTS = 12
COEFF_MIN = -1.2
COEFF_MAX = 1.2
COEFF_STEP = 0.1
NUM_LEVELS = 25  # A through Y

INITIAL_X = 0.05
INITIAL_Y = 0.05

DIVERGENCE_THRESHOLD = 1e6
D0 = 1e-6  # Initial separation for two-trajectory Lyapunov

# Lyapunov threshold for accepting a strange attractor (paper scale)
LYAPUNOV_ACCEPT_THRESHOLD = 0.005

# Correlation dimension threshold
CORR_DIM_ACCEPT_THRESHOLD = 1.0

# Iteration counts
TRANSIENT_STEPS = 1000
ITERATE_STEPS = 11000
LYAPUNOV_STEPS = 11000


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class AttractorResult(NamedTuple):
    """Result of a successful attractor generation."""

    xs: NDArray[np.float64]
    ys: NDArray[np.float64]
    lyapunov: float
    correlation_dim: float
    code: str | None          # None when the coefficients are off the A-Y grid
    coefficients: list[float]


# ---------------------------------------------------------------------------
# Encoding / Decoding (A-Y, 12 letters)
# ---------------------------------------------------------------------------

def encode(coefficients: list[float]) -> str:
    """Encode 12 coefficients to a 12-letter A-Y code.

    Each coefficient is on the grid [-1.2, +1.2] in steps of 0.1.
    A = -1.2, M = 0.0, Y = +1.2.
    """
    if len(coefficients) != NUM_COEFFICIENTS:
        raise ValueError(f"Expected {NUM_COEFFICIENTS} coefficients, got {len(coefficients)}")

    letters: list[str] = []
    for a in coefficients:
        index = round((a - COEFF_MIN) / COEFF_STEP)
        if index < 0 or index >= NUM_LEVELS:
            raise ValueError(f"Coefficient {a} out of range [{COEFF_MIN}, {COEFF_MAX}]")
        letters.append(chr(65 + index))
    return "".join(letters)


def decode(code: str) -> list[float]:
    """Decode a 12-letter A-Y code to 12 coefficients.

    Returns coefficients on the grid [-1.2, +1.2] in steps of 0.1.
    """
    # Strip the 'E' prefix if present (paper convention for 2D quadratic)
    if len(code) == 13 and code[0] == "E":
        code = code[1:]

    if len(code) != NUM_COEFFICIENTS:
        raise ValueError(f"Expected {NUM_COEFFICIENTS} letters, got {len(code)}")

    coefficients: list[float] = []
    for ch in code:
        index = ord(ch) - 65
        if index < 0 or index >= NUM_LEVELS:
            raise ValueError(f"Invalid character '{ch}' in code (must be A-Y)")
        val = index * COEFF_STEP + COEFF_MIN
        # Round to avoid floating-point drift
        coefficients.append(round(val, 1))
    return coefficients


# ---------------------------------------------------------------------------
# Random coefficient generation (on the grid)
# ---------------------------------------------------------------------------

def random_coefficients() -> list[float]:
    """Generate 12 random coefficients on the A-Y grid.

    Each coefficient is 0.1 * (INT(25*RND) - 12), matching Sprott's BASIC code.
    """
    return [round(0.1 * (random.randint(0, 24) - 12), 1) for _ in range(NUM_COEFFICIENTS)]


# ---------------------------------------------------------------------------
# Quadratic map iteration
# ---------------------------------------------------------------------------

def step(x: float, y: float, a: list[float]) -> tuple[float, float]:
    """Advance one step of the 2D quadratic map.

    x' = a[0] + a[1]*x + a[2]*x^2 + a[3]*x*y + a[4]*y + a[5]*y^2
    y' = a[6] + a[7]*x + a[8]*x^2 + a[9]*x*y + a[10]*y + a[11]*y^2
    """
    x_new = a[0] + a[1] * x + a[2] * x * x + a[3] * x * y + a[4] * y + a[5] * y * y
    y_new = a[6] + a[7] * x + a[8] * x * x + a[9] * x * y + a[10] * y + a[11] * y * y
    return x_new, y_new


def iterate(
    coefficients: list[float],
    num_steps: int = ITERATE_STEPS,
    transient: int = TRANSIENT_STEPS,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Iterate the quadratic map, discarding transient steps.

    Returns (xs, ys) arrays of the orbit, or None if the orbit diverges.
    """
    x, y = INITIAL_X, INITIAL_Y
    a = coefficients

    # Discard transient
    for _ in range(transient):
        x, y = step(x, y, a)
        if abs(x) + abs(y) > DIVERGENCE_THRESHOLD:
            return None

    # Collect orbit
    xs = np.empty(num_steps, dtype=np.float64)
    ys = np.empty(num_steps, dtype=np.float64)

    for i in range(num_steps):
        x, y = step(x, y, a)
        if abs(x) + abs(y) > DIVERGENCE_THRESHOLD:
            return None
        xs[i] = x
        ys[i] = y

    return xs, ys


# ---------------------------------------------------------------------------
# Lyapunov exponent (two-trajectory renormalization method)
# ---------------------------------------------------------------------------

def lyapunov(
    coefficients: list[float],
    num_steps: int = LYAPUNOV_STEPS,
    transient: int = TRANSIENT_STEPS,
) -> float | None:
    """Compute the largest Lyapunov exponent via two-trajectory renormalization.

    Uses the method from Sprott's paper: run a reference trajectory and a test
    trajectory offset by d0. Each step, measure the new separation, accumulate
    log((d/d0)^2), and renormalize the test point back to distance d0 along the
    separation direction.

    Returns L in bits/iteration, or None if the orbit diverges.

    The paper's BASIC code accumulates log(DF) where DF = (d/d0)^2 (squared
    ratio), then multiplies by 0.721347 (= 1/(2*ln2)). This gives the Lyapunov
    exponent in bits/iteration. The physicist confirmed this constant is correct.
    """
    a = coefficients
    x, y = INITIAL_X, INITIAL_Y
    # Test point offset in x direction
    xe, ye = x + D0, y

    # Discard transient (both trajectories)
    for _ in range(transient):
        x, y = step(x, y, a)
        xe, ye = step(xe, ye, a)
        if abs(x) + abs(y) > DIVERGENCE_THRESHOLD:
            return None
        if abs(xe) + abs(ye) > DIVERGENCE_THRESHOLD:
            return None

        # Renormalize test point during transient too
        dx = xe - x
        dy = ye - y
        d = math.sqrt(dx * dx + dy * dy)
        if d == 0.0:
            return None
        xe = x + D0 * dx / d
        ye = y + D0 * dy / d

    # Accumulate Lyapunov sum using squared ratio (matching paper's method)
    lsum = 0.0
    for _ in range(num_steps):
        x, y = step(x, y, a)
        xe, ye = step(xe, ye, a)
        if abs(x) + abs(y) > DIVERGENCE_THRESHOLD:
            return None
        if abs(xe) + abs(ye) > DIVERGENCE_THRESHOLD:
            return None

        dx = xe - x
        dy = ye - y
        d2 = dx * dx + dy * dy  # d^2
        d = math.sqrt(d2)
        if d == 0.0:
            return None

        # Accumulate log of squared ratio: log((d/d0)^2)
        df = d2 / (D0 * D0)
        lsum += math.log(df)

        # Renormalize test point
        xe = x + D0 * dx / d
        ye = y + D0 * dy / d

    # 0.721347 = 1/(2*ln2), converts from nats (of squared ratio) to bits
    lyap = 0.721347 * lsum / num_steps
    return lyap


# ---------------------------------------------------------------------------
# Correlation dimension (Grassberger-Procaccia algorithm)
# ---------------------------------------------------------------------------

def correlation_dimension(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    num_samples: int = 500,
    num_pairs: int = 5000,
    seed: int | None = None,
) -> float:
    """Estimate the correlation dimension using the Grassberger-Procaccia method.

    Randomly samples pairs of points from the orbit and computes the correlation
    integral C(r) for a range of radii r, then estimates D2 from the log-log slope.

    Uses a subset of `num_samples` points from the orbit to keep computation
    tractable, and evaluates `num_pairs` random pairs. Pass `seed` for a
    repeatable estimate (the default draws fresh pairs, so F varies by ~±0.05).
    """
    n = len(xs)
    if n < num_samples:
        num_samples = n

    # Subsample the orbit uniformly
    indices = np.linspace(0, n - 1, num_samples, dtype=int)
    px = xs[indices]
    py = ys[indices]

    # Compute distances for random pairs
    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, num_samples, size=num_pairs)
    j_idx = rng.integers(0, num_samples, size=num_pairs)
    # Avoid self-pairs
    mask = i_idx != j_idx
    i_idx = i_idx[mask]
    j_idx = j_idx[mask]

    dx = px[i_idx] - px[j_idx]
    dy = py[i_idx] - py[j_idx]
    distances = np.sqrt(dx * dx + dy * dy)

    if len(distances) == 0:
        return 0.0

    # Choose radius range: from small to large
    d_sorted = np.sort(distances)
    # Use percentiles to define the fitting range (avoid extremes)
    r_min = d_sorted[max(1, len(d_sorted) // 20)]
    r_max = d_sorted[len(d_sorted) * 4 // 5]

    if r_min <= 0 or r_max <= r_min:
        return 0.0

    # Evaluate C(r) at several radii on a log scale
    num_radii = 20
    radii = np.logspace(np.log10(r_min), np.log10(r_max), num_radii)

    log_r = np.empty(num_radii)
    log_c = np.empty(num_radii)

    total_pairs = len(distances)
    for k, r in enumerate(radii):
        count = np.sum(distances < r)
        if count == 0:
            log_c[k] = np.nan
        else:
            log_c[k] = np.log(count / total_pairs)
        log_r[k] = np.log(r)

    # Remove NaN entries
    valid = ~np.isnan(log_c)
    log_r = log_r[valid]
    log_c = log_c[valid]

    if len(log_r) < 3:
        return 0.0

    # Linear regression on log-log plot: slope = correlation dimension
    # Use the middle portion for best estimate
    n_valid = len(log_r)
    start = n_valid // 4
    end = 3 * n_valid // 4
    if end - start < 3:
        start = 0
        end = n_valid

    lr = log_r[start:end]
    lc = log_c[start:end]

    if len(lr) < 2:
        return 0.0

    # Least-squares slope
    slope, _ = np.polyfit(lr, lc, 1)
    return float(slope)


# ---------------------------------------------------------------------------
# Search loop
# ---------------------------------------------------------------------------

def search(
    max_attempts: int = 10000,
    num_points: int = ITERATE_STEPS,
) -> AttractorResult | None:
    """Search for a random strange attractor.

    Generates random coefficient sets on the A-Y grid and tests each for:
    1. Bounded orbit (no divergence)
    2. Positive Lyapunov exponent >= 0.005 (chaotic)
    3. Correlation dimension >= 1.0 (genuine strange attractor)

    Returns an AttractorResult on success, or None if no attractor found
    within max_attempts.
    """
    for _ in range(max_attempts):
        coefficients = random_coefficients()

        # Quick Lyapunov check first (cheaper than full iteration + corr dim)
        lyap = lyapunov(coefficients)
        if lyap is None or lyap < LYAPUNOV_ACCEPT_THRESHOLD:
            continue

        # Generate a short orbit for the correlation-dimension gate. Screening at
        # full plotting density would cost a long iteration per candidate that
        # clears the Lyapunov gate, most of which are still rejected here.
        result = iterate(coefficients)
        if result is None:
            continue

        xs, ys = result

        # Compute correlation dimension
        corr_dim = correlation_dimension(xs, ys)
        if corr_dim < CORR_DIM_ACCEPT_THRESHOLD:
            continue

        # Accepted — now re-iterate at the requested plotting density
        if num_points != ITERATE_STEPS:
            dense = iterate(coefficients, num_steps=num_points)
            if dense is None:
                continue
            xs, ys = dense

        code = encode(coefficients)
        return AttractorResult(
            xs=xs,
            ys=ys,
            lyapunov=lyap,
            correlation_dim=corr_dim,
            code=code,
            coefficients=coefficients,
        )

    return None


def is_on_grid(coefficients: list[float], tol: float = 1e-9) -> bool:
    """True if every coefficient sits on the 0.1-step [-1.2, 1.2] lattice.

    Only lattice points have a letter code, so this decides whether a set of
    coefficients can be named.
    """
    for a in coefficients:
        if a < COEFF_MIN - tol or a > COEFF_MAX + tol:
            return False
        if abs(a - round((a - COEFF_MIN) / COEFF_STEP) * COEFF_STEP - COEFF_MIN) > tol:
            return False
    return True


def nearest_code(coefficients: list[float]) -> str:
    """The code of the closest lattice point, for off-grid coefficients.

    The nearest lattice point is a different attractor — sometimes a divergent
    one — so this is a label for orientation, not a substitute for the values.
    """
    snapped = [
        round(
            min(max(round((a - COEFF_MIN) / COEFF_STEP), 0), NUM_LEVELS - 1)
            * COEFF_STEP + COEFF_MIN,
            1,
        )
        for a in coefficients
    ]
    return encode(snapped)


def generate_from_coefficients(
    coefficients: list[float],
    num_points: int = ITERATE_STEPS,
) -> AttractorResult | None:
    """Generate an attractor from twelve arbitrary coefficients.

    Accepts values anywhere in the reals, not just the A-Y lattice. `code` on the
    result is the letter code when the values happen to be on-grid, otherwise None.

    `num_points` controls the orbit length; a high count (~250k) renders the
    attractor's sheets as continuous lines rather than scattered dots.

    Returns the full orbit and diagnostics, or None if the orbit diverges.
    """
    if len(coefficients) != NUM_COEFFICIENTS:
        raise ValueError(
            f"Expected {NUM_COEFFICIENTS} coefficients, got {len(coefficients)}"
        )

    lyap = lyapunov(coefficients)
    if lyap is None:
        return None

    result = iterate(coefficients, num_steps=num_points)
    if result is None:
        return None

    xs, ys = result
    corr_dim = correlation_dimension(xs, ys)

    return AttractorResult(
        xs=xs,
        ys=ys,
        lyapunov=lyap,
        correlation_dim=corr_dim,
        code=encode(coefficients) if is_on_grid(coefficients) else None,
        coefficients=list(coefficients),
    )


def generate_from_code(
    code: str,
    num_points: int = ITERATE_STEPS,
) -> AttractorResult | None:
    """Generate an attractor from a known 12-letter A-Y code.

    Returns the full orbit and diagnostics, or None if the orbit diverges.
    """
    return generate_from_coefficients(decode(code), num_points=num_points)
