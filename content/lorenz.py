"""The Lorenz system in 3D: integrate, rotate, project, draw with the 2D tools.

The classic parameters (sigma=10, rho=28, beta=8/3) give the butterfly: two
lobes the orbit circles, switching lobes unpredictably. This module stays
separate from the 2D Sprott pipeline in `content/render.py` — it only borrows
the Canvas/Painter machinery, so a 3D render looks like the account.

Math: the Lorenz ODE
    dx/dt = sigma (y - x)
    dy/dt = x (rho - z) - y
    dz/dt = x y - beta z
integrated with classic RK4. Projection is a fixed tilt about the x-axis plus
a slow rotation about the z-axis (orthographic, so the shape never distorts).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

SIGMA = 10.0
RHO = 28.0
BETA = 8.0 / 3.0
DEFAULT_START = (0.1, 0.0, 0.0)


def lorenz_deriv(state: Array, sigma: float = SIGMA, rho: float = RHO,
                 beta: float = BETA) -> Array:
    """dx/dt, dy/dt, dz/dt at `state` (a length-3 array)."""
    x, y, z = state
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def fixed_points(sigma: float = SIGMA, rho: float = RHO, beta: float = BETA) -> list[Array]:
    """The three equilibria: the origin and the two lobe centres."""
    c = np.sqrt(beta * (rho - 1))
    return [np.array([0.0, 0.0, 0.0]), np.array([c, c, rho - 1]), np.array([-c, -c, rho - 1])]


def lorenz_step(state: Array, dt: float, sigma: float = SIGMA, rho: float = RHO,
                beta: float = BETA) -> Array:
    """One classic RK4 step of size `dt`."""
    k1 = lorenz_deriv(state, sigma, rho, beta)
    k2 = lorenz_deriv(state + 0.5 * dt * k1, sigma, rho, beta)
    k3 = lorenz_deriv(state + 0.5 * dt * k2, sigma, rho, beta)
    k4 = lorenz_deriv(state + dt * k3, sigma, rho, beta)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def lorenz_orbit(steps: int, dt: float = 0.01, start: tuple[float, float, float] = DEFAULT_START,
                 transient: int = 1000, sigma: float = SIGMA, rho: float = RHO,
                 beta: float = BETA) -> Array:
    """`(steps, 3)` points on the attractor, after discarding `transient` steps."""
    state = np.asarray(start, dtype=np.float64)
    for _ in range(transient):
        state = lorenz_step(state, dt, sigma, rho, beta)
    out = np.empty((steps, 3))
    for i in range(steps):
        state = lorenz_step(state, dt, sigma, rho, beta)
        out[i] = state
    return out


def project(points: Array, angle: float, tilt: float = 0.35) -> tuple[Array, Array, Array]:
    """Rotate `points` (N, 3) by `tilt` about x, then `angle` about z.

    Returns (u, v, depth): orthographic screen coordinates and the rotated
    z, which is 0 at the camera plane and grows towards the viewer.
    """
    ct, st = np.cos(tilt), np.sin(tilt)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    # Tilt about x: the butterfly tips towards the viewer.
    y1 = y * ct - z * st
    z1 = y * st + z * ct
    # Spin about z: the camera circles the attractor.
    ca, sa = np.cos(angle), np.sin(angle)
    u = x * ca - y1 * sa
    v = x * sa + y1 * ca
    return u, v, z1


def union_bounds(points: Array, angles: int = 8, tilt: float = 0.35) -> Array:
    """[x0, x1, y0, y1] covering the projection at every camera angle.

    The view is fixed to this box, so the camera can spin without the shape
    drifting or rescaling mid-reel.
    """
    lo = np.array([np.inf, np.inf])
    hi = np.array([-np.inf, -np.inf])
    for k in range(angles):
        u, v, _ = project(points, 2 * np.pi * k / angles, tilt)
        lo = np.minimum(lo, [u.min(), v.min()])
        hi = np.maximum(hi, [u.max(), v.max()])
    return np.array([lo[0], hi[0], lo[1], hi[1]])
