"""Other 2D chaotic maps, drawn with the same renderer as the Sprott maps.

These are not Sprott's 12-coefficient maps, so they have no 12-letter code:
each family is a named recipe with its own parameters. Sampling and shading
reuse `content.render` (Canvas, View, palettes), so the pictures look like
the account.

Families (all verified bounded and non-degenerate from their default start):
  henon:          x' = 1 - a x^2 + y,  y' = b x            (a=1.4, b=0.3)
  ikeda:          the Ikeda map, swirling lace             (u=0.9; the often
                  quoted 0.918 sits in a periodic window for this form)
  chirikov:       the standard map, chaotic sea + islands  (k=0.9)
  de_jong:        x' = sin(a y) - cos(b x), y' = sin(c x) - cos(d y)
  clifford:       x' = sin(a y) + c cos(a x), y' = sin(b x) + d cos(b y)
  gumowski_mira:  the Gumowski-Mira map                   (a=0.008, b=0.05, mu=-0.1)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from app import engine
from content import render as R
from content.formats import Box, Spec

Array = NDArray[np.float64]


def _henon(x, y, a=1.4, b=0.3):
    return 1 - a * x * x + y, b * x


def _ikeda(x, y, u=0.9):
    t = 0.4 - 6 / (1 + x * x + y * y)
    return 1 + u * (x * np.cos(t) - y * np.sin(t)), u * (x * np.sin(t) + y * np.cos(t))


def _chirikov(x, y, k=0.9):
    p = y + k * np.sin(x)
    return (x + p + np.pi) % (2 * np.pi) - np.pi, (p + np.pi) % (2 * np.pi) - np.pi


def _de_jong(x, y, a=1.4, b=-2.3, c=2.4, d=-2.1):
    return np.sin(a * y) - np.cos(b * x), np.sin(c * x) - np.cos(d * y)


def _clifford(x, y, a=-1.4, b=1.6, c=1.0, d=0.7):
    return np.sin(a * y) + c * np.cos(a * x), np.sin(b * x) + d * np.cos(b * y)


def _gumowski_mira(x, y, a=0.008, b=0.05, mu=-0.1):
    def f(v):
        return mu * v + 2 * (1 - mu) * v * v / (1 + v * v)
    xn = y + a * (1 - b * y * y) * y + f(x)
    return xn, -x + f(xn)


# name -> (step function, default start). Starts are the ones verified to
# land on the chaotic attractor, not a fixed point or the origin.
MAPS: dict[str, tuple] = {
    "henon": (_henon, (0.0, 0.0)),
    "ikeda": (_ikeda, (0.3, 0.2)),
    "chirikov": (_chirikov, (0.1, 0.0)),
    "de_jong": (_de_jong, (0.0, 0.0)),
    "clifford": (_clifford, (0.0, 0.0)),
    "gumowski_mira": (_gumowski_mira, (0.5, 0.5)),
}

DESCRIPTIONS = {
    "henon": "The Hénon map — the simplest strange attractor, a folded banana",
    "ikeda": "The Ikeda map — swirling lace from a laser cavity",
    "chirikov": "The Chirikov standard map — a chaotic sea with islands of order",
    "de_jong": "The De Jong map — wispy, feathery, never the same twice",
    "clifford": "The Clifford map — sine waves folded into lace",
    "gumowski_mira": "The Gumowski–Mira map — a strange attractor with a hole in it",
}


def step(name: str, x, y):
    """One iterate of the named map."""
    fn, _ = MAPS[name]
    return fn(x, y)


def sample_map(name: str, seeds: int = 1024, steps: int = 2000, transient: int = 500,
               seed: int = 0) -> tuple[Array, Array]:
    """`(steps, seeds)` arrays of orbit points, NaN where a seed diverged.

    Seeds start within 1e-7 of the family's default start, so they share its
    basin; chaos spreads them across the attractor during the transient.
    """
    if name not in MAPS:
        raise ValueError(f"unknown map {name!r}; choose from {', '.join(MAPS)}")
    fn, (x0, y0) = MAPS[name]
    rng = np.random.default_rng(seed)
    x = x0 + rng.normal(0.0, 1e-7, seeds)
    y = y0 + rng.normal(0.0, 1e-7, seeds)
    with np.errstate(all="ignore"):
        for _ in range(transient):
            x, y = fn(x, y)
        xs = np.empty((steps, seeds))
        ys = np.empty((steps, seeds))
        for i in range(steps):
            x, y = fn(x, y)
            xs[i], ys[i] = x, y
    bad = ~((np.abs(xs) + np.abs(ys)) < engine.DIVERGENCE_THRESHOLD)
    bad |= ~np.isfinite(xs) | ~np.isfinite(ys)
    xs[bad] = np.nan
    ys[bad] = np.nan
    return xs, ys


def map_bounds(name: str) -> Array | None:
    """Robust [x0, x1, y0, y1] of the map's attractor, or None if it diverges."""
    xs, ys = sample_map(name, seeds=1024, steps=96, transient=400)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if not ok.any() or ok.mean() < 0.3:
        return None
    return R.bounds_of(xs, ys)


def draw_map(name: str, s: Spec, box: Box, palette: str = "ember", points: int = 3_000_000,
             ss: int = 1, b: Array | None = None
             ) -> tuple[NDArray[np.uint8], R.View | None]:
    """Full-canvas image of a map family fitted into `box` (black if it diverges)."""
    if name not in MAPS:
        raise ValueError(f"unknown map {name!r}; choose from {', '.join(MAPS)}")
    b = map_bounds(name) if b is None else b
    if b is None:
        return np.zeros((s.height, s.width, 3), np.uint8), None
    view = R.fit_view(b, box)
    canvas = R.Canvas.for_spec(s, view, palette, ss=ss)
    xs, ys = sample_map(name, seeds=8192, steps=max(1, points // 8192))
    canvas.add(xs, ys)
    return canvas.shade(palette), view
