"""Pen-plotter export: the attractor as clean vector marks (SVG).

A plotter draws with a real pen, so the picture must be vectors, not pixels.
But a discrete map's orbit is not a continuous line — successive points hop
all over the attractor, so joining them would be a scribble of long jumps.
The honest plotter form for these maps is stipple: one tiny dot per orbit
point. Four thousand dots from a fine pen reads exactly like the density
pictures, and a plotter can draw it. (A continuous system such as the Lorenz
ODE would be a genuine polyline instead; see content/lorenz.py.)

The SVG is black dots on white, no fill, no shading — ready for a plotter
or a laser cutter.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from content import render as R
from content.formats import Box

Array = NDArray[np.float64]


def orbit_points(coeffs, points: int = 4000, width: int = 1080, height: int = 1350,
                 margin: int = 60) -> Array:
    """The attractor as page-space points, one per orbit step, fitted to the page."""
    xs, ys = R.orbit(coeffs, points)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if not ok.any():
        return np.empty((0, 2))
    b = R.bounds_of(xs[ok], ys[ok])
    view = R.fit_view(b, Box(margin, margin, width - margin, height - margin))
    u, v = view.to_px(xs[ok], ys[ok])
    return np.stack([u, v], axis=1)


def to_svg(points: Array, width: int = 1080, height: int = 1350, radius: float = 1.6,
           code: str = "") -> str:
    """Black-on-white SVG of one dot per point; the code rides along as a comment."""
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">']
    if code:
        lines.append(f"<!-- strange attractor {code}: {len(points)} dots, one per orbit point -->")
    lines.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    lines.append(f'<g fill="black">')
    for x, y in points:
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}"/>')
    lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"
