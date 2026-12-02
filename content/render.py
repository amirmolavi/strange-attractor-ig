"""Rendering primitives: sampling the attractor, density images, text, video.

The web app plots one dot per orbit point. Here we instead run thousands of orbits
side by side (numpy, vectorised over orbits), bin millions of points into a pixel
histogram, and shade log-density through a colour palette. Sparse filaments glow
faintly and dense folds burn bright.

The map, its constants and the divergence rule come from `app.engine`; nothing
here redefines the maths. Layout positions come from `content.formats`.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageChops, ImageDraw, ImageFont

from app import engine
from content.formats import Box, Spec

Array = NDArray[np.float64]

# Colour ramps from empty (t=0, always black) to densest (t=1).
PALETTES: dict[str, list[tuple[int, int, int]]] = {
    "ember": [(0, 0, 0), (38, 8, 58), (128, 24, 82), (222, 78, 46), (255, 170, 70), (255, 238, 190)],
    "ice": [(0, 0, 0), (6, 18, 58), (18, 72, 150), (52, 168, 220), (170, 236, 250), (250, 255, 255)],
    "gold": [(0, 0, 0), (40, 26, 8), (120, 82, 28), (205, 156, 70), (246, 220, 150), (255, 250, 230)],
    "mono": [(0, 0, 0), (255, 255, 255)],
    # "spectrum" is special: hue comes from the direction each point jumped.
    "spectrum": [(0, 0, 0), (255, 255, 255)],
}

ACCENT = (255, 150, 60)
TEXT = (235, 235, 235)
MUTED = (140, 140, 140)
RED = (240, 80, 70)
CYAN = (80, 215, 255)
MAGENTA = (255, 70, 170)

MONO_FONTS = [("/System/Library/Fonts/SFNSMono.ttf", 0), ("/System/Library/Fonts/Menlo.ttc", 0),
              ("DejaVuSansMono.ttf", 0)]
SANS_FONTS = {
    "regular": [("/System/Library/Fonts/Avenir Next.ttc", 7), ("DejaVuSans.ttf", 0)],
    "bold": [("/System/Library/Fonts/Avenir Next.ttc", 2), ("DejaVuSans-Bold.ttf", 0)],
}


# ---------------------------------------------------------------------------
# Sampling the attractor
# ---------------------------------------------------------------------------

def quad(a: Array, x: Array, y: Array) -> tuple[Array, Array]:
    """The Sprott quadratic map, vectorised. Same equations as engine.step."""
    xn = a[0] + a[1] * x + a[2] * x * x + a[3] * x * y + a[4] * y + a[5] * y * y
    yn = a[6] + a[7] * x + a[8] * x * x + a[9] * x * y + a[10] * y + a[11] * y * y
    return xn, yn


def bounded(x: Array, y: Array) -> NDArray[np.bool_]:
    # NaN compares False, so overflowed orbits drop out here too.
    return np.abs(x) + np.abs(y) < engine.DIVERGENCE_THRESHOLD


class Orbits:
    """Many orbits of one map, iterated in lockstep.

    Seeds start within 1e-7 of the paper's (0.05, 0.05) so they share its basin;
    chaos spreads them across the attractor during the transient.
    """

    def __init__(self, coeffs, seeds: int, transient: int = 500, seed: int = 0):
        self.a = np.asarray(coeffs, dtype=np.float64)
        rng = np.random.default_rng(seed)
        x = engine.INITIAL_X + rng.normal(0.0, 1e-7, seeds)
        y = engine.INITIAL_Y + rng.normal(0.0, 1e-7, seeds)
        with np.errstate(all="ignore"):
            for _ in range(transient):
                x, y = quad(self.a, x, y)
        alive = bounded(x, y)
        self.survival = float(alive.mean())
        self.x, self.y = x[alive], y[alive]

    @property
    def empty(self) -> bool:
        return self.x.size == 0

    def advance(self, steps: int) -> tuple[Array, Array]:
        """Iterate `steps` times; return (steps, n) arrays, NaN where diverged."""
        n = self.x.size
        xs = np.empty((steps, n))
        ys = np.empty((steps, n))
        x, y = self.x, self.y
        with np.errstate(all="ignore"):
            for i in range(steps):
                x, y = quad(self.a, x, y)
                xs[i], ys[i] = x, y
        bad = ~bounded(xs, ys)
        xs[bad] = np.nan
        ys[bad] = np.nan
        self.x, self.y = x, y
        return xs, ys


def orbit(coeffs, steps: int, transient: int = 1000, start: tuple[float, float] | None = None
          ) -> tuple[Array, Array]:
    """One orbit, as the app computes it (from (0.05, 0.05) unless `start`)."""
    a = np.asarray(coeffs, dtype=np.float64)
    x, y = start or (engine.INITIAL_X, engine.INITIAL_Y)
    xs, ys = np.full(steps, np.nan), np.full(steps, np.nan)
    with np.errstate(all="ignore"):
        for i in range(transient + steps):
            x, y = quad(a, x, y)
            if not abs(x) + abs(y) < engine.DIVERGENCE_THRESHOLD:
                break
            if i >= transient:
                xs[i - transient], ys[i - transient] = x, y
    return xs, ys


def survival(coeffs, seeds: int = 256, transient: int = 400) -> float:
    """Fraction of seed orbits that stay bounded: 0 means the map blows up."""
    return Orbits(coeffs, seeds=seeds, transient=transient).survival


def orient(xs: Array, ys: Array, rotate: bool) -> tuple[Array, Array]:
    """Optionally turn the attractor a quarter-turn to fill a tall canvas."""
    return (ys, -xs) if rotate else (xs, ys)


def bounds_of(xs: Array, ys: Array, pad: float = 1e-3) -> Array | None:
    ok = np.isfinite(xs) & np.isfinite(ys)
    if not ok.any():
        return None
    x0, x1 = np.percentile(xs[ok], [0.02, 99.98])
    y0, y1 = np.percentile(ys[ok], [0.02, 99.98])
    # A fixed point has zero extent; give it a tiny box rather than divide by 0.
    if x1 - x0 < pad:
        x0, x1 = x0 - pad, x1 + pad
    if y1 - y0 < pad:
        y0, y1 = y0 - pad, y1 + pad
    return np.array([x0, x1, y0, y1])


def bounds(coeffs, rotate: bool = False) -> Array | None:
    """Robust [x0, x1, y0, y1] of the attractor, or None if it diverges."""
    orbits = Orbits(coeffs, seeds=1024, transient=400)
    if orbits.empty or orbits.survival < 0.3:
        return None
    return bounds_of(*orient(*orbits.advance(96), rotate))


# ---------------------------------------------------------------------------
# Projection and density
# ---------------------------------------------------------------------------

@dataclass
class View:
    """Maps data coordinates to pixel coordinates (y up in data, down in pixels)."""

    cx: float
    cy: float
    scale: float  # pixels per data unit
    px: float
    py: float
    rotate: bool = False

    def to_px(self, x, y):
        x, y = orient(np.asarray(x, float), np.asarray(y, float), self.rotate)
        return (x - self.cx) * self.scale + self.px, self.py - (y - self.cy) * self.scale


def fit_view(b: Array, box: Box, rotate: bool = False, margin: float = 0.04) -> View:
    scale = min(box.w * (1 - 2 * margin) / (b[1] - b[0]), box.h * (1 - 2 * margin) / (b[3] - b[2]))
    return View(cx=(b[0] + b[1]) / 2, cy=(b[2] + b[3]) / 2, scale=scale,
                px=box.cx, py=box.cy, rotate=rotate)


class Canvas:
    """Accumulates a supersampled hit-count histogram (plus jump directions)."""

    def __init__(self, width: int, height: int, view: View, ss: int = 1, directions: bool = False,
                 weights: bool = False):
        self.width, self.height = width, height
        self.view = view
        self.ss = ss
        self.w, self.h = width * ss, height * ss
        self.counts = np.zeros(self.w * self.h)
        self.directions = directions
        if directions:
            self.cos = np.zeros(self.w * self.h)
            self.sin = np.zeros(self.w * self.h)
        # Optional per-point scalar (age, speed, ...) summed alongside counts,
        # so a pixel's mean weight can colour it. See add() / shade_mode().
        self.wsum = np.zeros(self.w * self.h) if weights else None

    @classmethod
    def for_spec(cls, s: Spec, view: View, palette: str, ss: int = 1) -> "Canvas":
        return cls(s.width, s.height, view, ss=ss, directions=palette == "spectrum")

    def add(self, xs: Array, ys: Array, weights: Array | None = None) -> None:
        """Bin points into the histogram (and, if given, sum `weights` per pixel).

        `weights` must match `xs`/`ys` in shape; it is how colour-by-property
        modes (age, speed) learn what each point was.
        """
        u, w = self.view.to_px(xs, ys)
        u, w = u * self.ss, w * self.ss
        ok = np.isfinite(u) & np.isfinite(w) & (u >= 0) & (u < self.w) & (w >= 0) & (w < self.h)
        if self.directions:
            # Hue = direction of the jump that landed on this point.
            ox, oy = orient(xs, ys, self.view.rotate)
            ang = np.full(ox.shape, np.nan)
            if ox.ndim == 2:
                ang[1:] = np.arctan2(oy[1:] - oy[:-1], ox[1:] - ox[:-1])
            else:
                ang[1:] = np.arctan2(np.diff(oy), np.diff(ox))
            ok &= np.isfinite(ang)
        idx = w[ok].astype(np.int64) * self.w + u[ok].astype(np.int64)
        size = self.w * self.h
        self.counts += np.bincount(idx, minlength=size)
        if self.directions:
            self.cos += np.bincount(idx, weights=np.cos(ang[ok]), minlength=size)
            self.sin += np.bincount(idx, weights=np.sin(ang[ok]), minlength=size)
        if weights is not None:
            if self.wsum is None:
                raise ValueError("canvas was created without weights=True")
            self.wsum += np.bincount(idx, weights=np.asarray(weights)[ok], minlength=size)

    def fill(self, orbits: Orbits, points: int, chunk_steps: int = 128) -> None:
        """Draw roughly `points` points from `orbits`, in memory-bounded chunks."""
        if orbits.empty:
            return
        steps = max(1, points // orbits.x.size)
        while steps > 0:
            k = min(chunk_steps, steps)
            self.add(*orbits.advance(k))
            steps -= k

    def fill_weighted(self, orbits: Orbits, points: int, mode: str,
                      chunk_steps: int = 128) -> None:
        """Like fill(), but each point also carries a scalar weight for shade_mode().

        mode "age": the weight is the iteration index, so the shape colours
        itself rainbow as it is drawn. mode "speed": the weight is how far the
        point jumped in one step, so fast stretches stand out.
        """
        if mode not in ("age", "speed"):
            raise ValueError(f"fill_weighted needs mode 'age' or 'speed', got {mode!r}")
        if orbits.empty:
            return
        steps = max(1, points // orbits.x.size)
        step = 0
        prev: tuple[Array, Array] | None = None
        while steps > 0:
            k = min(chunk_steps, steps)
            xs, ys = orbits.advance(k)
            if mode == "age":
                w = (step + np.arange(k))[:, None] * np.ones_like(xs)
            else:
                w = np.zeros_like(xs)
                if prev is not None:
                    w[0] = np.hypot(xs[0] - prev[0], ys[0] - prev[1])
                w[1:] = np.hypot(np.diff(xs, axis=0), np.diff(ys, axis=0))
                prev = (xs[-1], ys[-1])
            # NaN points (diverged orbits) carry no weight; add() drops them.
            w = np.where(np.isfinite(xs) & np.isfinite(ys), w, 0.0)
            self.add(xs, ys, weights=w)
            step += k
            steps -= k

    def _grid(self, flat: Array) -> Array:
        g = flat.reshape(self.h, self.w)
        if self.ss > 1:
            g = g.reshape(self.height, self.ss, self.width, self.ss).sum(axis=(1, 3))
        return g

    def exposure_ref(self, blur: int = 1) -> float:
        """The 99.6th-percentile lit log-density: pin it to stop flicker.

        shade() computes this per frame; when many frames share one scene
        (a zoom dive), compute it once from the first frame and pass it as
        `ref` to every shade() so brightness stays put as the view changes.
        """
        d = _blur(self._grid(self.counts).astype(np.float32), blur)
        ld = np.log1p(d)
        lit = ld[ld > 0]
        return float(np.percentile(lit, 99.6)) if lit.size else 1.0

    def shade(self, palette: str = "ember", gamma: float = 0.6, ref: float | None = None,
              blur: int = 1) -> NDArray[np.uint8]:
        """Colour the histogram as an (h, w, 3) uint8 array.

        Exposure: the 99.6th-percentile lit pixel maps to full brightness, so
        images look alike whatever the point count. Pass `ref` to pin it.
        """
        d = _blur(self._grid(self.counts).astype(np.float32), blur)
        ld = np.log1p(d)
        if ref is None:
            lit = ld[ld > 0]
            ref = float(np.percentile(lit, 99.6)) if lit.size else 1.0
        t = np.clip(ld / np.float32(max(ref, 1e-9)), 0.0, 1.0) ** np.float32(gamma)

        if palette != "spectrum" or not self.directions:
            # uint8 lookup keeps print-size canvases (tens of MP) within memory.
            lut8 = (lut(palette) * 255).round().astype(np.uint8)
            return lut8[(t * 1023).astype(np.int32)]
        if palette == "spectrum" and self.directions:
            c = _blur(self._grid(self.cos), blur)
            s = _blur(self._grid(self.sin), blur)
            hue = (np.arctan2(s, c) / (2 * np.pi)) % 1.0
            # Saturation fades towards white where the density is highest.
            sat = 0.9 * (1.0 - 0.6 * t**3)
            rgb = _hsv_to_rgb(hue, sat, t)
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def shade_mode(self, mode: str, palette: str = "ember", gamma: float = 0.6,
                   ref: float | None = None, blur: int = 1) -> NDArray[np.uint8]:
        """Colour the histogram by a property of the orbit, not just density.

        mode "palette" is the original look (delegates to shade()). mode "heat"
        is a heat-glow: density itself picks the colour, black → red → orange →
        yellow → white. modes "age" and "speed" need weights (see
        fill_weighted): the mean weight per pixel picks a rainbow hue while
        density still sets the brightness, so the shape draws itself in colour
        over time, or fast stretches stand out.
        """
        if mode == "palette":
            return self.shade(palette, gamma=gamma, ref=ref, blur=blur)
        d = _blur(self._grid(self.counts).astype(np.float32), blur)
        ld = np.log1p(d)
        if ref is None:
            lit = ld[ld > 0]
            ref = float(np.percentile(lit, 99.6)) if lit.size else 1.0
        t = np.clip(ld / np.float32(max(ref, 1e-9)), 0.0, 1.0) ** np.float32(gamma)
        if mode == "heat":
            lut8 = (_heat_lut() * 255).round().astype(np.uint8)
            return lut8[(t * 1023).astype(np.int32)]
        if mode in ("age", "speed"):
            if self.wsum is None:
                raise ValueError(f"shade_mode({mode!r}) needs weights: fill_weighted first")
            counts = self._grid(self.counts)
            mean = np.where(counts > 0, self._grid(self.wsum) / np.maximum(counts, 1), 0.0)
            # Rank-normalise the mean weight over lit pixels: a linear stretch
            # would leave most pixels bunched at one hue, because the mean
            # age/speed is bell-shaped. Ranks spread the rainbow evenly, so
            # the shape really does draw itself in colour.
            lit = mean[counts > 0]
            order = np.argsort(lit)
            ranks = np.empty_like(lit)
            ranks[order] = np.arange(len(lit)) / max(len(lit) - 1, 1)
            norm = np.zeros_like(mean)
            norm[counts > 0] = ranks
            hue = 0.75 * norm  # red (young / slow) -> violet (old / fast)
            rgb = _hsv_to_rgb(hue, np.full_like(t, 0.85), t)
            return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        raise ValueError(f"unknown colour mode {mode!r}; choose palette, heat, age or speed")


COLOR_MODES = ("palette", "heat", "age", "speed")


def draw_attractor(coeffs, s: Spec, box: Box, palette: str = "ember", points: int = 3_000_000,
                   ss: int = 1, rotate: bool = False, gamma: float = 0.6, seeds: int = 8192,
                   b: Array | None = None, color_mode: str = "palette"
                   ) -> tuple[NDArray[np.uint8], View | None]:
    """Full-canvas image with the attractor fitted into `box` (black if it diverges).

    color_mode "palette" is the original density-through-a-palette look.
    "heat" colours density itself (black → red → yellow → white); "age" and
    "speed" colour each point by its iteration index or jump length, so the
    shape draws itself in rainbow over time, or fast stretches stand out.
    """
    if color_mode not in COLOR_MODES:
        raise ValueError(f"unknown colour mode {color_mode!r}; choose from {COLOR_MODES}")
    b = bounds(coeffs, rotate) if b is None else b
    if b is None:
        return np.zeros((s.height, s.width, 3), np.uint8), None
    view = fit_view(b, box, rotate)
    if color_mode == "palette":
        canvas = Canvas.for_spec(s, view, palette, ss=ss)
        canvas.fill(Orbits(coeffs, seeds=seeds), points)
        return canvas.shade(palette, gamma=gamma), view
    canvas = Canvas(s.width, s.height, view, ss=ss, weights=color_mode in ("age", "speed"))
    orbits = Orbits(coeffs, seeds=seeds)
    if color_mode in ("age", "speed"):
        canvas.fill_weighted(orbits, points, color_mode)
    else:
        canvas.fill(orbits, points)
    return canvas.shade_mode(color_mode, gamma=gamma), view


def draw_tile(coeffs, w: int, h: int, palette: str, points: int) -> NDArray[np.uint8]:
    """A small standalone render (for grids). Black if the map diverges."""
    b = bounds(coeffs)
    if b is None:
        return np.zeros((h, w, 3), np.uint8)
    view = fit_view(b, Box(0, 0, w, h), margin=0.06)
    canvas = Canvas(w, h, view, ss=2, directions=palette == "spectrum")
    canvas.fill(Orbits(coeffs, seeds=4096), points)
    return canvas.shade(palette)


def _blur(g: Array, passes: int) -> Array:
    """Separable [1, 2, 1] / 4 blur: softens sparse-sample speckle."""
    for _ in range(passes):
        p = np.pad(g, 1, mode="edge")
        g = 0.25 * p[:-2, 1:-1] + 0.5 * p[1:-1, 1:-1] + 0.25 * p[2:, 1:-1]
        p = np.pad(g, 1, mode="edge")
        g = 0.25 * p[1:-1, :-2] + 0.5 * p[1:-1, 1:-1] + 0.25 * p[1:-1, 2:]
    return g


_luts: dict[str, Array] = {}


def lut(palette: str, n: int = 1024) -> Array:
    if palette not in _luts:
        stops = PALETTES[palette]
        pos = np.linspace(0, 1, len(stops))
        t = np.linspace(0, 1, n)
        arr = np.asarray(stops, dtype=np.float64) / 255
        _luts[palette] = np.stack([np.interp(t, pos, arr[:, i]) for i in range(3)], axis=1)
    return _luts[palette]


_HEAT_STOPS = [(0, 0, 0), (40, 0, 0), (140, 10, 0), (220, 60, 0), (255, 140, 0),
               (255, 210, 60), (255, 245, 180), (255, 255, 255)]


def _heat_lut(n: int = 1024) -> Array:
    """Black → dark red → orange → yellow → white, for the heat-glow mode."""
    if "heat" not in _luts:
        pos = np.linspace(0, 1, len(_HEAT_STOPS))
        t = np.linspace(0, 1, n)
        arr = np.asarray(_HEAT_STOPS, dtype=np.float64) / 255
        _luts["heat"] = np.stack([np.interp(t, pos, arr[:, i]) for i in range(3)], axis=1)
    return _luts["heat"]


def palette_color(palette: str, t: float) -> tuple[int, int, int]:
    """A representative colour from a palette (for UI accents)."""
    if palette == "spectrum":
        return ACCENT
    r, g, b = lut(palette)[int(t * 1023)]
    return int(r * 255), int(g * 255), int(b * 255)


def _hsv_to_rgb(h: Array, s: Array, v: Array) -> Array:
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, r = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    choices = [(v, r, p), (q, v, p), (p, v, r), (p, q, v), (r, p, v), (v, p, q)]
    out = np.zeros(h.shape + (3,))
    for k, (a, b, c) in enumerate(choices):
        m = i == k
        out[m] = np.stack([a[m], b[m], c[m]], axis=1)
    return out


def dim(rgb: NDArray[np.uint8], factor: float) -> NDArray[np.uint8]:
    return (rgb.astype(np.float32) * factor).astype(np.uint8)


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

_font_cache: dict[tuple, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load(cands: list[tuple[str, int]], size: int):
    key = (tuple(cands), size)
    if key not in _font_cache:
        for path, index in cands:
            try:
                _font_cache[key] = ImageFont.truetype(path, size, index=index)
                break
            except OSError:
                continue
        else:
            _font_cache[key] = ImageFont.load_default(size=size)
    return _font_cache[key]


def mono(size: int):
    return _load(MONO_FONTS, size)


def sans(size: int, weight: str = "regular"):
    return _load(SANS_FONTS[weight], size)


def _dimc(color: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    return tuple(int(c * alpha) for c in color)  # type: ignore[return-value]


class Painter:
    """Text and simple graphics on top of a rendered frame."""

    def __init__(self, rgb: NDArray[np.uint8] | Image.Image):
        self.img = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb, "RGB")
        self.draw = ImageDraw.Draw(self.img)
        self.width = self.img.width

    def spaced(self, text: str, cy: float, size: int,
               colors: list[tuple[int, int, int]] | tuple[int, int, int] = TEXT,
               alpha: float = 1.0, tracking: float = 0.35, cx: float | None = None) -> None:
        """Letter-spaced monospace text centred at (cx, cy)."""
        f = mono(size)
        advance = f.getlength("M") * (1 + tracking)
        total = advance * (len(text) - 1) + f.getlength("M")
        x = (cx if cx is not None else self.width / 2) - total / 2
        for i, ch in enumerate(text):
            col = colors[i] if isinstance(colors, list) else colors
            self.draw.text((x + i * advance, cy), ch, font=f, fill=_dimc(col, alpha), anchor="lm")

    def text(self, text: str, cy: float, size: int, color=MUTED, alpha: float = 1.0,
             font: str = "mono", cx: float | None = None, anchor: str = "mm") -> None:
        f = mono(size) if font == "mono" else sans(size, "bold" if font == "bold" else "regular")
        self.draw.text((cx if cx is not None else self.width / 2, cy), text, font=f,
                       fill=_dimc(color, alpha), anchor=anchor)

    def headline(self, text: str, cy: float, size: int = 56, alpha: float = 1.0,
                 color=TEXT, max_width: int | None = None) -> None:
        """Bold sans headline, wrapped onto two lines if needed."""
        f = sans(size, "bold")
        max_width = max_width or int(self.width * 0.84)
        lines = _wrap(text, f, max_width)
        lh = size * 1.18
        y0 = cy - lh * (len(lines) - 1) / 2
        for i, line in enumerate(lines):
            self.draw.text((self.width / 2, y0 + i * lh), line, font=f,
                           fill=_dimc(color, alpha), anchor="mm")

    def paragraph(self, text: str, box: Box, size: int = 38, color=TEXT, font: str = "regular",
                  line_height: float = 1.4, align: str = "center") -> None:
        f = mono(size) if font == "mono" else sans(size, font)
        y = box.y0
        for para in text.split("\n"):
            for line in _wrap(para, f, box.w) if para else [""]:
                x = box.cx if align == "center" else box.x0
                self.draw.text((x, y), line, font=f, fill=color,
                               anchor="ma" if align == "center" else "la")
                y += size * line_height

    def code(self, code: str, s: Spec, highlight: set[int] | None = None, alpha: float = 1.0,
             y: float | None = None, size: int = 52) -> None:
        colors = [ACCENT if highlight and i in highlight else TEXT for i in range(len(code))]
        self.spaced(code, s.code_y if y is None else y, size, colors, alpha)

    def stats(self, line: str, s: Spec, alpha: float = 1.0, y: float | None = None) -> None:
        if line:
            self.text(line, s.stats_y if y is None else y, 28, MUTED, alpha)

    def glow_dot(self, x: float, y: float, color: tuple[int, int, int], r: float = 7.0,
                 strength: float = 1.0) -> None:
        """Soft glowing dot, blended additively so overlapping dots go white."""
        layer = Image.new("RGB", self.img.size)
        d = ImageDraw.Draw(layer)
        for rr, a in ((r * 3.2, 0.12), (r * 2.0, 0.25), (r * 1.2, 0.55), (r * 0.6, 1.0)):
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=_dimc(color, a * strength))
        self.img.paste(ImageChops.add(self.img, layer))
        self.draw = ImageDraw.Draw(self.img)

    def polyline(self, pts: list[tuple[float, float]], color, width: int = 3, alpha: float = 1.0
                 ) -> None:
        if len(pts) >= 2:
            self.draw.line(pts, fill=_dimc(color, alpha), width=width, joint="curve")


def _wrap(text: str, f, max_width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if f.getlength(trial) <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def stats_line(lyap: float | None, dim_: float | None) -> str:
    parts = []
    if lyap is not None:
        parts.append(f"L = {lyap:.3f} bits/iter")
    if dim_ is not None:
        parts.append(f"F = {dim_:.2f}")
    return "   ·   ".join(parts)


def save_jpeg(img: Image.Image, path: Path) -> None:
    img.convert("RGB").save(path, "JPEG", quality=95, subsampling=0, optimize=True)


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------

class VideoWriter:
    """Pipes RGB frames to ffmpeg (bundled by imageio-ffmpeg), muxing optional audio."""

    def __init__(self, path: Path, s: Spec, fps: int = 30, crf: int = 17,
                 audio: Path | None = None):
        import imageio_ffmpeg

        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{s.width}x{s.height}",
            "-r", str(fps), "-i", "-",
        ]
        if audio is not None:
            cmd += ["-i", str(audio)]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-r", str(fps)]
        if audio is not None:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-shortest"]
        cmd += ["-movflags", "+faststart", str(path)]
        self.size = (s.width, s.height)
        self.frames = 0
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: Image.Image | NDArray[np.uint8]) -> None:
        img = frame if isinstance(frame, Image.Image) else Image.fromarray(frame, "RGB")
        if img.size != self.size:
            raise ValueError(f"frame is {img.size}, video is {self.size}")
        assert self.proc.stdin is not None
        self.proc.stdin.write(img.convert("RGB").tobytes())
        self.frames += 1

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
