#!/usr/bin/env python
"""Regenerate every plate in tattoos/ — print-quality attractor line art.

    poetry run python tattoos/render_plates.py            # render all 18 plates
    poetry run python tattoos/render_plates.py --verify    # check plates against ATTRACTORS.md
    poetry run python tattoos/render_plates.py --only jesdoxqthqcp compare3

Why the plates don't come straight from the app: plotting one dot per orbit point
gives stair-stepped, grainy curves. Here each plate accumulates millions of points
on a supersampled grid and averages down, so hairlines are properly anti-aliased.
Pure anti-aliasing alone renders a sub-pixel-wide curve as pale grey, so a slight
blur plus gain (`INK_GAIN`) gives the strokes enough weight to print.

Deterministic: the map has a fixed initial condition and no randomness, so repeated
runs produce identical images.

Writes PNG directly via zlib — no Pillow, no ImageMagick. The only external
dependency is `sips` (macOS) for the one plate that has to read the reference
photograph; that plate is skipped with a warning elsewhere.

The prose in ATTRACTORS.md is maintained by hand; this script owns only the images.
Use --verify after editing either one to confirm they still agree.
"""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine import decode, iterate, lyapunov  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
REPO = OUT_DIR.parent
PHOTO = REPO / "BEACF398-7C17-4651-98CA-CE4A0F3C9753.JPG"
DOC = OUT_DIR / "ATTRACTORS.md"

# --- Render settings -------------------------------------------------------

INK_GAIN = 1.9       # stroke weight; ~3.0 clogs dense sheet bundles, ~1.0 is too pale
INK_GAMMA = 0.9      # <1 lifts the faint sheets without crushing the dense ones
SUB_ALPHA = 0.55     # opacity of a single subpixel hit
TRANSIENT = 3000

HERO = dict(long_side=2000, ss=2, npts=16_000_000)
GALLERY = dict(long_side=1200, ss=3, npts=8_000_000)
PANEL = dict(ss=3, npts=8_000_000)          # compare3 panels, stretched to frame
PANEL_W, PANEL_H = 780, 1130

# --- What to draw ----------------------------------------------------------

HEROES = [
    ("JESDOXQTHQCP", "jesdoxqthqcp"),
    ("NJQBQOCXVJES", "njqbqocxvjes"),
    ("FBJRLWVNCRNG", "fbjrlwvncrng"),
]

# One letter from JESDOXQTHQCP: (code, which coefficient, step, shape similarity)
VARIANTS = [
    ("JETDOXQTHQCP", 3, +0.1, 0.977),
    ("JESEOXQTHQCP", 4, +0.1, 0.971),
    ("JESCOXQTHQCP", 4, -0.1, 0.970),
    ("JERDOXQTHQCP", 3, -0.1, 0.964),
    ("JESDOWQTHQCP", 6, -0.1, 0.956),
    ("JESDOXQTHRCP", 10, +0.1, 0.939),
    ("JESDOXQTIQCP", 9, +0.1, 0.922),
    ("JESDOXPTHQCP", 7, -0.1, 0.915),
]

FRESH = [
    "PLBSNFORBBAD", "CMUGJJXYPGSG", "GPPJELTUCAIV",
    "GXXHLRVNAOEW", "HUOUYODEVAFC", "VTHQOHKWIDKB",
]

# Off-grid refinement against the reference photo. No letter code exists for these:
# they sit between grid points, which is the whole reason they fit the photo better.
# Found with a greyscale density objective gated on measure concentration -- see
# ATTRACTORS.md. Its nearest grid point diverges; the nearest working code is
# CLOSEST_CODE below.
OFFGRID = [-0.28796, -0.88347, 0.60494, -0.85577, 0.16573, 0.97558,
           0.33321, 0.72554, -0.50655, 0.50046, -1.08496, 0.31775]

# Best on-grid match to the photograph found so far: six letters from the chosen
# design, and only reachable via the off-grid basin (single-letter hill climbing
# from EJESDOXQTHQCP cannot get here).
CLOSEST_CODE = "JDSEOWPTHRBP"



# --- Rasteriser ------------------------------------------------------------

def orbit(coeffs: list[float], npts: int) -> tuple[np.ndarray, np.ndarray]:
    result = iterate(list(coeffs), num_steps=npts, transient=TRANSIENT)
    if result is None:
        raise ValueError("orbit diverges — nothing to plot")
    return result


def coverage(xs, ys, width, height, ss=2, stretch=False):
    """Ink coverage in [0,1] at width*height, from an ss*ss supersampled grid.

    Averaging subpixel alphas is what produces smooth edges; the int64 bincount is
    the peak allocation, so it is dropped as soon as the alphas exist.
    """
    aw, ah = width * ss, height * ss
    x = xs.astype(np.float64)
    y = -ys.astype(np.float64)                       # y increases upward
    rx, ry = max(np.ptp(x), 1e-12), max(np.ptp(y), 1e-12)
    if stretch:
        cx = (x - x.min()) / rx * (aw - 1)
        cy = (y - y.min()) / ry * (ah - 1)
    else:                                            # equal aspect, bbox-centred
        s = min((aw - 1) / rx, (ah - 1) / ry)
        cx = (x - (x.min() + x.max()) / 2) * s + aw / 2
        cy = (y - (y.min() + y.max()) / 2) * s + ah / 2
    ix = np.clip(cx.astype(np.int64), 0, aw - 1)
    iy = np.clip(cy.astype(np.int64), 0, ah - 1)

    counts = np.bincount(iy * aw + ix, minlength=aw * ah)
    cnt = np.minimum(counts, 400).astype(np.float32).reshape(ah, aw)
    del counts
    alpha = 1.0 - np.power(np.float32(1.0 - SUB_ALPHA), cnt)
    del cnt
    return alpha.reshape(height, ss, width, ss).mean(axis=(1, 3), dtype=np.float32)


def _blur3(a):
    """Separable [1 2 1]/4 blur — spreads a hairline to ~2px so it can carry ink."""
    p = np.pad(a, 1, mode="edge")
    h = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    return (h[:-2] + 2 * h[1:-1] + h[2:]) / 4


def to_gray(cov):
    """Coverage -> 8-bit grey, black ink on white."""
    a = np.clip(_blur3(cov) * INK_GAIN, 0, 1) ** INK_GAMMA
    return np.clip(255 * (1 - a), 0, 255).astype(np.uint8)


def plate(code_or_coeffs, cfg, stretch_wh=None) -> np.ndarray:
    """Render one attractor. Frame follows its own aspect unless stretch_wh is given."""
    coeffs = decode(code_or_coeffs) if isinstance(code_or_coeffs, str) else list(code_or_coeffs)
    xs, ys = orbit(coeffs, cfg["npts"])
    ss = cfg["ss"]
    if stretch_wh:
        width, height = stretch_wh
        pad = int(round(min(width, height) * 0.03))
        cov = coverage(xs, ys, width - 2 * pad, height - 2 * pad, ss=ss, stretch=True)
    else:
        aspect = max(np.ptp(xs), 1e-12) / max(np.ptp(ys), 1e-12)
        side = cfg["long_side"]
        if aspect >= 1:
            width, height = side, max(int(round(side / aspect)), 240)
        else:
            height, width = side, max(int(round(side * aspect)), 240)
        pad = int(round(side * 0.035))
        cov = coverage(xs, ys, width, height, ss=ss)
        width, height = width + 2 * pad, height + 2 * pad
    img = np.full((height, width), 255, np.uint8)
    ch, cw = cov.shape
    img[pad:pad + ch, pad:pad + cw] = to_gray(cov)
    return img


def write_png(path: Path, gray: np.ndarray) -> None:
    """8-bit greyscale PNG, no filtering, via zlib."""
    height, width = gray.shape
    raw = b"".join(b"\x00" + gray[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


# --- The one plate that needs the photograph -------------------------------

def _read_bmp_gray(path: Path) -> np.ndarray:
    b = path.read_bytes()
    off = struct.unpack_from("<I", b, 10)[0]
    width, height = struct.unpack_from("<ii", b, 18)
    bpp = struct.unpack_from("<H", b, 28)[0]
    nb = bpp // 8
    stride = ((width * nb + 3) // 4) * 4
    rows = abs(height)
    arr = np.frombuffer(b, np.uint8, count=stride * rows, offset=off).reshape(rows, stride)
    px = arr[:, :width * nb].reshape(rows, width, nb)[:, :, :3].astype(np.float64)
    if height > 0:
        px = px[::-1]
    return px[:, :, 2] * 0.299 + px[:, :, 1] * 0.587 + px[:, :, 0] * 0.114


def _photo_panel(width: int, height: int, pad: int = 24) -> np.ndarray | None:
    """Reference photo, cropped to the attractor and fitted to the panel.

    Needs `sips` to decode the JPEG. Returns None if that isn't possible.
    """
    if not PHOTO.exists():
        print(f"  ! {PHOTO.name} not found — skipping compare3.png")
        return None
    with tempfile.TemporaryDirectory() as tmp:
        bmp = Path(tmp) / "photo.bmp"
        try:
            subprocess.run(["sips", "-s", "format", "bmp", "-Z", "1400",
                            str(PHOTO), "--out", str(bmp)],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            print("  ! `sips` unavailable — skipping compare3.png")
            return None
        gray = _read_bmp_gray(bmp)

    ink = gray < 210
    rows = np.where(ink.any(axis=1))[0]
    # Keep the largest contiguous band of ink rows; this drops the phone's
    # home-indicator bar, which is a separate dark strip near the bottom.
    blocks, start, prev = [], rows[0], rows[0]
    for r in rows[1:]:
        if r > prev + 6:
            blocks.append((start, prev))
            start = r
        prev = r
    blocks.append((start, prev))
    r0, r1 = max(blocks, key=lambda t: t[1] - t[0])
    band = ink[r0:r1 + 1]
    cols = np.where(band.any(axis=0))[0]
    crop = gray[r0:r1 + 1, cols.min():cols.max() + 1]

    # Stretched to fill the inner box, exactly like the two rendered panels beside
    # it, so all three share one framing and the shapes can be compared directly.
    # Downsampled by block-minimum, which keeps thin dark lines from washing out.
    h, w = crop.shape
    ph, pw = height - 2 * pad, width - 2 * pad
    ri = (np.arange(h) * ph) // h
    ci = (np.arange(w) * pw) // w
    small = np.full((ph, pw), 255.0)
    np.minimum.at(small,
                  (ri[:, None].repeat(w, 1).ravel(), ci[None, :].repeat(h, 0).ravel()),
                  crop.ravel())
    panel = np.full((height, width), 255.0)
    panel[pad:pad + ph, pad:pad + pw] = small
    return panel.astype(np.uint8)


def build_compare3() -> np.ndarray | None:
    """Photo | on-grid EJESDOXQTHQCP | off-grid refinement, all stretched alike."""
    photo = _photo_panel(PANEL_W, PANEL_H)
    if photo is None:
        return None
    grid_panel = plate("JESDOXQTHQCP", PANEL, stretch_wh=(PANEL_W, PANEL_H))
    off_panel = plate(OFFGRID, PANEL, stretch_wh=(PANEL_W, PANEL_H))
    tri = np.full((PANEL_H, PANEL_W * 3 + 24), 255, np.uint8)
    tri[:, :PANEL_W] = photo
    tri[:, PANEL_W + 12:2 * PANEL_W + 12] = grid_panel
    tri[:, 2 * PANEL_W + 24:] = off_panel
    tri[:, PANEL_W + 5:PANEL_W + 7] = 165           # divider rules
    tri[:, 2 * PANEL_W + 17:2 * PANEL_W + 19] = 165
    return tri


# --- Drivers ---------------------------------------------------------------

def all_jobs() -> dict[str, callable]:
    jobs: dict[str, callable] = {}
    for code, name in HEROES:
        jobs[name] = lambda c=code: plate(c, HERO)
    for code, _pos, _delta, _sim in VARIANTS:
        jobs[f"var-E{code}"] = lambda c=code: plate(c, GALLERY)
    for code in FRESH:
        jobs[f"alt-E{code}"] = lambda c=code: plate(c, GALLERY)
    jobs["closest-match"] = lambda: plate(CLOSEST_CODE, HERO)
    jobs["compare3"] = build_compare3
    return jobs


def render(only: list[str] | None) -> None:
    jobs = all_jobs()
    if only:
        unknown = [n for n in only if n not in jobs]
        if unknown:
            sys.exit(f"unknown plate(s): {', '.join(unknown)}\n"
                     f"available: {', '.join(sorted(jobs))}")
        jobs = {k: v for k, v in jobs.items() if k in only}

    print(f"rendering {len(jobs)} plate(s) into {OUT_DIR}/")
    for name, build in jobs.items():
        img = build()
        if img is None:
            continue
        path = OUT_DIR / f"{name}.png"
        write_png(path, img)
        print(f"  {name+'.png':28} {img.shape[1]:>5} x {img.shape[0]:<5} "
              f"{path.stat().st_size/1e6:5.2f} MB")


def verify() -> int:
    """Cross-check ATTRACTORS.md against the codes, the engine and the files."""
    if not DOC.exists():
        print(f"{DOC.name} not found")
        return 1
    md = DOC.read_text()
    problems: list[str] = []

    linked = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
    on_disk = {p.name for p in OUT_DIR.glob("*.png")}
    for img in linked:
        if img not in on_disk:
            problems.append(f"linked but missing: {img}")
    for orphan in sorted(on_disk - set(linked)):
        problems.append(f"on disk but unlinked: {orphan}")

    tables = re.findall(
        r"\| 13-letter code \| `E([A-Y]{12})` \|\s*\n\| 12-letter code \| `([A-Y]{12})` \|\s*\n"
        r"\| `a1…a6` \| `([^`]+)` \|\s*\n\| `a7…a12` \| `([^`]+)` \|", md)
    for c13, c12, lo, hi in tables:
        if c13 != c12:
            problems.append(f"{c13}: 13- and 12-letter codes disagree")
            continue
        listed = [float(v) for v in lo.split()] + [float(v) for v in hi.split()]
        if len(listed) != 12 or not np.allclose(listed, decode(c13), atol=1e-9):
            problems.append(f"{c13}: coefficient table does not match the code")

    for code in sorted(set(re.findall(r"`E([A-Y]{12})`", md))):
        exponent = lyapunov(decode(code), num_steps=20000)
        if exponent is None or exponent <= 0.005:
            problems.append(f"{code}: not a chaotic attractor (L={exponent})")

    # The off-grid block in the note must be the vector compare3.png was drawn from,
    # otherwise the published numbers and the picture drift apart.
    # The note states these numbers in more than one place (next to the figure they
    # describe, and where they are introduced). Check every copy, so they cannot drift.
    blocks = re.findall(r"```\n(-?\d\.\d{4,6}(?:\s+-?\d\.\d{4,6}){5}\n\s*-?\d\.\d{4,6}"
                        r"(?:\s+-?\d\.\d{4,6}){5})\n```", md)
    rows = re.findall(r"\| `a1…a6` \| `(-?\d\.\d{4,6}(?:\s+-?\d\.\d{4,6}){5})` \|\s*\n"
                      r"\| `a7…a12` \| `\s*(-?\d\.\d{4,6}(?:\s+-?\d\.\d{4,6}){5})` \|", md)
    copies = [b.split() for b in blocks] + [(lo + " " + hi).split() for lo, hi in rows]
    if not copies:
        problems.append("off-grid coefficient block not found in the note")
    for i, listed in enumerate(copies):
        vals = [float(v) for v in listed]
        if len(vals) != 12 or not np.allclose(vals, OFFGRID, atol=1e-9):
            problems.append(f"off-grid copy #{i+1} in the note {vals} "
                            f"does not match OFFGRID in this script")

    print(f"{len(linked)} images linked, {len(on_disk)} on disk, "
          f"{len(tables)} coefficient tables checked")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("all plates, codes and coefficient tables agree")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true",
                    help="check ATTRACTORS.md against the codes and image files")
    ap.add_argument("--only", nargs="+", metavar="NAME",
                    help="render just these plates (filename without .png)")
    args = ap.parse_args()
    if args.verify:
        sys.exit(verify())
    render(args.only)


if __name__ == "__main__":
    main()
