"""Content producers: every post, reel, carousel and print, behind one interface.

Each producer writes a self-contained folder under content/out/:

    <kind>-<slug>/
        media files      (.jpg slides/posts, .mp4 reels, .png prints)
        caption.txt      draft caption with hashtags
        meta.json        codes, L, F, format, files, validation result

and returns a `Product` describing it. The folder is validated against the
Instagram specs in `content.formats` before returning (`problems` is empty
when everything checks out).

Producers never print: progress goes to the optional `log` callback, so the
MCP server can keep stdout clean for its protocol.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image

from app import engine
from content import audio as A
from content import formats as FM
from content import lorenz as LZ
from content import maps as M
from content import render as R
from content import search as S
from content.formats import Box, Spec

OUT = Path(__file__).parent / "out"
FPS = FM.REEL_FPS
Log = Callable[[str], None]

HASHTAGS = "#strangeattractor #chaostheory #generativeart #mathart #dynamicalsystems #fractal"
EXPLAINER = (
    "Two equations, twelve numbers, iterated millions of times. Each letter is one "
    "of the twelve numbers (A = -1.2 ... M = 0 ... Y = +1.2), so the code is the whole "
    "recipe: type it into the generator and you get exactly this shape back."
)
QUALITY = {"draft": 0.2, "final": 1.0}
PALETTES = list(R.PALETTES)


def _quiet(_: str) -> None:
    pass


@dataclass
class Product:
    kind: str
    media: str  # "image", "carousel", "reel", "batch", "print"
    format: str | None
    folder: str
    files: list[str]
    caption: str
    meta: dict
    problems: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def clean(code: str) -> str:
    """Normalise a code: upper-case, strip Sprott's 'E' prefix, validate."""
    code = code.strip().upper()
    if len(code) == 13 and code[0] == "E":
        code = code[1:]
    engine.decode(code)
    return code


def _scale(quality: str) -> float:
    if quality not in QUALITY:
        raise ValueError(f"quality must be one of {list(QUALITY)}")
    return QUALITY[quality]


def _check(palette: str) -> None:
    if palette not in R.PALETTES:
        raise ValueError(f"unknown palette {palette!r}; choose from {', '.join(R.PALETTES)}")


def _folder(kind: str, slug: str) -> Path:
    folder = OUT / f"{kind}-{slug}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def _finish(folder: Path, kind: str, media: str, fmt: str | None, files: list[str],
            caption: str, meta: dict) -> Product:
    caption = caption.strip() + "\n"
    (folder / "caption.txt").write_text(caption)
    meta = _jsonable({"kind": kind, "media": media, "format": fmt, "files": files, **meta})
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    problems = FM.validate_product(folder)
    meta["validation"] = problems or "ok"
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return Product(kind, media, fmt, str(folder), files, caption, meta, problems)


def _info(code: str) -> dict:
    fate, lyap, dim = S.classify(code)
    return {"code": code, "fate": fate, "lyapunov": lyap, "dimension": dim,
            "coefficients": engine.decode(code)}


def _stats(info: dict) -> str:
    return R.stats_line(info["lyapunov"], info["dimension"]) if info["fate"] == "strange" else ""


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def transit_fade(t: float, edge: float = 0.3) -> tuple[float, float]:
    """(alpha of the 'from' label, alpha of the 'to' label) at transit fraction t.

    The old label fades out over the first `edge` of the transit and the new one
    fades in over the last `edge`, with nothing shown in between. With eased
    motion, t = 0.7 is already ~80% of the way to the new shape.
    """
    return (min(1.0, max(0.0, 1 - t / edge)),
            min(1.0, max(0.0, (t - (1 - edge)) / edge)))


def _smooth_rows(rows: np.ndarray, window: int, loop: bool) -> np.ndarray:
    """Moving average along axis 0 (circular if the video loops)."""
    if window <= 1 or len(rows) < window:
        return rows
    h = window // 2
    padded = (np.concatenate([rows[-h:], rows, rows[:h]]) if loop
              else np.concatenate([np.repeat(rows[:1], h, 0), rows, np.repeat(rows[-1:], h, 0)]))
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, j], kernel, "valid") for j in range(rows.shape[1])], 1)


def _framing(coeff_list: list[np.ndarray], rotate: bool, loop: bool
             ) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """Per-frame bounds smoothed so the camera glides; plus raw unrotated bounds
    (for the sonification, which works in the map's own coordinates)."""
    raw, plain, last = [], [], None
    cache: dict[bytes, tuple] = {}
    for c in coeff_list:
        key = np.asarray(c).tobytes()
        if key not in cache:
            b = R.bounds(c, rotate)
            cache[key] = (b, R.bounds(c) if rotate else b)
        b, bp = cache[key]
        last = b if b is not None else last
        raw.append(last)
        plain.append(bp)
    first = next((b for b in raw if b is not None), np.array([-1, 1, -1, 1.0]))
    raw = [b if b is not None else first for b in raw]
    return _smooth_rows(np.array(raw), max(1, FPS // 2) | 1, loop), plain


def _write_reel(folder: Path, name: str, frames: Iterator[Image.Image], n_frames: int,
                notes: list[A.Note], log: Log, drone: bool = True, rich_audio: bool = False) -> str:
    s = FM.spec("reel")
    seconds = n_frames / FPS
    wav = folder / "_audio.wav"
    A.write_wav(A.synth(notes, seconds, drone=drone, rich=rich_audio), wav)
    path = folder / f"{name}.mp4"
    writer = R.VideoWriter(path, s, fps=FPS, audio=wav)
    t0 = time.time()
    try:
        for i, frame in enumerate(frames):
            writer.write(frame)
            if i % FPS == 0:
                log(f"  frame {i}/{n_frames}  ({time.time() - t0:.0f}s)")
    finally:
        writer.close()
        wav.unlink(missing_ok=True)
    return path.name


def equations(coeffs: list[float]) -> tuple[str, str]:
    """Human-readable map, e.g. 'new x = −0.3 − 0.8x + 0.6x² ...'."""
    terms = ["", "x", "x²", "xy", "y", "y²"]

    def side(cs):
        parts = [("−" if v < 0 else "+", f"{abs(v):.1f}{t}") for v, t in zip(cs, terms) if abs(v) > 1e-9]
        if not parts:
            return "0"
        out = ("−" if parts[0][0] == "−" else "") + parts[0][1]
        return out + "".join(f" {sgn} {p}" for sgn, p in parts[1:])

    return f"new x = {side(coeffs[:6])}", f"new y = {side(coeffs[6:])}"


def _split_eq(eq: str) -> list[str]:
    """Break 'new x = a + b + c + d ...' after the third term, aligned under '='."""
    head, rhs = eq.split(" = ")
    tokens = rhs.split(" ")
    # tokens alternate term, sign, term, ...; cut before the sign of term 4
    cut = 5 if len(tokens) > 7 else len(tokens)
    first = f"{head} = {' '.join(tokens[:cut])}"
    rest = " ".join(tokens[cut:])
    return [first, " " * (len(head) + 3) + rest] if rest else [first]


def describe(code: str) -> dict:
    """Everything about a code, without rendering."""
    code = clean(code)
    info = _info(code)
    info["equations"] = equations(info["coefficients"])
    info["beauty"] = (S.beauty(info["lyapunov"], info["dimension"])
                      if info["fate"] == "strange" else None)
    return _jsonable(info)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def still(code: str, format: str = "post", palette: str = "ember", rotate: bool = False,
          bare: bool = False, headline: str | None = None, quality: str = "final",
          color_mode: str = "palette", log: Log = _quiet) -> Product:
    """One high-quality image of a code, with its code and L/F underneath."""
    code, s, q = clean(code), FM.spec(format), _scale(quality)
    _check(palette)
    if color_mode not in R.COLOR_MODES:
        raise ValueError(f"unknown colour mode {color_mode!r}; choose from {R.COLOR_MODES}")
    if s.kind != "image":
        raise ValueError("still needs an image format (post, portrait, square)")
    info = _info(code)
    rgb, _ = R.draw_attractor(info["coefficients"], s, s.art_box(headline=bool(headline)),
                              palette, points=int(16e6 * q), ss=2, rotate=rotate, seeds=16384,
                              color_mode=color_mode)
    p = R.Painter(rgb)
    if not bare:
        if headline:
            p.headline(headline, s.head_y)
        p.code(code, s)
        p.stats(_stats(info), s)
    folder = _folder("still", f"{code}-{format}-{palette}"
                     + (f"-{color_mode}" if color_mode != "palette" else ""))
    R.save_jpeg(p.img, folder / "image.jpg")
    caption = f"{code}\n\n{EXPLAINER}\n\n{_stats(info)}\n\n{HASHTAGS}"
    return _finish(folder, "still", "image", format, ["image.jpg"], caption,
                   {**info, "palette": palette, "color_mode": color_mode})


def name_post(name: str, format: str = "post", palette: str = "ice", rotate: bool = False,
              quality: str = "final", log: Log = _quiet) -> Product:
    """A name spelled on the A-Y alphabet, moved to its nearest strange attractor."""
    s, q = FM.spec(format), _scale(quality)
    _check(palette)
    raw = S.name_to_code(name)
    code, lyap, dim = S.nearest_strange(raw)
    changed = {i for i in range(12) if code[i] != raw[i]}
    log(f"{name}: {raw} -> {code} ({len(changed)} changed)")
    rgb, _ = R.draw_attractor(engine.decode(code), s, s.art_box(), palette,
                              points=int(16e6 * q), ss=2, rotate=rotate, seeds=16384)
    p = R.Painter(rgb)
    p.spaced(name.upper(), s.code_y - 70, 58, R.TEXT, tracking=0.25)
    p.code(code, s, highlight=changed, size=40, y=s.code_y)
    p.stats(R.stats_line(lyap, dim), s, y=s.stats_y + 5)
    slug = "".join(ch for ch in name.lower() if ch.isalnum())
    folder = _folder("name", f"{slug}-{format}")
    R.save_jpeg(p.img, folder / "image.jpg")
    if changed:
        swaps = ", ".join(f"{raw[i]}→{code[i]}" for i in sorted(changed))
        how = (f"{name.upper()} spells {raw}, which {S.fate(raw)}. Changing {len(changed)} "
               f"letter{'s' if len(changed) > 1 else ''} ({swaps}, in orange) gives the "
               f"nearest strange attractor.")
    else:
        how = f"{name.upper()} spells {raw}, and it is already a strange attractor."
    caption = (f"{name} as a strange attractor: {code}\n\n{how}\n\n{EXPLAINER}\n\n"
               f"Comment your name and I'll make yours.\n\n{HASHTAGS}")
    return _finish(folder, "name", "image", format, ["image.jpg"], caption,
                   {"name": name, "spelled": raw, "code": code, "changed": sorted(changed),
                    "lyapunov": lyap, "dimension": dim, "palette": palette})


def poster(code: str, width_in: float = 16, height_in: float = 20, dpi: int = 300,
           palette: str = "ember", with_code: bool = True, rotate: bool = False,
           quality: str = "final", log: Log = _quiet) -> Product:
    """Print-resolution PNG (default 16x20 in at 300 dpi = 4800x6000 px)."""
    code, q = clean(code), _scale(quality)
    _check(palette)
    W, H = int(round(width_in * dpi)), int(round(height_in * dpi))
    if W * H > 60e6:
        raise ValueError(f"{W}x{H} is over 60 MP; lower the dpi or size")
    info = _info(code)
    c = info["coefficients"]
    b = R.bounds(c, rotate)
    if b is None:
        raise ValueError(f"{code} diverges: nothing to print")
    m = int(min(W, H) * 0.08)
    box = Box(m, m, W - m, H - m - (int(H * 0.04) if with_code else 0))
    canvas = R.Canvas(W, H, R.fit_view(b, box, rotate), ss=1, directions=palette == "spectrum")
    orbits = R.Orbits(c, seeds=65536)
    total = int(4 * W * H * q)
    log(f"poster {W}x{H}: {total / 1e6:.0f}M points")
    done = 0
    while done < total:
        n = min(20_000_000, total - done)
        canvas.fill(orbits, n)
        done += n
        log(f"  {done / total:.0%}")
    rgb = canvas.shade(palette, blur=max(1, dpi // 150))
    p = R.Painter(rgb)
    if with_code:
        p.spaced(code, H - m - int(H * 0.015), max(12, int(H * 0.011)), R.MUTED, tracking=0.5)
    folder = _folder("poster", f"{code}-{W}x{H}-{palette}")
    p.img.save(folder / "poster.png", dpi=(dpi, dpi))
    caption = f"{code} — print, {width_in:g}x{height_in:g} in at {dpi} dpi\n\n{EXPLAINER}"
    return _finish(folder, "poster", "print", None, ["poster.png"], caption,
                   {**info, "pixels": [W, H], "dpi": dpi, "inches": [width_in, height_in],
                    "palette": palette})


# ---------------------------------------------------------------------------
# Reels
# ---------------------------------------------------------------------------

@dataclass
class Key:
    code: str
    hold: float  # seconds held on this keyframe
    label: str | None = None
    waypoint: bool = False  # passed through without stopping or naming
    particles_out: bool = False  # leave this key by flying its points, not morphing the map


def _morph_reel(kind: str, slug: str, keys: list[Key], move: float, loop: bool, palette: str,
                rotate: bool, q: float, headline: str | None, caption: str, extra: dict,
                log: Log, rich_audio: bool = False, color_mode: str = "palette") -> Product:
    s = FM.spec("reel")
    stats = {k.code: _info(k.code) for k in keys}
    # Anchors are the named keyframes; waypoints between two anchors form one
    # transit, eased as a whole so the motion never pauses at a waypoint.
    anchors = [i for i, k in enumerate(keys) if not k.waypoint]
    # Frame = (coefficients, from key, to key, transit fraction). Coefficients are
    # None for particle transitions, which interpolate point clouds instead.
    frames: list[tuple[np.ndarray | None, Key, Key, float]] = []
    for n_a, i in enumerate(anchors):
        a = keys[i]
        frames += [(np.asarray(engine.decode(a.code)), a, a, 0.0)] * round(a.hold * FPS)
        if n_a + 1 < len(anchors):
            j = anchors[n_a + 1]
            route = keys[i:j + 1]
        elif loop:
            route = keys[i:] + [keys[anchors[0]]]
        else:
            break
        b = route[-1]
        if a.particles_out:
            n = round(move * FPS)
            frames += [(None, a, b, (f + 1) / (n + 1)) for f in range(n)]
            continue
        poly = [np.asarray(engine.decode(k.code)) for k in route]
        seg = np.array([np.abs(q - p).sum() for p, q in zip(poly, poly[1:])])
        cum = np.concatenate([[0.0], np.cumsum(seg)]) / max(seg.sum(), 1e-12)
        # Long routes (unrelated codes) get more time, up to 2.5x `move`.
        n = round(move * FPS * min(2.5, max(1.0, seg.sum() / 4.0)))
        for f in range(n):
            t = (f + 1) / (n + 1)
            u = _ease(t)
            k = min(int(np.searchsorted(cum, u, side="right")) - 1, len(seg) - 1)
            local = (u - cum[k]) / max(cum[k + 1] - cum[k], 1e-12)
            frames.append((S.lerp(poly[k], poly[k + 1], local), a, b, t))
    if not loop:
        last = keys[-1]
        frames += [(np.asarray(engine.decode(last.code)), last, last, 0.0)] * round(max(last.hold, 1) * FPS)
    log(f"{len(frames)} frames ({len(frames) / FPS:.1f}s): framing ...")
    # Framing runs over each stretch of map frames separately, so smoothing
    # never blends across a particle transition.
    smooth: list[np.ndarray | None] = [None] * len(frames)
    plain: list[np.ndarray | None] = [None] * len(frames)
    i = 0
    while i < len(frames):
        if frames[i][0] is None:
            i += 1
            continue
        j = i
        while j < len(frames) and frames[j][0] is not None:
            j += 1
        whole = i == 0 and j == len(frames)
        sm, pl = _framing([f[0] for f in frames[i:j]], rotate, loop and whole)
        smooth[i:j], plain[i:j] = list(sm), pl
        i = j
    # Sonify particle frames with whichever shape they're closer to.
    audio_c, audio_b = [], []
    for (c, a, b, t), pb in zip(frames, plain):
        if c is None:
            k = a if t < 0.5 else b
            c = np.asarray(engine.decode(k.code))
            pb = R.bounds(c)
        audio_c.append(c)
        audio_b.append(pb)
    notes = A.orbit_notes(audio_c, audio_b, FPS, rate=5.0)
    box = s.art_box(headline=bool(headline))
    points = int(3e6 * q)
    clouds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def cloud(code: str) -> tuple[np.ndarray, np.ndarray]:
        """`points` pixel positions on the attractor, ordered by angle about its centre."""
        if code not in clouds:
            c = engine.decode(code)
            view = R.fit_view(R.bounds(c, rotate), box, rotate)
            o = R.Orbits(c, seeds=8192)
            xs, ys = o.advance(max(1, points // max(o.x.size, 1)))
            ok = np.isfinite(xs)
            u, v = view.to_px(xs[ok], ys[ok])
            order = np.argsort(np.arctan2(v - v.mean(), u - u.mean()), kind="stable")
            clouds[code] = (u[order], v[order])
        return clouds[code]

    def particles(a: Key, b: Key, t: float) -> np.ndarray:
        ua, va = cloud(a.code)
        ub, vb = cloud(b.code)
        n = min(ua.size, ub.size)
        ia = np.linspace(0, ua.size - 1, n).astype(int)
        ib = np.linspace(0, ub.size - 1, n).astype(int)
        e = _ease(t)
        u = (1 - e) * ua[ia] + e * ub[ib]
        v = (1 - e) * va[ia] + e * vb[ib]
        # A gentle swirl about the canvas centre while the points are in flight.
        ang = 0.6 * math.sin(math.pi * e)
        cx, cy = box.cx, box.cy
        u, v = (cx + (u - cx) * math.cos(ang) - (v - cy) * math.sin(ang),
                cy + (u - cx) * math.sin(ang) + (v - cy) * math.cos(ang))
        canvas = R.Canvas.for_spec(s, R.View(0, 0, 1, 0, 0), "ember" if palette == "spectrum" else palette)
        canvas.add(u, -v)
        return canvas.shade("ember" if palette == "spectrum" else palette)

    def gen():
        for (c, a, b, t), bb in zip(frames, smooth):
            if c is None:
                rgb = particles(a, b, t)
            else:
                rgb, _ = R.draw_attractor(c, s, box, palette, points, rotate=rotate, b=bb,
                                          color_mode=color_mode)
            p = R.Painter(rgb)
            if headline:
                p.headline(headline, s.head_y)
            fade = (1.0, 0.0) if a is b else transit_fade(t)
            if a is b:
                p.code(a.code, s)
                p.stats(_stats(stats[a.code]), s)
            elif c is None:
                # Particles in flight belong to neither code: let the old one fade
                # out and the new one fade in only once its shape has mostly formed.
                for k, alpha in zip((a, b), fade):
                    if alpha > 0:
                        p.code(k.code, s, alpha=0.45 * alpha)
            else:
                # Between keyframes the coefficients are off-grid; show the nearest
                # code dimmed, so the letters tick over as the shape changes.
                p.code(engine.nearest_code(list(c)), s, alpha=0.45)
            for k, alpha in zip((a, b), fade):
                if k.label and alpha > 0:
                    p.spaced(k.label.upper(), s.code_y - 95, 60, R.TEXT, alpha, tracking=0.25)
            yield p.img

    folder = _folder(kind, slug)
    name = _write_reel(folder, "reel", gen(), len(frames), notes, log,
                        rich_audio=rich_audio)
    return _finish(folder, kind, "reel", "reel", [name], caption,
                   {"keyframes": [asdict(k) for k in keys], "seconds": len(frames) / FPS,
                    "palette": palette, "stats": {c: {"lyapunov": i["lyapunov"], "dimension": i["dimension"]}
                                                  for c, i in stats.items()}, **extra})


def morph(codes: list[str], auto: int = 0, seed: int = 0, hold: float = 1.2, move: float = 3.0,
          loop: bool = True, palette: str = "ember", rotate: bool = False,
          allow_windows: bool = False, quality: str = "final", log: Log = _quiet,
          rich_audio: bool = False, color_mode: str = "palette") -> Product:
    """Reel morphing between attractors (or an auto-built chain from codes[0])."""
    _check(palette)
    q = _scale(quality)
    codes = [clean(c) for c in codes]
    if auto:
        log(f"building a {auto}-attractor chain from {codes[0]} ...")
        codes = S.auto_chain(codes[0], auto, np.random.default_rng(seed), loop=loop,
                             chaotic=not allow_windows)
    if len(codes) < 2:
        raise ValueError("need two or more codes, or auto >= 2")
    warnings = [f"{a} -> {b} passes through divergent maps"
                for a, b in zip(codes, codes[1:] + ([codes[0]] if loop else []))
                if not S.path_ok(a, b)]
    for w in warnings:
        log("warning: " + w)
    keys = [Key(c, hold) for c in codes]
    caption = (" → ".join(codes) + f"\n\n{EXPLAINER}\n\nBetween the named shapes the numbers "
               f"slide smoothly off the grid, so you're watching one equation bend into "
               f"another. The sound is the orbit itself: each note is one point.\n\n{HASHTAGS}")
    slug = f"{codes[0]}-{len(codes)}-{palette}"
    if rich_audio:
        slug += "-rich"  # the A/B pair must land in different folders
    if color_mode != "palette":
        slug += f"-{color_mode}"
    return _morph_reel("morph", slug, keys, move, loop, palette,
                       rotate, q, None, caption,
                       {"codes": codes, "warnings": warnings, "rich_audio": rich_audio,
                        "color_mode": color_mode}, log,
                       rich_audio=rich_audio, color_mode=color_mode)


def duet(name_a: str, name_b: str, palette: str = "ember", seed: int = 0, hold: float = 1.6,
         move: float = 4.0, quality: str = "final", log: Log = _quiet,
         rich_audio: bool = False) -> Product:
    """Reel morphing between two people's name-attractors and back."""
    _check(palette)
    q = _scale(quality)
    a, la, fa = S.nearest_strange(S.name_to_code(name_a))
    b, lb, fb = S.nearest_strange(S.name_to_code(name_b))
    if a == b:
        raise ValueError(f"{name_a} and {name_b} map to the same attractor {a}")
    rng = np.random.default_rng(seed)
    log(f"{name_a} = {a}, {name_b} = {b}; finding a safe path ...")
    try:
        there = S.bridge(a, b, rng)
        transition = "equations"
        log(f"path: {a} -> {' -> '.join(there) or '(direct)'} -> {b}")
    except RuntimeError:
        # Some codes sit on chaotic islands no lattice walk reaches; fly the
        # points across instead of pretending the equations connect.
        there, transition = [], "particles"
        log("no chaotic path between them; using a particle transition")
    back = there[::-1]
    fly = transition == "particles"
    keys = ([Key(a, hold, name_a, particles_out=fly)] + [Key(w, 0, waypoint=True) for w in there]
            + [Key(b, hold, name_b, particles_out=fly)] + [Key(w, 0, waypoint=True) for w in back])
    headline = f"{name_a.upper()} × {name_b.upper()}"
    how = ("then morphed into the other by sliding the twelve numbers"
           if not fly else "then its points fly across to form the other")
    caption = (f"{name_a} × {name_b}\n\n{name_a}: {a}\n{name_b}: {b}\n\nEach name, spelled on "
               f"the A-Y alphabet and nudged to the nearest strange attractor, {how}.\n\n"
               f"{EXPLAINER}\n\nTag someone and comment both names.\n\n{HASHTAGS}")
    slug = "".join(ch for ch in f"{name_a}-{name_b}".lower() if ch.isalnum() or ch == "-")
    return _morph_reel("duet", slug, keys, move, True, palette, False, q, headline, caption,
                       {"names": [name_a, name_b], "codes": [a, b], "waypoints": there + back,
                        "transition": transition}, log, rich_audio=rich_audio)


def butterfly(code: str, palette: str = "ember", quality: str = "final", log: Log = _quiet,
            rich_audio: bool = False) -> Product:
    """Reel: two points 0.000001 apart, followed until they part ways."""
    _check(palette)
    code, s, q = clean(code), FM.spec("reel"), _scale(quality)
    info = _info(code)
    if info["fate"] != "strange":
        raise ValueError(f"{code} is not a strange attractor ({info['fate']}): nothing to diverge")
    c = info["coefficients"]
    a = np.asarray(c)
    box = s.art_box(headline=True, panel=True)
    b0 = R.bounds(c)
    bg, view = R.draw_attractor(c, s, box, palette, int(4e6 * q), b=b0)
    bg = R.dim(bg, 0.30)
    diag = math.hypot(b0[1] - b0[0], b0[3] - b0[2])

    xs, ys = R.orbit(c, 1, transient=1000)
    pa, pb = [(xs[0], ys[0])], [(xs[0] + 1e-6, ys[0])]
    split = None
    for k in range(600):
        xa, ya = R.quad(a, np.float64(pa[-1][0]), np.float64(pa[-1][1]))
        xb, yb = R.quad(a, np.float64(pb[-1][0]), np.float64(pb[-1][1]))
        pa.append((float(xa), float(ya)))
        pb.append((float(xb), float(yb)))
        d = math.hypot(xa - xb, ya - yb)
        if split is None and d > 0.3 * diag:
            split = k + 1
        if split is not None and k + 1 >= split + 14:
            break
    steps = len(pa) - 1
    dist = [math.hypot(p[0] - r[0], p[1] - r[1]) for p, r in zip(pa, pb)]
    dts = [max(0.14, 0.55 * 0.93**k) for k in range(steps)]
    intro, outro = 1.8, 3.0
    starts = np.concatenate([[0.0], np.cumsum(dts)]) + intro
    total = starts[-1] + outro
    n_frames = int(round(total * FPS))
    log(f"{steps} steps to split ({split}), {total:.1f}s")

    px_a = [view.to_px(x, y) for x, y in pa]
    px_b = [view.to_px(x, y) for x, y in pb]
    panel = s.panel_box()
    spark = Box(panel.x0, panel.y0 + 10, panel.x0 + int(panel.w * 0.55), panel.y1 - 10)
    lo_d, hi_d = -6.3, math.log10(diag) + 0.2

    def spark_pt(j):
        x = spark.x0 + spark.w * j / steps
        v = (math.log10(max(dist[j], 1e-7)) - lo_d) / (hi_d - lo_d)
        return x, spark.y1 - spark.h * min(max(v, 0), 1)

    def state(t):
        """(landed step, glide fraction 0..1) at time t."""
        if t < intro:
            return 0, 0.0
        k = int(np.searchsorted(starts, t, side="right")) - 1
        if k >= steps:
            return steps, 0.0
        return k, min((t - starts[k]) / dts[k] / 0.6, 1.0)

    notes = [A.Note(0.3, 0.5, 0.0, 0.18, 1.6, "bell")]
    for k in range(steps):
        tland = starts[k] + 0.6 * dts[k]
        for (x, y), pan in ((pa[k + 1], -0.75), (pb[k + 1], 0.75)):
            u = (x - b0[0]) / (b0[1] - b0[0])
            notes.append(A.Note(tland, float(u), pan, 0.16))

    def gen():
        for f in range(n_frames):
            t = f / FPS
            k, phi = state(t)
            e = _ease(phi)
            p = R.Painter(bg.copy())
            landed = k + 1 if phi >= 1 else k
            for pts, col in ((px_a, R.CYAN), (px_b, R.MAGENTA)):
                if k < steps:
                    cur = (pts[k][0] + (pts[k + 1][0] - pts[k][0]) * e,
                           pts[k][1] + (pts[k + 1][1] - pts[k][1]) * e)
                else:
                    cur = pts[steps]
                trail = pts[max(0, k - 3): k + 1] + [cur]
                for i in range(len(trail) - 1):
                    p.polyline([trail[i], trail[i + 1]], col, width=3,
                               alpha=0.18 + 0.5 * (i + 1) / len(trail))
                p.glow_dot(cur[0], cur[1], col, r=9)
            d = dist[min(landed, steps)]
            p.headline("Two points, 0.000001 apart" if d < 0.05 * diag
                       else "Same equations. Different futures.", s.head_y)
            pts_s = [spark_pt(j) for j in range(min(landed, steps) + 1)]
            p.polyline([(spark.x0, spark.y1), (spark.x1, spark.y1)], R.MUTED, 1, 0.5)
            p.polyline(pts_s, R.ACCENT, 3)
            p.text("distance (log scale)", spark.y0 - 2, 20, R.MUTED, cx=spark.cx)
            rx = panel.x0 + panel.w * 0.78
            p.text(f"step {min(landed, steps)}", panel.y0 + 25, 30, R.TEXT, cx=rx)
            p.text(f"apart {d:.6f}" if d < 1 else f"apart {d:.2f}", panel.y0 + 70, 30,
                   R.ACCENT if d > 0.05 * diag else R.TEXT, cx=rx)
            p.code(code, s)
            p.stats(_stats(info), s)
            yield p.img

    folder = _folder("butterfly", f"{code}-{palette}")
    name = _write_reel(folder, "reel", gen(), n_frames, notes, log,
                        rich_audio=rich_audio)
    caption = (f"Two starting points, 0.000001 apart, on the same strange attractor ({code}).\n\n"
               f"They agree for a while, then the gap doubles every ~{1 / info['lyapunov']:.1f} "
               f"steps (L = {info['lyapunov']:.2f} bits per step) until after {split} steps they "
               f"have nothing in common. That's the butterfly effect.\n\nThe sound: left ear "
               f"follows cyan, right ear follows magenta. Same tune, until it isn't.\n\n{HASHTAGS}")
    return _finish(folder, "butterfly", "reel", "reel", [name], caption,
                   {**info, "steps_to_split": split, "seconds": n_frames / FPS, "palette": palette})


FATE_LABEL = {"diverges": ("BLOWS UP", R.RED), "fixed point": ("FIXED POINT", R.MUTED),
              "periodic": ("REPEATS", R.MUTED), "weak": ("ALMOST", (200, 160, 90)),
              "strange": ("CHAOS", R.ACCENT)}


def search_reel(seed: int = 0, palette: str = "ember", max_tries: int = 400,
                quality: str = "final", log: Log = _quiet, rich_audio: bool = False) -> Product:
    """Reel: random codes flash past, labelled with their fate, until chaos."""
    _check(palette)
    s, q = FM.spec("reel"), _scale(quality)
    rng = np.random.default_rng(seed)
    tries: list[tuple[str, str]] = []
    final = None
    while len(tries) < max_tries:
        code = S.random_codes(1, rng)[0]
        fate, lyap, dim = S.classify(code)
        tries.append((code, fate))
        if fate == "strange" and (S.beauty(lyap, dim) > -4 or len(tries) > max_tries * 0.7):
            final = (code, lyap, dim)
            break
    if final is None:
        raise RuntimeError("no strange attractor found; try another seed")
    code, lyap, dim = final
    n_try = len(tries)
    log(f"found {code} on try {n_try}")

    shown = list(range(n_try - 1))
    if len(shown) > 44:  # keep the reel short: show the first 30, then a sample
        rest = shown[30:]
        shown = shown[:30] + rest[:: max(1, len(rest) // 14)][:14]
    box = s.art_box(headline=True, panel=True)
    small = int(3e5 * max(q, 0.5))

    def card(i: int) -> np.ndarray:
        c, fate = tries[i]
        coeffs = engine.decode(c)
        if fate == "diverges":
            img = np.zeros((s.height, s.width, 3), np.uint8)
            p = R.Painter(img)
            x, y = engine.INITIAL_X, engine.INITIAL_Y
            pts = [(x, y)]
            with np.errstate(all="ignore"):
                for _ in range(10):
                    x, y = engine.step(x, y, coeffs)
                    if not abs(x) + abs(y) < 50:
                        break
                    pts.append((x, y))
            sc = min(box.w, box.h) / 6
            pix = [(box.cx + px * sc, box.cy - py * sc) for px, py in pts]
            ang = math.atan2(pix[-1][1] - box.cy, pix[-1][0] - box.cx) if len(pix) > 1 else -0.6
            pix.append((pix[-1][0] + math.cos(ang) * 900, pix[-1][1] + math.sin(ang) * 900))
            for j in range(len(pix) - 1):
                p.polyline([pix[j], pix[j + 1]], R.RED, 3, 0.25 + 0.6 * j / len(pix))
            p.glow_dot(pix[0][0], pix[0][1], R.RED, r=8)
            # Keep the escaping streak inside the art box, clear of the text.
            arr = np.asarray(p.img).copy()
            mask = np.zeros(arr.shape[:2], bool)
            mask[box.y0:box.y1, box.x0:box.x1] = True
            arr[~mask] = 0
            return arr
        if fate == "fixed point":
            p = R.Painter(np.zeros((s.height, s.width, 3), np.uint8))
            p.glow_dot(box.cx, box.cy, R.TEXT, r=10)
            return np.asarray(p.img)
        rgb, _ = R.draw_attractor(coeffs, s, box, palette, small)
        return rgb

    log(f"rendering {len(shown)} rejected candidates ...")
    cards = {i: card(i) for i in shown}
    final_rgb, _ = R.draw_attractor(engine.decode(code), s, box, palette, int(4e6 * q))

    # Timeline: each candidate on screen for a shrinking number of frames.
    timeline: list[tuple[int, int]] = []  # (try index, frames)
    for j, i in enumerate(shown):
        timeline.append((i, max(3, int(round(9 * 0.94**j)))))
    timeline.append((n_try - 1, int(4.0 * FPS)))
    n_frames = sum(n for _, n in timeline)

    notes, t = [], 0.0
    for i, n in timeline[:-1]:
        fate = tries[i][1]
        if fate == "diverges":
            notes.append(A.Note(t, 0, 0, 0.35, 0.3, "thud"))
        else:
            notes.append(A.Note(t, 0.15 + 0.1 * (hash(tries[i][0]) % 5), 0.0, 0.12, 0.5))
        t += n / FPS
    notes.append(A.Note(t, 0.6, 0.0, 0.25, 2.5, "bell"))
    b = R.bounds(engine.decode(code))
    notes += [A.Note(t + n.t, n.u, n.pan, n.amp, n.dur) for n in
              A.orbit_notes([np.asarray(engine.decode(code))] * int(4 * FPS), [b] * int(4 * FPS),
                            FPS, rate=6.0)][1:]

    def gen():
        tally = {"diverges": 0, "settles": 0}
        for idx, (i, n) in enumerate(timeline):
            c, fate = tries[i]
            last = idx == len(timeline) - 1
            # Count every try up to this one, including those the reel skips,
            # so the tally always adds up to the try number.
            prev = timeline[idx - 1][0] + 1 if idx else 0
            for k in range(prev, i if last else i + 1):
                tally["diverges" if tries[k][1] == "diverges" else "settles"] += 1
            for _ in range(n):
                p = R.Painter((final_rgb if last else cards[i]).copy())
                p.headline(f"Found one. Try #{n_try}." if last else "Random codes until chaos",
                           s.head_y)
                label, col = FATE_LABEL[fate]
                p.text(label, s.panel[0] + 22, 56, col, font="bold")
                p.text(f"try #{i + 1}    ·    blew up {tally['diverges']}    no chaos "
                       f"{tally['settles']}", s.panel[0] + 82, 24, R.MUTED)
                p.code(c, s, alpha=1.0 if last else 0.7)
                if last:
                    p.stats(R.stats_line(lyap, dim), s)
                yield p.img

    folder = _folder("search", f"{code}-seed{seed}")
    name = _write_reel(folder, "reel", gen(), n_frames, notes, log,
                        rich_audio=rich_audio)
    n_div = sum(f == "diverges" for _, f in tries)
    caption = (f"I rolled random equations until one was chaotic. It took {n_try} tries: "
               f"{n_div} blew up to infinity, {n_try - 1 - n_div} settled into a dot or a loop, "
               f"and #{n_try} ({code}) became a strange attractor.\n\nIn Sprott's 1993 search "
               f"only about 1 in 60 random codes is chaotic.\n\n{EXPLAINER}\n\n{HASHTAGS}")
    return _finish(folder, "search", "reel", "reel", [name], caption,
                   {"code": code, "lyapunov": lyap, "dimension": dim, "tries": n_try,
                    "diverged": n_div, "seed": seed, "seconds": n_frames / FPS, "palette": palette})


def sweep(code: str, position: int | None = None, seconds: float = 12.0, palette: str = "ember",
          quality: str = "final", log: Log = _quiet, rich_audio: bool = False) -> Product:
    """Reel: slide one coefficient from order into chaos, with a live L plot.

    `position` is 1-based (a1..a12) or None to pick the most dramatic one.
    """
    _check(palette)
    code, s, q = clean(code), FM.spec("reel"), _scale(quality)
    sw = S.find_sweep(code, None if position is None else position - 1)
    pos = sw.position
    log(f"sweeping a{pos + 1} from {sw.lo:+.2f} to {sw.hi:+.2f}")
    base = np.asarray(engine.decode(code))
    intro, outro = 1.0, 1.5
    n_move = int(seconds * FPS)
    vals = ([sw.lo] * int(intro * FPS)
            + [sw.lo + (sw.hi - sw.lo) * (0.5 - 0.5 * math.cos(math.pi * f / (n_move - 1)))
               for f in range(n_move)]
            + [sw.hi] * int(outro * FPS))
    coeffs = []
    for v in vals:
        c = base.copy()
        c[pos] = v
        coeffs.append(c)
    smooth, plain = _framing(coeffs, False, False)
    notes = A.orbit_notes(coeffs, plain, FPS, rate=5.0)
    box = s.art_box(headline=True, panel=True)
    panel = s.panel_box()
    lmin, lmax = min(-0.2, float(np.nanmin(sw.lyap))), max(0.3, float(np.nanmax(sw.lyap)))

    def px(i):
        return panel.x0 + panel.w * i / (len(sw.values) - 1)

    def py(l):
        return panel.y1 - panel.h * (l - lmin) / (lmax - lmin)

    curve = [(px(i), py(l)) for i, l in enumerate(sw.lyap)]
    chaotic = sw.lyap > engine.LYAPUNOV_ACCEPT_THRESHOLD

    def gen():
        for v, c, bb in zip(vals, coeffs, smooth):
            rgb, _ = R.draw_attractor(c, s, box, palette, int(3e6 * q), b=bb)
            p = R.Painter(rgb)
            p.headline("One knob, from order to chaos", s.head_y)
            frac = (v - sw.values[0]) / (sw.values[-1] - sw.values[0])
            cur = int(round(frac * (len(sw.values) - 1)))
            p.polyline([(panel.x0, py(0)), (panel.x1, py(0))], R.MUTED, 1, 0.6)
            p.polyline(curve, R.MUTED, 2, 0.25)
            for i in range(cur):
                p.polyline([curve[i], curve[i + 1]], R.ACCENT if chaotic[i + 1] else R.CYAN, 3)
            p.glow_dot(curve[cur][0], curve[cur][1], R.ACCENT if chaotic[cur] else R.CYAN, r=6)
            p.text("chaos", py(lmax) + 14, 20, R.ACCENT, cx=panel.x0 + 40)
            p.text("order", py(lmin) - 14, 20, R.CYAN, cx=panel.x0 + 40)
            p.code(engine.nearest_code(list(c)), s, highlight={pos})
            p.stats(f"a{pos + 1} = {v:+.3f}    L = {sw.lyap[cur]:+.2f}", s)
            yield p.img

    folder = _folder("sweep", f"{code}-a{pos + 1}-{palette}")
    name = _write_reel(folder, "reel", gen(), len(vals), notes, log,
                        rich_audio=rich_audio)
    caption = (f"Same equations, one number turned slowly (a{pos + 1}, from {sw.lo:+.2f} to "
               f"{sw.hi:+.2f}; starting code {code}).\n\nThe graph is the Lyapunov exponent L: "
               f"below zero the motion is orderly (a dot or a loop), above zero it's chaos. "
               f"Watch it flicker between the two on the way.\n\n{HASHTAGS}")
    return _finish(folder, "sweep", "reel", "reel", [name], caption,
                   {"code": code, "position": pos + 1, "range": [sw.lo, sw.hi],
                    "seconds": len(vals) / FPS, "palette": palette})


def buildup(code: str, seconds: float = 13.0, palette: str = "ember", quality: str = "final",
            log: Log = _quiet, rich_audio: bool = False) -> Product:
    """Reel: the attractor drawn point by point, from 1 to millions."""
    _check(palette)
    code, s, q = clean(code), FM.spec("reel"), _scale(quality)
    info = _info(code)
    c = info["coefficients"]
    box = s.art_box(headline=True, panel=True)
    b = R.bounds(c)
    if b is None:
        raise ValueError(f"{code} diverges: nothing to build")
    view = R.fit_view(b, box)
    n_max = int(8e6 * q)
    slow, grow = 3.0, seconds - 5.0
    n_frames = int(seconds * FPS)

    def count(t):
        if t < slow:
            return 1 + int(t * 3.3)
        if t < slow + grow:
            return int(10 * (n_max / 10) ** ((t - slow) / grow))
        return n_max

    counts = [count(f / FPS) for f in range(n_frames)]
    single = 20000
    sx, sy = R.orbit(c, single)
    spx, spy = view.to_px(sx, sy)
    rate = [min(max(counts[min(f + 1, n_frames - 1)] - counts[f], 0) * FPS, 9.0) for f in range(n_frames)]
    for f in range(n_frames):
        if counts[f] >= n_max:
            rate[f] = 4.0
    notes = A.orbit_notes([np.asarray(c)] * n_frames, [b] * n_frames, FPS, rate=rate)
    dot_col = R.palette_color(palette, 0.85)

    def gen():
        canvas = R.Canvas.for_spec(s, view, palette)
        orbits = None
        added = 0
        for f in range(n_frames):
            n = counts[f]
            if n > added:
                if added < single:
                    upto = min(n, single)
                    canvas.add(sx[added:upto], sy[added:upto])
                    added = upto
                if n > added:
                    orbits = orbits or R.Orbits(c, seeds=8192)
                    canvas.fill(orbits, n - added)
                    added = n
            p = R.Painter(canvas.shade(palette))
            if n < 2500:
                r = max(1.5, 9 - 7 * math.log(n) / math.log(2500))
                for i in range(n):
                    p.draw.ellipse([spx[i] - r, spy[i] - r, spx[i] + r, spy[i] + r], fill=dot_col)
                p.glow_dot(spx[n - 1], spy[n - 1], R.TEXT, r=8)
            p.headline("One point. Then the next." if n < 1000
                       else "Repeat a few million times…" if n < n_max else "…and chaos has a shape.",
                       s.head_y)
            p.text(f"{n:,} point{'s' if n > 1 else ''}", s.panel_box().cy, 56, R.TEXT, font="bold")
            p.code(code, s)
            if n >= n_max:
                p.stats(_stats(info), s)
            yield p.img

    folder = _folder("buildup", f"{code}-{palette}")
    name = _write_reel(folder, "reel", gen(), n_frames, notes, log,
                        rich_audio=rich_audio)
    caption = (f"Start with one point. Plug it into two equations, get the next point. Repeat "
               f"{n_max:,} times.\n\nThe points never repeat and never escape. They pile up "
               f"on a shape: a strange attractor ({code}).\n\n{EXPLAINER}\n\n{HASHTAGS}")
    return _finish(folder, "buildup", "reel", "reel", [name], caption,
                   {**info, "points": n_max, "seconds": n_frames / FPS, "palette": palette})


# ---------------------------------------------------------------------------
# 3D Lorenz
# ---------------------------------------------------------------------------

def lorenz_reel(seconds: float = 12.0, palette: str = "ember", quality: str = "final",
                spin: float = 0.5, log: Log = _quiet) -> Product:
    """Reel: the Lorenz butterfly in 3D, the camera circling it slowly.

    The orbit is integrated once, then each frame is the same points projected
    from a new camera angle, shaded with the same palettes as the 2D shapes.
    """
    _check(palette)
    s, q = FM.spec("reel"), _scale(quality)
    n_points = int(1_000_000 * q)
    log(f"integrating the Lorenz orbit ({n_points:,} points) ...")
    pts = LZ.lorenz_orbit(n_points)
    b = LZ.union_bounds(pts)
    box = s.art_box(headline=True, panel=True)
    view = R.fit_view(b, box)
    n_frames = int(seconds * FPS)
    zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
    xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())

    notes = []
    t = 0.0
    while t < seconds:
        i = min(int(t / seconds * n_points), n_points - 1)
        u = (pts[i, 2] - zmin) / max(zmax - zmin, 1e-9)
        pan = 2 * (pts[i, 0] - xmin) / max(xmax - xmin, 1e-9) - 1
        notes.append(A.Note(t, float(u), float(np.clip(pan, -0.8, 0.8)), 0.18, 0.9, "bell"))
        t += 0.2

    def gen():
        for f in range(n_frames):
            u, v, _ = LZ.project(pts, spin * f / FPS)
            # for_spec turns directions on for "spectrum", whose hue comes from
            # the jump direction — without it spectrum is just a grey ramp.
            canvas = R.Canvas.for_spec(s, view, palette)
            canvas.add(u, v)
            p = R.Painter(canvas.shade(palette))
            p.headline("The Lorenz attractor", s.head_y)
            p.text("the butterfly, in 3D — one slow turn around it", s.panel_box().cy, 30,
                   R.MUTED, font="regular")
            p.text("sigma 10  ·  rho 28  ·  beta 8/3", s.stats_y, 28, R.MUTED)
            yield p.img

    folder = _folder("lorenz", palette)
    name = _write_reel(folder, "reel", gen(), n_frames, notes, log)
    caption = (f"The Lorenz attractor, in 3D.\n\nThree equations, three numbers "
               f"(sigma 10, rho 28, beta 8/3), and the orbit never repeats — it circles "
               f"two lobes and switches between them unpredictably. That's the butterfly "
               f"effect you can see.\n\nThe sound is the orbit's height: higher notes when "
               f"it climbs.\n\n{HASHTAGS}")
    return _finish(folder, "lorenz", "reel", "reel", [name], caption,
                   {"system": "lorenz", "sigma": LZ.SIGMA, "rho": LZ.RHO, "beta": LZ.BETA,
                    "spin": spin, "seconds": seconds, "palette": palette})


def _dense_centre(coeffs) -> tuple[float, float]:
    """Centre of the densest cell of a coarse histogram of the attractor.

    The zoom dives into the busiest fold, where new structure keeps appearing.
    """
    orbits = R.Orbits(coeffs, seeds=1024, transient=400)
    xs, ys = orbits.advance(200)
    ok = np.isfinite(xs) & np.isfinite(ys)
    b = R.bounds_of(xs, ys)
    hist, xe, ye = np.histogram2d(xs[ok], ys[ok], bins=128,
                                  range=[[b[0], b[1]], [b[2], b[3]]])
    ix, iy = np.unravel_index(int(np.argmax(hist)), hist.shape)
    return 0.5 * (xe[ix] + xe[ix + 1]), 0.5 * (ye[iy] + ye[iy + 1])


def _zoom_views(code: str, box: Box, seconds: float, zoom: float) -> list[R.View]:
    """Per-frame views: log-interpolated zoom from the whole shape to `zoom`x.

    The view starts centred on the whole shape, then glides to the densest
    fold as it zooms in — centring on the fold from frame 0 would push the
    rest of the shape out of frame and under the headline. Only the scale
    grows after that, so the camera glides in without drifting.
    """
    coeffs = engine.decode(code)
    b = R.bounds(coeffs)
    cx, cy = _dense_centre(coeffs)
    bcx, bcy = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])
    full = R.fit_view(b, box)
    n = int(seconds * FPS)
    views = []
    for f in range(n):
        t = f / max(n - 1, 1)
        # Reach the fold by a third of the way in, then stay on it.
        u = min(1.0, t * 3.0)
        views.append(R.View(cx=bcx + (cx - bcx) * u, cy=bcy + (cy - bcy) * u,
                            scale=full.scale * zoom ** t, px=box.cx, py=box.cy))
    return views


def zoom_dive(code: str, palette: str = "ember", seconds: float = 12.0, zoom: float = 16.0,
              quality: str = "final", log: Log = _quiet) -> Product:
    """Reel: a slow zoom into the densest fold of a shape, new structure at
    every level — a fractal zoom-dive.

    Each frame renders the attractor clipped to its own zoomed view (points
    outside the box fall off the canvas, so no halo of surrounding structure
    leaks in — the bug fixed in the Chaos 101 zoom stills). Exposure is pinned
    from the first frame so brightness doesn't flicker as the view tightens.
    """
    _check(palette)
    code, s, q = clean(code), FM.spec("reel"), _scale(quality)
    info = _info(code)
    c = info["coefficients"]
    box = s.art_box(headline=True, panel=True)
    views = _zoom_views(code, box, seconds, zoom)
    n_frames = len(views)
    points = int(3e6 * q)
    orbits = R.Orbits(c, seeds=8192)
    notes = A.orbit_notes([np.asarray(c)] * n_frames, [R.bounds(c)] * n_frames, FPS, rate=5.0)
    log(f"zooming {zoom:g}x into the densest fold over {seconds:g}s ...")

    def gen():
        ref = None
        for f, view in enumerate(views):
            canvas = R.Canvas.for_spec(s, view, palette)
            canvas.fill(orbits, points)
            if ref is None:
                ref = canvas.exposure_ref()
            p = R.Painter(canvas.shade(palette, ref=ref))
            p.headline("Zoom in forever", s.head_y)
            t = f / max(n_frames - 1, 1)
            p.text(f"{zoom ** t:.1f}x", s.panel_box().cy, 56, R.TEXT, font="bold")
            p.code(code, s)
            p.stats(_stats(info), s)
            yield p.img

    folder = _folder("zoom", f"{code}-{palette}")
    name = _write_reel(folder, "reel", gen(), n_frames, notes, log)
    caption = (f"Zoom into one shape, {zoom:g}x deep.\n\nSlide 1 of Chaos 101 showed "
               f"the whole shape; here it is in motion: the pattern repeats inside "
               f"itself, forever. That's what a fractal is.\n\n{code}\n\n{HASHTAGS}")
    return _finish(folder, "zoom", "reel", "reel", [name], caption,
                   {**info, "zoom": zoom, "seconds": seconds, "palette": palette})


# ---------------------------------------------------------------------------
# Carousels
# ---------------------------------------------------------------------------

def _save_slides(folder: Path, slides: list[Image.Image]) -> list[str]:
    if not 2 <= len(slides) <= FM.CAROUSEL_MAX_SLIDES:
        raise ValueError(f"carousel needs 2-{FM.CAROUSEL_MAX_SLIDES} slides, got {len(slides)}")
    names = []
    for i, img in enumerate(slides, 1):
        name = f"slide{i:02d}.jpg"
        R.save_jpeg(img, folder / name)
        names.append(name)
    return names


def _hero(code: str, s: Spec, palette: str, q: float, headline: str | None, info: dict,
          highlight: set[int] | None = None, sub: str | None = None) -> Image.Image:
    rgb, _ = R.draw_attractor(engine.decode(code), s, s.art_box(headline=bool(headline)), palette,
                              int(12e6 * q), ss=2, seeds=16384)
    p = R.Painter(rgb)
    if headline:
        p.headline(headline, s.head_y)
    p.code(code, s, highlight=highlight)
    if sub is not None:
        p.text(sub, s.stats_y, 30, R.MUTED, font="regular")
    else:
        p.stats(_stats(info), s)
    return p.img


def _text_slide(s: Spec, headline: str, body: str, footer: str | None = None) -> Image.Image:
    p = R.Painter(np.zeros((s.height, s.width, 3), np.uint8))
    p.headline(headline, s.height * 0.22, size=60)
    p.paragraph(body, Box(s.side + 30, int(s.height * 0.33), s.width - s.side - 30, s.height), 40)
    if footer:
        p.text(footer, s.height - s.side - 30, 26, R.MUTED)
    return p.img


def mutation_carousel(code: str, format: str = "post", palette: str = "ember", seed: int = 0,
                      quality: str = "final", log: Log = _quiet) -> Product:
    """Carousel: the design, then a grid of one-letter neighbours (some die)."""
    _check(palette)
    code, s, q = clean(code), FM.spec(format), _scale(quality)
    if s.kind != "image":
        raise ValueError("carousels need an image format (post, portrait, square)")
    info = _info(code)
    rng = np.random.default_rng(seed)
    muts = S.one_letter_mutants(code)
    lyap = S.screen_lyapunov([m for m, _ in muts])
    chaotic_c = [m for (m, _), l in zip(muts, lyap) if l > 2 * engine.LYAPUNOV_ACCEPT_THRESHOLD]
    dead_div = [m for (m, _), l in zip(muts, lyap) if np.isnan(l)]
    dead_per = [m for (m, _), l in zip(muts, lyap) if np.isfinite(l) and l <= 0]
    log(f"{len(muts)} neighbours: ~{len(chaotic_c)} chaotic, {len(dead_div)} blow up, "
        f"{len(dead_per)} settle")
    rng.shuffle(chaotic_c)
    confirmed = [m for m in chaotic_c[:60] if S.strangeness(m)]
    alive = S.diverse(confirmed, 6)
    dead = (list(rng.choice(dead_div, min(2, len(dead_div)), replace=False)) if dead_div else [])
    dead += list(rng.choice(dead_per, min(1, len(dead_per)), replace=False)) if dead_per else []
    grid = alive + dead
    grid = [grid[i] for i in rng.permutation(len(grid))][:9]
    pos_of = {m: next(i for i in range(12) if m[i] != code[i]) for m in grid}

    slides = [_hero(code, s, palette, q, "Change one letter.", info,
                    sub="Each letter is one number. What happens if you change one?")]

    # Grid slide
    box = s.art_box(headline=True)
    gap, label_h = 18, 62
    tw = (box.w - 2 * gap) // 3
    th = (box.h - 2 * gap) // 3 - label_h
    img = Image.new("RGB", (s.width, s.height))
    p = R.Painter(img)
    p.headline(f"{len(grid)} neighbours of {code}", s.head_y, size=48)
    for k, m in enumerate(grid):
        r, col = divmod(k, 3)
        x0 = box.x0 + col * (tw + gap)
        y0 = box.y0 + r * (th + label_h + gap)
        fate = "strange" if m in alive else ("diverges" if m in dead_div else "periodic")
        if fate == "diverges":
            tile = np.zeros((th, tw, 3), np.uint8)
        else:
            tile = R.draw_tile(engine.decode(m), tw, th, palette, int(1.5e6 * q))
        img.paste(Image.fromarray(tile), (x0, y0))
        p.draw.rectangle([x0, y0, x0 + tw - 1, y0 + th - 1], outline=(40, 40, 40))
        if fate == "diverges":
            p.text("BLEW UP", y0 + th / 2, 34, R.RED, font="bold", cx=x0 + tw / 2)
        cols = [R.ACCENT if i == pos_of[m] else R.MUTED for i in range(12)]
        p.spaced(m, y0 + th + 20, 19, cols, tracking=0.12, cx=x0 + tw / 2)
        tag, tcol = {"strange": ("still chaotic", R.MUTED), "diverges": ("→ infinity", R.RED),
                     "periodic": ("settles down", R.CYAN)}[fate]
        p.text(tag, y0 + th + 47, 18, tcol, cx=x0 + tw / 2)
    p.text("orange = the letter that changed", s.code_y + 20, 24, R.MUTED)
    slides.append(img)

    for m in alive[:5]:
        i = pos_of[m]
        st = S.strangeness(m)
        slides.append(_hero(m, s, palette, q, f"Letter {i + 1}: {code[i]} becomes {m[i]}",
                            {"fate": "strange", "lyapunov": st[0] if st else None,
                             "dimension": st[1] if st else None}, highlight={i}))

    total = len(muts)
    slides.append(_text_slide(
        s, "One letter, three fates",
        f"Of the {total} codes one letter away from {code}:\n\n"
        f"about {len(chaotic_c)} stay chaotic, reshaped\n"
        f"{len(dead_div)} blow up to infinity\n"
        f"{len(dead_per)} settle into a dot or a loop\n\n"
        f"Chaos is fragile, and every letter counts.",
        footer=f"start: {code}"))

    folder = _folder("mutations", f"{code}-{format}")
    files = _save_slides(folder, slides)
    caption = (f"Change one letter of {code} and see what survives.\n\nEach letter is one of "
               f"the 12 numbers in the equations. Of its {total} one-letter neighbours, about "
               f"{len(chaotic_c)} stay chaotic, {len(dead_div)} blow up and {len(dead_per)} "
               f"settle down.\n\n{EXPLAINER}\n\nWhich one would you keep?\n\n{HASHTAGS}")
    return _finish(folder, "mutations", "carousel", format, files, caption,
                   {**info, "grid": grid, "alive": alive, "palette": palette,
                    "neighbours": {"total": total, "chaotic": len(chaotic_c),
                                   "diverge": len(dead_div), "settle": len(dead_per)}})


def anatomy_carousel(code: str, format: str = "post", palette: str = "ember",
                     quality: str = "final", log: Log = _quiet) -> Product:
    """Carousel: how a 12-letter code becomes a shape, step by step."""
    _check(palette)
    code, s, q = clean(code), FM.spec(format), _scale(quality)
    if s.kind != "image":
        raise ValueError("carousels need an image format (post, portrait, square)")
    info = _info(code)
    c = info["coefficients"]
    slides = [_hero(code, s, palette, q, "How to read a strange attractor", info)]

    # 2. letters -> numbers
    p = R.Painter(np.zeros((s.height, s.width, 3), np.uint8))
    p.headline("12 letters = 12 numbers", s.height * 0.12, size=60)
    cw = (s.width - 2 * s.side) / 6
    for row, label in ((0, "x"), (1, "y")):
        y = s.height * (0.32 + 0.24 * row)
        p.text(f"the 6 numbers for new {label}", y - 85, 26, R.MUTED)
        for j in range(6):
            i = row * 6 + j
            cx = s.side + cw * (j + 0.5)
            p.text(code[i], y, 76, R.TEXT, cx=cx)
            p.text(f"{c[i]:+.1f}", y + 70, 30, R.ACCENT, cx=cx)
    p.paragraph("A = −1.2   …   M = 0   …   Y = +1.2\nin steps of 0.1",
                Box(s.side, int(s.height * 0.78), s.width - s.side, s.height), 32, R.MUTED)
    slides.append(p.img)

    # 3. the equations
    ex, ey = equations(c)
    p = R.Painter(np.zeros((s.height, s.width, 3), np.uint8))
    p.headline("Two equations", s.height * 0.14, size=60)
    p.paragraph("\n".join(_split_eq(ex) + [""] + _split_eq(ey)),
                Box(s.side + 20, int(s.height * 0.3), s.width - s.side - 20, s.height),
                34, R.TEXT, font="mono", align="left")
    p.paragraph("Put in a point (x, y).\nGet out a new point.\nRepeat.",
                Box(s.side, int(s.height * 0.68), s.width - s.side, s.height), 40, R.MUTED)
    slides.append(p.img)

    # 4. first steps
    b = R.bounds(c)
    first = [(engine.INITIAL_X, engine.INITIAL_Y)]
    for _ in range(11):
        first.append(engine.step(*first[-1], c))
    fx = np.array([pt[0] for pt in first])
    fy = np.array([pt[1] for pt in first])
    bb = np.array([min(b[0], fx.min()), max(b[1], fx.max()), min(b[2], fy.min()), max(b[3], fy.max())])
    box = s.art_box(headline=True)
    rgb, view = R.draw_attractor(c, s, box, palette, int(2e6 * q), b=bb)
    p = R.Painter(R.dim(rgb, 0.22))
    p.headline("Start at (0.05, 0.05). Repeat.", s.head_y, size=50)
    px_, py_ = view.to_px(fx, fy)
    pts = list(zip(px_.tolist(), py_.tolist()))
    for k in range(len(pts) - 1):
        p.polyline([pts[k], pts[k + 1]], R.MUTED, 2, 0.6)
    for k, (x, y) in enumerate(pts):
        p.glow_dot(x, y, R.ACCENT if k else R.CYAN, r=7)
        p.text(str(k), y - 26, 24, R.TEXT, cx=x + 18)
    p.text("the first 12 points (the faint shape is where they're heading)", s.code_y, 24, R.MUTED)
    slides.append(p.img)

    # 5. 1,000 points as dots
    xs, ys = R.orbit(c, 1000)
    box = s.art_box(headline=True)
    view = R.fit_view(b, box)
    p = R.Painter(np.zeros((s.height, s.width, 3), np.uint8))
    p.headline("1,000 points", s.head_y)
    ux, uy = view.to_px(xs, ys)
    dot = R.palette_color(palette, 0.85)
    for x, y in zip(ux, uy):
        if np.isfinite(x):
            p.draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=dot)
    p.text("they never repeat, and never escape", s.code_y, 26, R.MUTED)
    slides.append(p.img)

    # 6. millions
    slides.append(_hero(code, s, palette, q, f"{int(12e6 * q):,} points", info))

    # 7. what the numbers mean
    L, F = info["lyapunov"], info["dimension"]
    body = (f"L = {L:.2f} bits per step\nTwo nearby points drift apart, doubling their distance "
            f"every ~{1 / L:.1f} steps. L > 0 is what makes it chaos.\n\n"
            f"F = {F:.2f}\nIts fractal dimension: more than a line (1), less than a filled "
            f"area (2)." if info["fate"] == "strange" else "This code is not chaotic.")
    slides.append(_text_slide(s, "What the numbers mean", body, footer=code))

    folder = _folder("anatomy", f"{code}-{format}")
    files = _save_slides(folder, slides)
    caption = (f"How to read a strange attractor ({code}), in 7 slides: letters → numbers → "
               f"equations → points → shape.\n\nSave it for later, then type any 12 letters A-Y "
               f"into the generator and see what you get.\n\n{HASHTAGS}")
    return _finish(folder, "anatomy", "carousel", format, files, caption,
                   {**info, "palette": palette})


def palette_carousel(code: str, format: str = "post", palettes: list[str] | None = None,
                     quality: str = "final", log: Log = _quiet) -> Product:
    """Carousel: one attractor in every palette, 'which one?'."""
    code, s, q = clean(code), FM.spec(format), _scale(quality)
    if s.kind != "image":
        raise ValueError("carousels need an image format (post, portrait, square)")
    palettes = palettes or PALETTES
    for pal in palettes:
        _check(pal)
    info = _info(code)
    slides = []
    for i, pal in enumerate(palettes):
        slides.append(_hero(code, s, pal, q, "Which one?" if i == 0 else None, info,
                            sub=f"{i + 1} / {len(palettes)}   ·   {pal}"))
    folder = _folder("palettes", f"{code}-{format}")
    files = _save_slides(folder, slides)
    caption = (f"Same equation, {len(palettes)} palettes: " + ", ".join(palettes) + ". "
               f"Which one goes on the wall? Comment a number.\n\n{code}\n\n{EXPLAINER}\n\n{HASHTAGS}")
    return _finish(folder, "palettes", "carousel", format, files, caption,
                   {**info, "palettes": palettes})


def map_still(family: str, format: str = "post", palette: str = "ember",
              quality: str = "final", log: Log = _quiet) -> Product:
    """One image of a non-Sprott map family (Hénon, Ikeda, ...).

    These maps have no 12-letter code — the family name is the identity.
    """
    if family not in M.MAPS:
        raise ValueError(f"unknown map family {family!r}; choose from {', '.join(M.MAPS)}")
    s, q = FM.spec(format), _scale(quality)
    _check(palette)
    if s.kind != "image":
        raise ValueError("map stills need an image format (post, portrait, square)")
    rgb, _ = M.draw_map(family, s, s.art_box(headline=True), palette,
                        points=int(16e6 * q), ss=2)
    p = R.Painter(rgb)
    p.headline(M.DESCRIPTIONS[family].split(" — ")[0], s.head_y, size=44)
    p.text(M.DESCRIPTIONS[family].split(" — ")[1], s.stats_y, 28, R.MUTED, font="regular")
    folder = _folder("map", f"{family}-{format}-{palette}")
    R.save_jpeg(p.img, folder / "image.jpg")
    caption = (f"{M.DESCRIPTIONS[family]}.\n\nNot a Sprott attractor — a different "
               f"recipe, same idea: simple rules, iterated millions of times, and chaos "
               f"settles onto a shape.\n\n{HASHTAGS}")
    return _finish(folder, "map", "image", format, ["image.jpg"], caption,
                   {"family": family, "description": M.DESCRIPTIONS[family], "palette": palette})


def wallpaper(code: str, palette: str = "ember", quality: str = "final",
              log: Log = _quiet) -> Product:
    """A 9:16 phone wallpaper: the attractor full-bleed, 1080x1920 PNG."""
    code, q = clean(code), _scale(quality)
    _check(palette)
    info = _info(code)
    c = info["coefficients"]
    b = R.bounds(c)
    if b is None:
        raise ValueError(f"{code} diverges: nothing to draw")
    W, H = 1080, 1920
    m = 60
    view = R.fit_view(b, Box(m, m, W - m, H - m), margin=0.02)
    canvas = R.Canvas(W, H, view, ss=2, directions=palette == "spectrum")
    canvas.fill(R.Orbits(c, seeds=16384), int(16e6 * q))
    p = R.Painter(canvas.shade(palette))
    p.spaced(code, H - 90, 40, R.MUTED, tracking=0.5)
    folder = _folder("wallpaper", f"{code}-{palette}")
    p.img.save(folder / "wallpaper.png")
    caption = (f"{code} as your lock screen.\n\n{HASHTAGS}")
    return _finish(folder, "wallpaper", "print", None, ["wallpaper.png"], caption,
                   {**info, "pixels": [W, H], "palette": palette})


def plotter(code: str, points: int = 4000, log: Log = _quiet) -> Product:
    """A pen-plotter drawing: the attractor as clean SVG dots.

    One dot per orbit point — a discrete map's orbit hops, so joining the
    points would be a scribble; stipple is the honest plotter form. Black on
    white, ready to plot or laser-cut. (3D-printed sculpture is a separate,
    physical step; nothing to render for it here.)
    """
    from content import plotter as PL

    code = clean(code)
    info = _info(code)
    pts = PL.orbit_points(info["coefficients"], points=points)
    if len(pts) == 0:
        raise ValueError(f"{code} diverges: nothing to draw")
    svg = PL.to_svg(pts, code=code)
    folder = _folder("plotter", code)
    (folder / "drawing.svg").write_text(svg)
    caption = (f"{code} as a pen drawing.\n\n{len(pts):,} dots, one per orbit point. "
               f"Black on white, ready to plot.\n\n{HASHTAGS}")
    return _finish(folder, "plotter", "vector", None, ["drawing.svg"], caption,
                   {**info, "points": len(pts), "dots": len(pts)})


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------

def daily_batch(days: int = 7, format: str = "post", seed: int = 0, palettes: list[str] | None = None,
                exclude_gallery: bool = True, quality: str = "final", log: Log = _quiet) -> Product:
    """N 'attractor of the day' posts, ranked by Sprott's aesthetic sweet spot."""
    s, q = FM.spec(format), _scale(quality)
    if s.kind != "image":
        raise ValueError("daily posts need an image format (post, portrait, square)")
    palettes = palettes or ["ember", "ice", "gold", "spectrum", "mono"]
    for pal in palettes:
        _check(pal)
    exclude = set()
    if exclude_gallery:
        gallery = Path(__file__).resolve().parent.parent / "gallery.json"
        if gallery.exists():
            exclude = {e["code"] for e in json.loads(gallery.read_text())}
    log(f"searching for {days} attractors ...")
    picks = S.find_beautiful(days, np.random.default_rng(seed), exclude=exclude)
    folder = _folder("daily", f"seed{seed}-{days}d-{format}")
    files, captions = [], []
    for d, (code, lyap, dim) in enumerate(picks, 1):
        pal = palettes[(d - 1) % len(palettes)]
        rgb, _ = R.draw_attractor(engine.decode(code), s, s.art_box(), pal, int(12e6 * q), ss=2,
                                  seeds=16384)
        p = R.Painter(rgb)
        p.code(code, s)
        p.stats(R.stats_line(lyap, dim), s)
        name = f"day{d:02d}-{code}.jpg"
        R.save_jpeg(p.img, folder / name)
        files.append(name)
        captions.append({"file": name, "code": code, "palette": pal, "lyapunov": lyap,
                         "dimension": dim,
                         "caption": f"Attractor of the day #{d}: {code}\n\n{EXPLAINER}\n\n"
                                    f"{R.stats_line(lyap, dim)}\n\n{HASHTAGS}"})
        log(f"  day {d}: {code} ({pal})")
    (folder / "captions.json").write_text(json.dumps(_jsonable(captions), indent=2))
    caption = "\n\n---\n\n".join(c["caption"] for c in captions)
    return _finish(folder, "daily", "batch", format, files, caption,
                   {"days": captions, "seed": seed})
