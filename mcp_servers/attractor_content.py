"""MCP server: Instagram content from Sprott (1993) strange attractors.

Exposes every producer in `content.produce` as a tool, plus lookup, preview and
validation tools. Run over stdio:

    poetry run python mcp_servers/attractor_content.py

Rendering is CPU-heavy (a still ~2-5 s, a reel ~30-90 s), and many MCP clients
time out requests after ~60 s. So every `create_*` tool runs as a background
job: it waits up to `wait_seconds` (default 40) and returns either the finished
product or `status: "running"` with a `job_id` to poll with `get_job`.

Every product is a folder under content/out/ holding the media files,
caption.txt and meta.json; the result lists absolute file paths and the
validation outcome against Instagram's specs (sizes, ratios, codecs).

Nothing here writes to stdout: that stream belongs to the MCP protocol.
"""

from __future__ import annotations

import asyncio
import io
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so `app` and `content` import from any cwd

from mcp.server.fastmcp import FastMCP, Image  # noqa: E402
from PIL import Image as PILImage  # noqa: E402

from content import formats as FM  # noqa: E402
from content import lorenz as LZ  # noqa: E402
from content import maps as M  # noqa: E402
from content import produce as P  # noqa: E402
from content import render as R  # noqa: E402
from content import search as S  # noqa: E402

mcp = FastMCP(
    "attractor-content",
    instructions=(
        "Makes Instagram posts, carousels, reels and prints from Sprott strange attractors. "
        "An attractor is identified by a 12-letter code over A-Y (e.g. JESDOXQTHQCP); each "
        "letter is one coefficient of a 2D quadratic map. Use describe_attractor or "
        "find_attractors to get codes, then a create_* tool. Create tools return a job; if "
        "status is 'running', poll get_job. Formats: 'post' (4:5, default, API-safe), "
        "'portrait' (3:4, in-app only), 'square' (1:1); reels are always 9:16. Use "
        "preview to look at a result before publishing; caption text is in the result. "
        "Stills and morphs take color_mode: 'palette' (default), 'heat', 'age' or 'speed'. "
        "Reels take rich_audio=true for a fuller sound (bass + pulse + longer reverb). "
        "Also: create_lorenz_reel (3D butterfly), create_zoom_reel (fractal zoom-dive), "
        "create_map_still (other map families: henon, ikeda, chirikov, de_jong, clifford, "
        "gumowski_mira), create_wallpaper (9:16 phone wallpaper) and create_plotter_drawing "
        "(pen-plotter SVG)."
    ),
)

# One render at a time: they are CPU- and memory-bound, and numpy already
# uses several cores for the heavy steps.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")
_jobs: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()
MAX_LOG = 40


def _view(job: dict[str, Any]) -> dict[str, Any]:
    out = {k: job[k] for k in ("job_id", "kind", "status", "params", "queued_at")}
    out["elapsed_seconds"] = round((job.get("finished_at") or time.time()) - job["queued_at"], 1)
    out["log_tail"] = job["log"][-6:]
    if job["status"] == "done":
        r = job["result"]
        out["result"] = {
            "folder": r["folder"],
            "files": [str(Path(r["folder"]) / f) for f in r["files"]],
            "media": r["media"],
            "format": r["format"],
            "caption": r["caption"],
            "validation": "ok" if not r["problems"] else r["problems"],
            "meta": {k: v for k, v in r["meta"].items() if k not in ("files", "validation")},
        }
    elif job["status"] == "error":
        out["error"] = job["error"]
    return out


async def _submit(kind: str, fn: Callable[..., P.Product], params: dict[str, Any],
                  wait_seconds: float) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    job: dict[str, Any] = {"job_id": job_id, "kind": kind, "status": "queued", "params": params,
                           "queued_at": time.time(), "log": [], "result": None, "error": None}

    def log(msg: str) -> None:
        job["log"].append(msg)
        del job["log"][:-MAX_LOG]

    def run() -> None:
        job["status"] = "running"
        try:
            job["result"] = fn(**params, log=log).to_dict()
            job["status"] = "done"
        except Exception as e:  # reported to the client, not raised into the loop
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"
            print(traceback.format_exc(), file=sys.stderr)
        finally:
            job["finished_at"] = time.time()

    with _lock:
        _jobs[job_id] = job
    fut = asyncio.wrap_future(_executor.submit(run))
    await asyncio.wait({fut}, timeout=max(0.0, min(wait_seconds, 600)))
    return _view(job)


def _inside_out(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    out = P.OUT.resolve()
    if p != out and out not in p.parents:
        raise ValueError(f"path must be inside {out}")
    return p


# ---------------------------------------------------------------------------
# Lookup tools (fast, synchronous)
# ---------------------------------------------------------------------------

@mcp.tool()
def list_formats() -> dict[str, Any]:
    """Output formats with pixel sizes and ratios, palettes and quality levels."""
    return {"formats": FM.describe(), "palettes": list(R.PALETTES), "quality": list(P.QUALITY),
            "color_modes": list(R.COLOR_MODES), "map_families": list(M.MAPS),
            "carousel_max_slides": FM.CAROUSEL_MAX_SLIDES,
            "reel": {"fps": FM.REEL_FPS, "codec": "H.264 + AAC", "size": "1080x1920"}}


@mcp.tool()
def describe_attractor(code: str) -> dict[str, Any]:
    """Fate (strange / periodic / fixed point / diverges), Lyapunov exponent L
    (bits/iteration), correlation dimension F, coefficients, equations and an
    aesthetic score for a 12-letter A-Y code (a leading 'E' is accepted)."""
    return P.describe(code)


@mcp.tool()
def name_to_attractor(name: str) -> dict[str, Any]:
    """Spell a name on the A-Y alphabet (repeated to 12 letters) and find the
    nearest code that is a strange attractor. Returns both codes and L, F."""
    raw = S.name_to_code(name)
    code, lyap, dim = S.nearest_strange(raw)
    return {"name": name, "spelled": raw, "code": code,
            "changed_positions": [i + 1 for i in range(12) if raw[i] != code[i]],
            "lyapunov": lyap, "dimension": dim}


@mcp.tool()
async def find_attractors(count: int = 5, seed: int = 0) -> dict[str, Any]:
    """Search random codes for strange attractors and return the `count` best,
    ranked by Sprott's aesthetic sweet spot (F ~ 1.3, L ~ 0.1-0.3)."""
    count = max(1, min(count, 30))
    import numpy as np

    picks = await asyncio.to_thread(S.find_beautiful, count, np.random.default_rng(seed))
    return {"attractors": [{"code": c, "lyapunov": l, "dimension": d, "beauty": S.beauty(l, d)}
                           for c, l, d in picks]}


# ---------------------------------------------------------------------------
# Create tools (background jobs)
# ---------------------------------------------------------------------------

@mcp.tool()
async def create_still(code: str, format: str = "post", palette: str = "ember",
                       rotate: bool = False, bare: bool = False, headline: str | None = None,
                       quality: str = "final", color_mode: str = "palette",
                       wait_seconds: float = 40) -> dict[str, Any]:
    """Single feed image of an attractor with its code and L/F underneath.
    format: post (4:5) | portrait (3:4) | square. bare=True drops all text.
    color_mode: palette (density through the palette) | heat (black-red-yellow-white)
    | age (the shape colours itself rainbow over time) | speed (fast stretches stand out)."""
    return await _submit("still", P.still, dict(code=code, format=format, palette=palette,
                         rotate=rotate, bare=bare, headline=headline, quality=quality,
                         color_mode=color_mode), wait_seconds)


@mcp.tool()
async def create_name_post(name: str, format: str = "post", palette: str = "ice",
                           quality: str = "final", wait_seconds: float = 40) -> dict[str, Any]:
    """'Your name as a strange attractor' feed image: the name, its code (changed
    letters highlighted) and the shape. Good for replying to comments."""
    return await _submit("name", P.name_post, dict(name=name, format=format, palette=palette,
                         quality=quality), wait_seconds)


@mcp.tool()
async def create_poster(code: str, width_in: float = 16, height_in: float = 20, dpi: int = 300,
                        palette: str = "ember", with_code: bool = True, quality: str = "final",
                        wait_seconds: float = 40) -> dict[str, Any]:
    """Print-resolution PNG (default 16x20 in at 300 dpi = 4800x6000 px, max 60 MP)."""
    return await _submit("poster", P.poster, dict(code=code, width_in=width_in, height_in=height_in,
                         dpi=dpi, palette=palette, with_code=with_code, quality=quality), wait_seconds)


@mcp.tool()
async def create_morph_reel(codes: list[str], auto: int = 0, seed: int = 0, hold: float = 1.2,
                            move: float = 3.0, loop: bool = True, palette: str = "ember",
                            quality: str = "final", rich_audio: bool = False,
                            color_mode: str = "palette",
                            wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel morphing smoothly between attractors, with sonified audio.
    Pass 2+ codes, or one code and auto=N to build an N-attractor chain whose
    in-between frames never blow up or collapse. rich_audio=true adds a soft
    bass voice, a gentle pulse and longer reverb. color_mode as in create_still."""
    return await _submit("morph", P.morph, dict(codes=codes, auto=auto, seed=seed, hold=hold,
                         move=move, loop=loop, palette=palette, quality=quality,
                         rich_audio=rich_audio, color_mode=color_mode), wait_seconds)


@mcp.tool()
async def create_duet_reel(name_a: str, name_b: str, palette: str = "ember", seed: int = 0,
                           quality: str = "final", wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel morphing between two people's name-attractors and back ('A × B')."""
    return await _submit("duet", P.duet, dict(name_a=name_a, name_b=name_b, palette=palette,
                         seed=seed, quality=quality), wait_seconds)


@mcp.tool()
async def create_butterfly_reel(code: str, palette: str = "ember", quality: str = "final",
                                wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel of the butterfly effect: two points 0.000001 apart on the same
    attractor, followed step by step until they separate, with a distance plot.
    Audio: left ear follows one point, right ear the other."""
    return await _submit("butterfly", P.butterfly, dict(code=code, palette=palette,
                         quality=quality), wait_seconds)


@mcp.tool()
async def create_search_reel(seed: int = 0, palette: str = "ember", quality: str = "final",
                             wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel: random codes flash past labelled BLOWS UP / REPEATS / FIXED POINT
    until one is chaotic. Different seeds give different searches."""
    return await _submit("search", P.search_reel, dict(seed=seed, palette=palette,
                         quality=quality), wait_seconds)


@mcp.tool()
async def create_sweep_reel(code: str, position: int | None = None, seconds: float = 12.0,
                            palette: str = "ember", quality: str = "final",
                            wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel turning one coefficient (position 1-12, or auto) from order into
    chaos, with a live plot of the Lyapunov exponent."""
    return await _submit("sweep", P.sweep, dict(code=code, position=position, seconds=seconds,
                         palette=palette, quality=quality), wait_seconds)


@mcp.tool()
async def create_buildup_reel(code: str, seconds: float = 13.0, palette: str = "ember",
                              quality: str = "final", wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel drawing the attractor point by point, from 1 to millions."""
    return await _submit("buildup", P.buildup, dict(code=code, seconds=seconds, palette=palette,
                         quality=quality), wait_seconds)


@mcp.tool()
async def create_lorenz_reel(seconds: float = 12.0, palette: str = "ember",
                             quality: str = "final", spin: float = 0.5,
                             wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel: the Lorenz butterfly in 3D (sigma 10, rho 28, beta 8/3), the
    camera circling it slowly. Audio: the orbit's height as notes."""
    return await _submit("lorenz", P.lorenz_reel, dict(seconds=seconds, palette=palette,
                         quality=quality, spin=spin), wait_seconds)


@mcp.tool()
async def create_zoom_reel(code: str, palette: str = "ember", seconds: float = 12.0,
                           zoom: float = 16.0, quality: str = "final",
                           wait_seconds: float = 40) -> dict[str, Any]:
    """9:16 reel: a slow zoom into the densest fold of an attractor — new
    structure at every level, like a fractal zoom-dive."""
    return await _submit("zoom", P.zoom_dive, dict(code=code, palette=palette, seconds=seconds,
                         zoom=zoom, quality=quality), wait_seconds)


@mcp.tool()
async def create_map_still(family: str, format: str = "post", palette: str = "ember",
                           quality: str = "final", wait_seconds: float = 40) -> dict[str, Any]:
    """Single feed image of a non-Sprott map family: henon, ikeda, chirikov,
    de_jong, clifford or gumowski_mira. These have no 12-letter code."""
    return await _submit("map", P.map_still, dict(family=family, format=format, palette=palette,
                         quality=quality), wait_seconds)


@mcp.tool()
async def create_wallpaper(code: str, palette: str = "ember", quality: str = "final",
                           wait_seconds: float = 40) -> dict[str, Any]:
    """A 9:16 phone wallpaper (1080x1920 PNG) of an attractor, full-bleed."""
    return await _submit("wallpaper", P.wallpaper, dict(code=code, palette=palette,
                         quality=quality), wait_seconds)


@mcp.tool()
async def create_plotter_drawing(code: str, points: int = 4000,
                                 wait_seconds: float = 40) -> dict[str, Any]:
    """A pen-plotter drawing (SVG): one dot per orbit point (a discrete map's
    orbit hops, so stipple is the honest plotter form). Black on white, ready
    to plot or laser-cut."""
    return await _submit("plotter", P.plotter, dict(code=code, points=points), wait_seconds)


@mcp.tool()
async def create_mutation_carousel(code: str, format: str = "post", palette: str = "ember",
                                   seed: int = 0, quality: str = "final",
                                   wait_seconds: float = 40) -> dict[str, Any]:
    """Carousel (8 slides): the design, a 3x3 grid of one-letter neighbours (some
    blow up), five of them full-size, and the neighbour statistics."""
    return await _submit("mutations", P.mutation_carousel, dict(code=code, format=format,
                         palette=palette, seed=seed, quality=quality), wait_seconds)


@mcp.tool()
async def create_anatomy_carousel(code: str, format: str = "post", palette: str = "ember",
                                  quality: str = "final", wait_seconds: float = 40) -> dict[str, Any]:
    """Carousel (7 slides) explaining how a code becomes a shape: letters ->
    numbers -> equations -> first points -> 1,000 points -> millions -> L and F."""
    return await _submit("anatomy", P.anatomy_carousel, dict(code=code, format=format,
                         palette=palette, quality=quality), wait_seconds)


@mcp.tool()
async def create_palette_carousel(code: str, format: str = "post", palettes: list[str] | None = None,
                                  quality: str = "final", wait_seconds: float = 40) -> dict[str, Any]:
    """Carousel: the same attractor in each palette ('Which one?')."""
    return await _submit("palettes", P.palette_carousel, dict(code=code, format=format,
                         palettes=palettes, quality=quality), wait_seconds)


@mcp.tool()
async def create_daily_batch(days: int = 7, format: str = "post", seed: int = 0,
                             quality: str = "final", wait_seconds: float = 40) -> dict[str, Any]:
    """A batch of 'attractor of the day' posts (up to 30), each with its own
    caption, chosen for looks and skipping codes already in gallery.json."""
    days = max(1, min(days, 30))
    return await _submit("daily", P.daily_batch, dict(days=days, format=format, seed=seed,
                         quality=quality), wait_seconds)


# ---------------------------------------------------------------------------
# Jobs, outputs, previews
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_job(job_id: str, wait_seconds: float = 0) -> dict[str, Any]:
    """Status and (when done) result of a create_* job. Optionally wait up to
    `wait_seconds` for it to finish."""
    job = _jobs.get(job_id)
    if job is None:
        return {"error": f"no job {job_id}"}
    deadline = time.time() + min(max(wait_seconds, 0), 600)
    while job["status"] in ("queued", "running") and time.time() < deadline:
        await asyncio.sleep(0.5)
    return _view(job)


@mcp.tool()
def list_jobs() -> list[dict[str, Any]]:
    """All jobs from this session, newest first (without full results)."""
    return [{k: v for k, v in _view(j).items() if k != "result"}
            for j in sorted(_jobs.values(), key=lambda j: -j["queued_at"])]


@mcp.tool()
def list_outputs() -> list[dict[str, Any]]:
    """Every product folder in content/out/ with its kind, files and validation."""
    import json

    out = []
    for meta_path in sorted(P.OUT.glob("*/meta.json"), key=lambda p: -p.stat().st_mtime):
        meta = json.loads(meta_path.read_text())
        out.append({"folder": str(meta_path.parent), "kind": meta["kind"], "media": meta["media"],
                    "format": meta.get("format"), "files": meta["files"],
                    "validation": meta.get("validation")})
    return out


@mcp.tool()
def validate(folder: str) -> dict[str, Any]:
    """Re-check a product folder against Instagram specs (pixel size, ratio,
    JPEG, H.264/AAC, 30 fps, duration, slide count)."""
    problems = FM.validate_product(_inside_out(folder))
    return {"folder": folder, "ok": not problems, "problems": problems}


@mcp.tool()
def preview(path: str, at_seconds: float = 1.0, max_size: int = 720) -> Image:
    """A downscaled JPEG preview of an image, slide, poster or reel frame.
    `path` is a file from a result (or a folder: its first file). For reels,
    `at_seconds` picks the frame."""
    import imageio_ffmpeg

    p = _inside_out(path)
    if p.is_dir():
        import json

        meta = json.loads((p / "meta.json").read_text())
        p = p / meta["files"][0]
    if p.suffix == ".mp4":
        raw = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-ss", str(max(at_seconds, 0)),
             "-i", str(p), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True, check=True).stdout
        im = PILImage.open(io.BytesIO(raw))
    else:
        im = PILImage.open(p)
    im = im.convert("RGB")
    im.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return Image(data=buf.getvalue(), format="jpeg")


if __name__ == "__main__":
    mcp.run()
