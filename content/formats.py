"""Instagram output formats, layouts, and a validator that checks real files.

Choices (checked against 2026 guides, Nov 2026):

* Feed posts and carousels default to 4:5 (1080x1350). The app also keeps 3:4
  (1080x1440) since 2025, but Meta's publishing API still caps feed images at
  4:5, and anything posted through an MCP client is likely to go via that API.
  3:4 is offered as "portrait" for posting by hand.
* Carousel slides all share one size (Instagram crops every slide to the
  first slide's ratio). We cap at 10 slides: the app allows 20, the API 10.
* Reels are 1080x1920 (9:16), H.264 + AAC, 30 fps.
* The profile grid shows a centred 3:4 crop. For a 4:5 post that trims ~34 px
  per side; for a reel it keeps y = 240..1680. Layouts keep key content inside.
* Reel UI overlays: guides vary (top ~108-270 px, bottom ~250-340 px organic,
  ~670 px for ads, right ~120 px for the buttons). We keep all text inside
  y = 250..1500 and x = 80..960, which clears every organic estimate.
* Images are written as JPEG (sRGB, quality 95): the publishing API takes
  JPEG only. Posters are PNG, since they go to print, not Instagram.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(frozen=True)
class Spec:
    """A canvas size plus where things go on it (all in pixels)."""

    name: str
    width: int
    height: int
    kind: str  # "image" or "video"
    note: str
    head_y: int  # headline centre
    art_top: int  # art box top without / with a headline
    art_top_head: int
    art_bottom: int  # art box bottom without / with a data panel
    art_bottom_panel: int
    panel: tuple[int, int]  # data panel (counters, plots) y range
    code_y: int
    stats_y: int
    side: int  # horizontal margin for art and text

    @property
    def ratio(self) -> str:
        from math import gcd

        g = gcd(self.width, self.height)
        return f"{self.width // g}:{self.height // g}"

    def art_box(self, headline: bool = False, panel: bool = False) -> Box:
        return Box(
            self.side,
            self.art_top_head if headline else self.art_top,
            self.width - self.side,
            self.art_bottom_panel if panel else self.art_bottom,
        )

    def panel_box(self) -> Box:
        return Box(self.side, self.panel[0], self.width - self.side, self.panel[1])


FORMATS: dict[str, Spec] = {
    "reel": Spec(
        "reel", 1080, 1920, "video",
        "Reel / Story, 9:16. Text kept in y 250-1500, x 80-960 (clear of Instagram UI).",
        head_y=330, art_top=290, art_top_head=410, art_bottom=1250, art_bottom_panel=1180,
        panel=(1200, 1300), code_y=1355, stats_y=1420, side=80,
    ),
    "post": Spec(
        "post", 1080, 1350, "image",
        "Feed post / carousel, 4:5. Default: the largest ratio the publishing API accepts.",
        head_y=95, art_top=45, art_top_head=165, art_bottom=1120, art_bottom_panel=1010,
        panel=(1030, 1110), code_y=1180, stats_y=1245, side=60,
    ),
    "portrait": Spec(
        "portrait", 1080, 1440, "image",
        "Feed post, 3:4. Matches the profile grid exactly; in-app posting only (API caps at 4:5).",
        head_y=100, art_top=50, art_top_head=175, art_bottom=1200, art_bottom_panel=1090,
        panel=(1110, 1195), code_y=1265, stats_y=1335, side=60,
    ),
    "square": Spec(
        "square", 1080, 1080, "image",
        "Feed post / carousel, 1:1.",
        head_y=80, art_top=40, art_top_head=140, art_bottom=870, art_bottom_panel=770,
        panel=(785, 860), code_y=920, stats_y=980, side=60,
    ),
}

IMAGE_FORMATS = [k for k, s in FORMATS.items() if s.kind == "image"]
CAROUSEL_MAX_SLIDES = 10
REEL_FPS = 30
REEL_MIN_SECONDS, REEL_MAX_SECONDS = 3.0, 90.0


def spec(name: str) -> Spec:
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown format {name!r}; choose from {', '.join(FORMATS)}") from None


def describe() -> list[dict]:
    """Format table for humans and MCP clients."""
    return [
        {"name": s.name, "width": s.width, "height": s.height, "ratio": s.ratio,
         "kind": s.kind, "note": s.note}
        for s in FORMATS.values()
    ]


# ---------------------------------------------------------------------------
# Validation of finished files
# ---------------------------------------------------------------------------

def _probe_video(path: Path) -> dict:
    """Read stream info with the bundled ffmpeg (there is no ffprobe in it)."""
    import imageio_ffmpeg

    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True).stderr
    info: dict = {"video": None, "audio": None, "duration": None}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("Duration:"):
            h, m, s = line.split(",")[0].split()[1].split(":")
            info["duration"] = int(h) * 3600 + int(m) * 60 + float(s)
        elif "Video:" in line:
            info["video"] = line
        elif "Audio:" in line:
            info["audio"] = line
    return info


def validate_image(path: Path, fmt: str) -> list[str]:
    s = spec(fmt)
    problems = []
    with Image.open(path) as im:
        if im.size != (s.width, s.height):
            problems.append(f"{path.name}: {im.size[0]}x{im.size[1]}, expected {s.width}x{s.height}")
        if im.mode != "RGB":
            problems.append(f"{path.name}: mode {im.mode}, expected RGB")
        if im.format != "JPEG":
            problems.append(f"{path.name}: {im.format}, expected JPEG (the publishing API is JPEG-only)")
    return problems


def validate_reel(path: Path) -> list[str]:
    info = _probe_video(path)
    problems = []
    v = info["video"] or ""
    if "h264" not in v:
        problems.append(f"{path.name}: video codec is not H.264")
    if "yuv420p" not in v:
        problems.append(f"{path.name}: pixel format is not yuv420p")
    if "1080x1920" not in v:
        problems.append(f"{path.name}: not 1080x1920")
    if f" {REEL_FPS} fps" not in v:
        problems.append(f"{path.name}: not {REEL_FPS} fps")
    if not info["audio"] or "aac" not in info["audio"]:
        problems.append(f"{path.name}: no AAC audio track")
    d = info["duration"]
    if d is None or not REEL_MIN_SECONDS <= d <= REEL_MAX_SECONDS:
        problems.append(f"{path.name}: duration {d}s outside {REEL_MIN_SECONDS}-{REEL_MAX_SECONDS}s")
    return problems


def validate_product(folder: Path) -> list[str]:
    """Check everything in a product folder against its declared kind and format."""
    meta = json.loads((folder / "meta.json").read_text())
    kind, fmt, files = meta["kind"], meta.get("format"), [folder / f for f in meta["files"]]
    problems: list[str] = []
    if not (folder / "caption.txt").exists():
        problems.append("caption.txt missing")
    for f in files:
        if not f.exists():
            problems.append(f"{f.name}: missing")
    if problems:
        return problems
    if meta["media"] == "reel":
        for f in files:
            problems += validate_reel(f)
    elif meta["media"] in ("image", "carousel", "batch"):
        for f in files:
            problems += validate_image(f, fmt)
        if meta["media"] == "carousel" and not 2 <= len(files) <= CAROUSEL_MAX_SLIDES:
            problems.append(f"carousel has {len(files)} slides; must be 2-{CAROUSEL_MAX_SLIDES}")
    elif meta["media"] == "print":
        for f in files:
            with Image.open(f) as im:
                if im.size != tuple(meta["pixels"]):
                    problems.append(f"{f.name}: {im.size}, expected {tuple(meta['pixels'])}")
    return problems


def spec_dict(name: str) -> dict:
    return asdict(spec(name))
