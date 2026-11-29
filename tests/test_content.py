"""Tests for the Instagram content pipeline (content/) and its MCP server."""

import json

import numpy as np
import pytest

pytest.importorskip("PIL", reason="content group not installed (poetry install --with content)")

from PIL import Image

from app import engine
from content import formats as FM
from content import produce as P
from content import render as R
from content import search as S

CODE = "JESDOXQTHQCP"


# ---------------------------------------------------------------------------
# Search and maths
# ---------------------------------------------------------------------------

def test_name_to_code_repeats_and_maps_z():
    assert S.name_to_code("Amir") == "AMIRAMIRAMIR"
    assert S.name_to_code("Liz") == "LIYLIYLIYLIY"  # Z is off the 25-letter grid
    assert S.name_to_code("Jo-Ann 2") == "JOANNJOANNJO"
    with pytest.raises(ValueError):
        S.name_to_code("123")


def test_nearest_strange_passes_the_app_gate():
    code, lyap, dim = S.nearest_strange(S.name_to_code("Amir"))
    assert lyap >= engine.LYAPUNOV_ACCEPT_THRESHOLD
    assert dim >= engine.CORR_DIM_ACCEPT_THRESHOLD
    assert S.strangeness(code) is not None


def test_nearest_strange_keeps_an_already_strange_code():
    assert S.nearest_strange(CODE)[0] == CODE


def test_screen_lyapunov_agrees_with_engine():
    codes = [CODE, "TRCAVIMTPNHB"]
    fast = S.screen_lyapunov(codes, steps=11000, transient=1000)
    for code, l in zip(codes, fast):
        assert l == pytest.approx(engine.lyapunov(engine.decode(code)), abs=0.02)
    assert np.isnan(S.screen_lyapunov(["YYYYYYYYYYYY"])[0])  # diverges


def test_classify_covers_every_fate():
    assert S.classify(CODE)[0] == "strange"
    assert S.classify("YYYYYYYYYYYY")[0] == "diverges"
    # All-zero map sends every point to (0, 0): an exact fixed point, which
    # engine.lyapunov reports as None — it must not be mistaken for divergence.
    assert S.classify("MMMMMMMMMMMM")[0] == "fixed point"


def test_quad_matches_engine_step():
    a = engine.decode(CODE)
    x, y = R.quad(np.asarray(a), np.array([0.05]), np.array([0.05]))
    assert (x[0], y[0]) == pytest.approx(engine.step(0.05, 0.05, a))


def test_divergent_code_has_no_bounds():
    assert R.bounds(engine.decode("YYYYYYYYYYYY")) is None
    assert R.survival(engine.decode("YYYYYYYYYYYY")) == 0.0


def test_sweep_starts_ordered_and_ends_chaotic():
    sw = S.find_sweep(CODE)
    k = len(sw.lyap) // 3
    chaotic = sw.lyap > engine.LYAPUNOV_ACCEPT_THRESHOLD
    assert chaotic[-k:].mean() >= chaotic[:k].mean()
    assert np.all(np.isfinite(sw.lyap))  # the whole slider range stays bounded


def test_transit_labels_never_name_a_shape_before_it_forms():
    # Mid-flight neither code is shown; the destination only appears once the
    # eased motion is most of the way there.
    assert P.transit_fade(0.0) == (1.0, 0.0)
    assert P.transit_fade(0.5) == (0.0, 0.0)
    assert P.transit_fade(1.0) == (0.0, 1.0)
    for t in np.linspace(0, 1, 101):
        _, to_alpha = P.transit_fade(t)
        if to_alpha > 0:
            assert P._ease(t) > 0.78


def test_equations_text():
    ex, ey = P.equations(engine.decode(CODE))
    assert ex == "new x = −0.3 − 0.8x + 0.6x² − 0.9xy + 0.2y + 1.1y²"
    assert ey.startswith("new y = 0.4 + 0.7x")


# ---------------------------------------------------------------------------
# Layout safety
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(FM.FORMATS))
def test_layout_stays_inside_canvas_and_safe_zones(name):
    s = FM.spec(name)
    for head in (False, True):
        for panel in (False, True):
            box = s.art_box(head, panel)
            assert 0 <= box.x0 < box.x1 <= s.width and 0 <= box.y0 < box.y1 <= s.height
    assert s.code_y < s.stats_y < s.height
    if name == "reel":
        # All text clears Instagram's reel UI: top ~250 px, bottom ~420 px.
        for y in (s.head_y, s.panel[0], s.panel[1], s.code_y, s.stats_y):
            assert 250 <= y <= 1500
        # The profile grid shows the centred 3:4 crop (y 240..1680).
        assert s.art_top >= 240 and s.art_bottom <= 1680
    else:
        # A 4:5 or 1:1 post is cropped to 3:4 on the grid: ~34 px per side for 4:5.
        assert s.side >= 40


def test_still_render_lights_the_art_box_only():
    s = FM.spec("post")
    coeffs = engine.decode(CODE)
    rgb, _ = R.draw_attractor(coeffs, s, s.art_box(), "ember", 200_000)
    assert rgb.shape == (1350, 1080, 3)
    assert rgb[: s.art_bottom].max() > 200  # the attractor is drawn...
    assert rgb[s.art_bottom + 5:].max() == 0  # ...and stays out of the caption band


# ---------------------------------------------------------------------------
# Products: real files, checked against Instagram specs
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _tmp_out(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT", tmp_path)


@pytest.mark.parametrize("fmt,size", [("post", (1080, 1350)), ("portrait", (1080, 1440)),
                                      ("square", (1080, 1080))])
def test_still_sizes(fmt, size):
    prod = P.still(CODE, format=fmt, quality="draft")
    assert prod.problems == []
    with Image.open(f"{prod.folder}/image.jpg") as im:
        assert im.size == size and im.format == "JPEG"
    meta = json.loads(open(f"{prod.folder}/meta.json").read())
    assert meta["validation"] == "ok" and meta["code"] == CODE


def test_still_rejects_reel_format():
    with pytest.raises(ValueError):
        P.still(CODE, format="reel", quality="draft")


def test_carousel_slides_share_one_size():
    prod = P.palette_carousel(CODE, format="post", palettes=["ember", "ice"], quality="draft")
    assert prod.problems == []
    sizes = {Image.open(f"{prod.folder}/{f}").size for f in prod.files}
    assert sizes == {(1080, 1350)}


def test_mutation_carousel_is_valid():
    prod = P.mutation_carousel(CODE, format="square", quality="draft")
    assert prod.problems == []
    assert 2 <= len(prod.files) <= FM.CAROUSEL_MAX_SLIDES
    assert all(Image.open(f"{prod.folder}/{f}").size == (1080, 1080) for f in prod.files)


def test_reel_is_instagram_ready():
    prod = P.buildup(CODE, seconds=5.5, quality="draft")
    assert prod.problems == []  # H.264, yuv420p, 1080x1920, 30 fps, AAC, 3-90 s
    info = FM._probe_video(__import__("pathlib").Path(prod.folder) / prod.files[0])
    assert info["duration"] == pytest.approx(5.5, abs=0.1)


def test_validator_catches_wrong_size(tmp_path):
    prod = P.still(CODE, quality="draft")
    path = f"{prod.folder}/image.jpg"
    Image.open(path).resize((1080, 1080)).save(path, "JPEG")
    from pathlib import Path

    problems = FM.validate_product(Path(prod.folder))
    assert any("expected 1080x1350" in p for p in problems)
