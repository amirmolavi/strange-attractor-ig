"""Tests for the richer-content branch: audio, colour modes, Lorenz, maps,
zoom dives, wallpapers and plotter exports."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PIL", reason="content group not installed (poetry install --with content)")

from content import audio as A
from content import formats as FM


# ---------------------------------------------------------------------------
# Item 1: richer sonification
# ---------------------------------------------------------------------------

def _low_band_energy(samples: np.ndarray, lo: float = 40.0, hi: float = 80.0) -> float:
    """Energy in a frequency band of the (mono) mix, via FFT."""
    mono = samples[:, 0]
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), 1 / A.RATE)
    band = (freqs >= lo) & (freqs <= hi)
    return float((spec[band] ** 2).sum())


def test_bass_voice_is_low_and_long():
    v = A._voice(A.Note(0.0, 0.0, 0.0, 0.2, 1.8, "bass"))
    assert v.shape == (int(1.8 * A.RATE),)
    assert np.max(np.abs(v)) > 0.05
    spec = np.abs(np.fft.rfft(v * np.hanning(len(v))))
    freqs = np.fft.rfftfreq(len(v), 1 / A.RATE)
    peak = freqs[int(np.argmax(spec))]
    assert 40.0 <= peak <= 130.0  # 55 Hz root or its 110 Hz octave
    # Still ringing after half a second (long decay, not a tap).
    assert np.max(np.abs(v[int(0.5 * A.RATE):])) > 0.02


def test_pulse_voice_is_short_and_soft():
    v = A._voice(A.Note(0.0, 0.0, 0.0, 0.07, 0.3, "pulse"))
    assert v.shape == (int(0.3 * A.RATE),)
    # Almost gone by 0.25 s.
    tail = np.max(np.abs(v[int(0.25 * A.RATE):]))
    assert tail < 0.3 * np.max(np.abs(v))


def test_rich_notes_adds_bass_and_pulse():
    base = [A.Note(0.0, 0.5, 0.0, 0.2, 0.9)]
    notes = A.rich_notes(base, 4.0)
    kinds = [n.kind for n in notes]
    assert kinds[0] == "pluck"  # the melody is untouched and first
    assert kinds.count("bass") == 2  # every 2.0 s over 4 s
    assert kinds.count("pulse") == 8  # every 0.5 s over 4 s
    assert all(n.t < 4.0 for n in notes)


def test_rich_synth_has_more_low_end_than_plain():
    melody = [A.Note(t, 0.5 + 0.1 * (t % 2), 0.0, 0.2, 0.9) for t in np.arange(0, 4, 0.2)]
    plain = A.synth(melody, 4.0, drone=False)
    rich = A.synth(melody, 4.0, drone=False, rich=True)
    assert plain.shape == rich.shape == (int(4.0 * A.RATE), 2)
    assert np.max(np.abs(rich)) <= 1.0
    assert _low_band_energy(rich) > 3 * _low_band_energy(plain)


def test_plain_synth_is_unchanged_by_default():
    melody = [A.Note(0.0, 0.5, 0.0, 0.2, 0.9), A.Note(0.5, 0.7, 0.0, 0.2, 0.9)]
    out = A.synth(melody, 2.0)
    assert out.shape == (int(2.0 * A.RATE), 2)
    assert out.dtype == np.float64
    assert np.max(np.abs(out)) <= 1.0
    # The first 20 ms fade in from silence (no click at the loop point).
    assert np.max(np.abs(out[: int(0.005 * A.RATE)])) < 0.05


def test_longer_echo_rings_longer():
    x = np.zeros((int(2.0 * A.RATE), 2))
    x[0] = 1.0
    short = A._echo(x)  # defaults: delay 0.27, feedback 0.32, taps 5
    long = A._echo(x, delay=0.31, feedback=0.38, taps=8)
    # After the short echo has fully decayed, the long one still rings.
    tail = slice(int(1.6 * A.RATE), int(2.0 * A.RATE))
    assert np.max(np.abs(long[tail])) > np.max(np.abs(short[tail]))


# ---------------------------------------------------------------------------
# Item 2: colour by a real property
# ---------------------------------------------------------------------------

from app import engine
from content import produce as P
from content import render as R

CODE = "JESDOXQTHQCP"


def _tiny_canvas(weights: bool = False) -> R.Canvas:
    view = R.View(cx=0.0, cy=0.0, scale=10.0, px=20.0, py=20.0)
    return R.Canvas(40, 40, view, weights=weights)


def test_canvas_weights_accumulate():
    c = _tiny_canvas(weights=True)
    xs = np.array([0.0, 0.0, 1.0])
    ys = np.array([0.0, 0.0, 1.0])
    c.add(xs, ys, weights=np.array([1.0, 2.0, 5.0]))
    assert c.wsum is not None
    assert c.wsum.sum() == pytest.approx(8.0)
    assert c.counts.sum() == 3.0


def test_canvas_weights_need_opt_in():
    c = _tiny_canvas(weights=False)
    with pytest.raises(ValueError):
        c.add(np.array([0.0]), np.array([0.0]), weights=np.array([1.0]))


def test_fill_weighted_age_grows_with_steps():
    coeffs = engine.decode(CODE)
    c = _tiny_canvas(weights=True)
    orbits = R.Orbits(coeffs, seeds=64, transient=100)
    c.fill_weighted(orbits, 6400, "age", chunk_steps=64)
    assert c.wsum is not None and c.wsum.max() > 0
    # Later steps carry larger weights than early ones.
    assert c.wsum.max() >= 50


def test_fill_weighted_speed_is_nonnegative_and_varies():
    coeffs = engine.decode(CODE)
    c = _tiny_canvas(weights=True)
    orbits = R.Orbits(coeffs, seeds=64, transient=100)
    c.fill_weighted(orbits, 6400, "speed", chunk_steps=64)
    assert c.wsum is not None
    assert c.wsum.min() >= 0
    assert c.wsum.max() > c.wsum.min()


def test_shade_mode_heat_goes_black_to_white():
    c = _tiny_canvas()
    c.counts[20 * 40 + 20] = 1000.0  # one very dense pixel
    rgb = c.shade_mode("heat")
    assert rgb.shape == (40, 40, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[0, 0]) == (0, 0, 0)  # empty stays black
    assert rgb[20, 20].max() > 200  # densest burns near-white


def test_shade_mode_age_needs_weights():
    c = _tiny_canvas(weights=False)
    c.counts[20 * 40 + 20] = 10.0
    with pytest.raises(ValueError):
        c.shade_mode("age")


def test_shade_mode_age_uses_the_weights():
    c = _tiny_canvas(weights=True)
    c.counts[:] = 0
    # Two lit pixels with very different ages: hues must differ.
    c.counts[10 * 40 + 10] = 5.0
    c.counts[30 * 40 + 30] = 5.0
    c.wsum[10 * 40 + 10] = 5.0  # young
    c.wsum[30 * 40 + 30] = 500.0  # old
    rgb = c.shade_mode("age")
    assert not np.array_equal(rgb[10, 10], rgb[30, 30])


@pytest.mark.parametrize("mode", ["age", "speed", "heat"])
def test_draw_attractor_color_modes_differ_from_palette(mode):
    from content.formats import spec as _spec

    s = _spec("square")
    coeffs = engine.decode(CODE)
    base, _ = R.draw_attractor(coeffs, s, s.art_box(), "ember", 200_000)
    other, _ = R.draw_attractor(coeffs, s, s.art_box(), "ember", 200_000, color_mode=mode)
    assert other.shape == base.shape
    assert other.max() > 100  # something is drawn
    assert not np.array_equal(other, base)


def test_still_with_color_mode_validates():
    prod = P.still(CODE, format="square", quality="draft", color_mode="age")
    assert prod.problems == []
    assert prod.meta["color_mode"] == "age"


def test_unknown_color_mode_rejected():
    with pytest.raises(ValueError):
        P.still(CODE, quality="draft", color_mode="rainbow")


def test_color_mode_still_gets_its_own_folder():
    base = P.still(CODE, format="square", quality="draft")
    age = P.still(CODE, format="square", quality="draft", color_mode="age")
    assert base.folder != age.folder
    assert age.folder.endswith("-age")
    assert (f"{base.folder}/image.jpg") and (f"{age.folder}/image.jpg")


def test_rich_morph_gets_its_own_folder():
    plain = P.morph([CODE, "JESDOXQTHRCP"], palette="ember", quality="draft",
                    hold=0.5, move=1.0)
    rich = P.morph([CODE, "JESDOXQTHRCP"], palette="ember", quality="draft",
                   hold=0.5, move=1.0, rich_audio=True)
    assert plain.folder != rich.folder
    assert rich.folder.endswith("-rich")
    assert rich.meta["rich_audio"] is True and plain.meta["rich_audio"] is False


# ---------------------------------------------------------------------------
# Item 3: 3D Lorenz
# ---------------------------------------------------------------------------

from content import lorenz as LZ


def test_lorenz_fixed_points_are_equilibria():
    for fp in LZ.fixed_points():
        assert np.max(np.abs(LZ.lorenz_deriv(fp))) < 1e-9


def test_lorenz_rk4_agrees_with_tiny_euler_steps():
    state = np.array([1.0, 1.0, 20.0])
    rk4 = LZ.lorenz_step(state, 0.01)
    euler = state.copy()
    for _ in range(1000):
        euler = euler + 1e-5 * LZ.lorenz_deriv(euler)
    assert np.max(np.abs(rk4 - euler)) < 1e-3


def test_lorenz_orbit_stays_bounded_and_spread_out():
    pts = LZ.lorenz_orbit(20_000)
    assert pts.shape == (20_000, 3)
    assert np.all(np.isfinite(pts))
    assert np.abs(pts[:, 0]).max() < 50 and pts[:, 2].min() > 0 and pts[:, 2].max() < 60
    assert pts[:, 0].std() > 1 and pts[:, 2].std() > 1  # both lobes visited
    # It switches lobes: x changes sign many times.
    assert int(np.sum(np.diff(np.sign(pts[:, 0])) != 0)) > 100


def test_lorenz_orbit_is_deterministic():
    a = LZ.lorenz_orbit(1000)
    b = LZ.lorenz_orbit(1000)
    assert np.array_equal(a, b)


def test_project_rotation_preserves_distances():
    pts = LZ.lorenz_orbit(500)
    u0, v0, _ = LZ.project(pts, 0.0, tilt=0.0)
    u1, v1, _ = LZ.project(pts, 1.3, tilt=0.0)
    d0 = np.hypot(u0 - u0[0], v0 - v0[0])
    d1 = np.hypot(u1 - u1[0], v1 - v1[0])
    assert np.allclose(d0, d1, rtol=1e-9)


def test_union_bounds_cover_every_angle():
    pts = LZ.lorenz_orbit(5000)
    b = LZ.union_bounds(pts)
    for k in range(8):
        u, v, _ = LZ.project(pts, 2 * np.pi * k / 8)
        assert u.min() >= b[0] and u.max() <= b[1]
        assert v.min() >= b[2] and v.max() <= b[3]


def test_lorenz_reel_validates():
    prod = P.lorenz_reel(seconds=4.0, palette="ember", quality="draft")
    assert prod.problems == []
    assert prod.meta["system"] == "lorenz"
    info = FM._probe_video(__import__("pathlib").Path(prod.folder) / prod.files[0])
    assert info["duration"] == pytest.approx(4.0, abs=0.1)


# ---------------------------------------------------------------------------
# Item 4: new 2D map families
# ---------------------------------------------------------------------------

from content import maps as M


@pytest.mark.parametrize("family", list(M.MAPS))
def test_map_sample_is_bounded_and_spread_out(family):
    xs, ys = M.sample_map(family, seeds=256, steps=5000, transient=500)
    ok = np.isfinite(xs) & np.isfinite(ys)
    assert ok.mean() > 0.95  # essentially nothing diverges
    assert xs[ok].std() > 0.05 and ys[ok].std() > 0.05  # not a point or a line


def test_map_sample_is_deterministic():
    a = M.sample_map("henon", seeds=64, steps=200)
    b = M.sample_map("henon", seeds=64, steps=200)
    assert np.array_equal(np.nan_to_num(a[0]), np.nan_to_num(b[0]))


def test_map_bounds_exist():
    for family in M.MAPS:
        b = M.map_bounds(family)
        assert b is not None and b[1] > b[0] and b[3] > b[2]


def test_unknown_map_rejected():
    with pytest.raises(ValueError):
        M.sample_map("lorenz")


@pytest.mark.parametrize("family", list(M.MAPS))
def test_map_still_validates(family):
    prod = P.map_still(family, format="square", quality="draft")
    assert prod.problems == []
    assert prod.meta["family"] == family
    with Image.open(f"{prod.folder}/image.jpg") as im:
        assert im.size == (1080, 1080)
        assert np.asarray(im).max() > 100  # something is drawn


# ---------------------------------------------------------------------------
# Item 5: fractal zoom-dive reel
# ---------------------------------------------------------------------------

def test_dense_centre_is_inside_the_attractor():
    coeffs = engine.decode(CODE)
    cx, cy = P._dense_centre(coeffs)
    b = R.bounds(coeffs)
    assert b[0] <= cx <= b[1] and b[2] <= cy <= b[3]


def test_zoom_views_interpolate_scale_and_glide_to_the_fold():
    from content.formats import spec as _spec

    s = _spec("reel")
    views = P._zoom_views(CODE, s.art_box(headline=True, panel=True), seconds=4.0, zoom=16.0)
    assert len(views) == 4 * 30
    scales = [v.scale for v in views]
    assert scales == sorted(scales)  # monotonic zoom-in
    assert scales[-1] == pytest.approx(scales[0] * 16.0)
    # Starts on the whole shape, ends on the densest fold.
    coeffs = engine.decode(CODE)
    b = R.bounds(coeffs)
    assert (views[0].cx, views[0].cy) == pytest.approx((0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])))
    cx, cy = P._dense_centre(coeffs)
    assert (views[-1].cx, views[-1].cy) == pytest.approx((cx, cy))
    # The centre stops moving after the first third.
    assert views[len(views) // 2].cx == views[-1].cx and views[len(views) // 2].cy == views[-1].cy


def test_exposure_ref_is_stable():
    coeffs = engine.decode(CODE)
    s = FM.spec("reel")
    b = R.bounds(coeffs)
    view = R.fit_view(b, s.art_box())
    c1 = R.Canvas(s.width, s.height, view)
    c1.fill(R.Orbits(coeffs, seeds=4096), 200_000)
    c2 = R.Canvas(s.width, s.height, view)
    c2.fill(R.Orbits(coeffs, seeds=4096), 200_000)
    assert c1.exposure_ref() == pytest.approx(c2.exposure_ref(), rel=0.05)


def test_zoom_dive_validates():
    prod = P.zoom_dive(CODE, palette="ember", seconds=4.0, zoom=8.0, quality="draft")
    assert prod.problems == []
    assert prod.meta["zoom"] == 8.0
    info = FM._probe_video(__import__("pathlib").Path(prod.folder) / prod.files[0])
    assert info["duration"] == pytest.approx(4.0, abs=0.1)


# ---------------------------------------------------------------------------
# Item 6: beyond the screen — poster, wallpaper, plotter
# ---------------------------------------------------------------------------

from content import plotter as PL


def test_poster_validates_at_small_size():
    prod = P.poster(CODE, 8, 10, 100, quality="draft")
    assert prod.problems == []
    assert prod.meta["pixels"] == [800, 1000]
    with Image.open(f"{prod.folder}/poster.png") as im:
        assert im.size == (800, 1000) and im.format == "PNG"


def test_wallpaper_is_9_16_png():
    prod = P.wallpaper(CODE, palette="ice", quality="draft")
    assert prod.problems == []
    assert prod.meta["pixels"] == [1080, 1920]
    with Image.open(f"{prod.folder}/wallpaper.png") as im:
        assert im.size == (1080, 1920) and im.format == "PNG"
        assert np.asarray(im).max() > 100  # something is drawn


def test_plotter_dots_cover_the_page():
    import xml.etree.ElementTree as ET

    coeffs = engine.decode(CODE)
    pts = PL.orbit_points(coeffs, points=4000)
    assert pts.shape == (4000, 2)
    assert pts[:, 0].min() >= 60 and pts[:, 0].max() <= 1020  # inside the margins
    assert pts[:, 1].min() >= 60 and pts[:, 1].max() <= 1290
    assert pts[:, 0].std() > 50 and pts[:, 1].std() > 50  # spread, not a point


def test_plotter_svg_is_valid_xml_with_dots():
    import xml.etree.ElementTree as ET

    prod = P.plotter(CODE, points=4000)
    assert prod.problems == []
    svg = open(f"{prod.folder}/drawing.svg").read()
    root = ET.fromstring(svg)
    ns = {"s": "http://www.w3.org/2000/svg"}
    dots = root.findall(".//s:circle", ns)
    assert len(dots) == prod.meta["dots"] == 4000
    assert CODE in svg  # the code rides along as a comment
