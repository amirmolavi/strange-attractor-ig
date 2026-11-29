# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Early-stage. The only content so far is `paper/paper203.pdf` — J. C. Sprott, *"Automatic Generation of Strange Attractors"* (Computers & Graphics, Vol. 17, No. 3, 1993). There is no source code yet — when scaffolding, you are establishing the conventions, not following existing ones.

## Plan

Build a **FastAPI + Plotly web app** that reproduces Sprott (1993): search for 2D quadratic strange attractors, identify them by their 12-letter code, and render them interactively in the browser.

- **Dependency management: Poetry, not uv.** Use `poetry add`, `poetry install`, `poetry run`. Do not introduce `uv`.
- **Intended layout:**
  - `app/engine.py` — the math: the quadratic map iteration, Lyapunov-exponent computation, the search loop, and A–Y encode/decode. Pure functions, no web concerns.
  - `app/models.py` — Pydantic models for request/response payloads (coefficients, codes, point sets, exponents).
  - `app/main.py` — the FastAPI app: endpoints that drive `engine.py` and serve the static UI.
  - `app/static/index.html` — the Plotly front end that calls the API and plots the attractor.

Keep `engine.py` framework-free so the math is testable in isolation; `main.py` is a thin layer over it.

- **`content/`** — Instagram content pipeline, separate from the web app (Poetry group `content`: Pillow + imageio-ffmpeg's bundled ffmpeg).
  - `formats.py` — single source of truth for sizes, layout boxes, safe zones and the validator. Posts/carousels default to 4:5 (1080×1350, the max the publishing API accepts); `portrait` 3:4 and `square` also offered; reels 1080×1920 H.264+AAC 30 fps with text kept in y 250–1500. Images are JPEG (API is JPEG-only); carousels ≤10 slides.
  - `render.py` — vectorised orbit sampling, log-density shading, text (`Painter`), video writer with audio mux. `audio.py` — sonification (orbit x → pentatonic pitch, y → pan).
  - `search.py` — fates (`classify`), aesthetic ranking (`beauty`, from the paper's survey), morph chains, sweeps, name→code, lattice bridging between codes.
  - `produce.py` — every product (still, name, poster, morph, duet, butterfly, search, sweep, buildup, mutation/anatomy/palette carousels, daily batch). Each writes `content/out/<kind>-<slug>/` with media + `caption.txt` + `meta.json` and validates it. Producers must not print (MCP stdout); progress goes to `log`.
  - `make.py` — CLI (`poetry run python -m content.make <cmd> ...`; `--quality draft` for fast previews).
  - Final verdicts on any code go through `engine`'s gate; the vectorised Lyapunov screen is only a pre-filter. Content passes `seed=0` to `engine.correlation_dimension` so F — and therefore name→code results — are repeatable.
  - Morph paths must avoid divergent maps (black frames) and long periodic windows (dim frames). Unrelated codes are often separated by non-chaotic regions; duets bridge via a chaotic lattice walk and fall back to a point-cloud ("particles") transition when none exists.
- **`mcp_servers/attractor_content.py`** — MCP server over `content.produce` (registered in `.mcp.json`). `create_*` tools run as background jobs (wait `wait_seconds`, else return `job_id` for `get_job`) because reels exceed typical 60 s client timeouts. `preview` returns a JPEG thumbnail; file access is confined to `content/out/`.

## What the app implements (from the paper)

The core is a 2D iterated quadratic map searched for chaotic (strange attractor) solutions. Any implementation revolves around four pieces that must stay mutually consistent:

**1. The map** — advance `(x, y)` with two coupled quadratic equations sharing 12 coefficients `a1…a12`:
```
x' = a1 + a2·x + a3·x² + a4·x·y + a5·y + a6·y²
y' = a7 + a8·x + a9·x² + a10·x·y + a11·y + a12·y²
```
First 6 coefficients drive `x`, last 6 drive `y`. Start at `(x0, y0) = (0.05, 0.05)`; discard the initial transient (~100–1000 iterates) before plotting.

**2. Chaos detection via the largest Lyapunov exponent `L`** (in bits/iteration). Run a second "test" point offset by `d0 = 1e-6` alongside the main orbit; each iteration advance both, measure separation `d`, accumulate the log growth, then **renormalize** the test point back to distance `d0` along the separation direction (prevents saturation at attractor scale). `L = (1/ln2) · Σ log(d/d0) / N` (`1/ln2 = 1.442695`, nats→bits). Since the map is analytic, the tangent-space (Jacobian) method is preferred over two-trajectory for accuracy — see "Verified math decisions" below.

> ⚠️ **Factor-of-2 bug in the paper's BASIC listing.** The Appendix accumulates `LSUM += LOG(DF)` where `DF = (d/d0)²` (squared ratio), so as written it computes **twice** the true exponent. Use **one** power of the ratio. The constant `0.721347` in the listing pairs with the squared accumulation; for the correct single-power `Σ ln(d/d0)/N` use `1.442695`, or if accumulating the squared ratio use `0.360674` — never `0.721347` on a single-power sum.

**3. Search loop** — random coefficients → iterate ~11,000 steps → reject if `|x|+|y| > 1e6` (diverged) or `L < 0.005` after 100+ iterations (fixed point / limit cycle); otherwise accept. Only ~1.6% of random coefficient sets are chaotic.

**4. The 12-letter A–Y code** — the lossless identity of an attractor. Each coefficient is quantized to one of 25 values spaced `0.1` over `[-1.2, +1.2]`, mapped to a capital letter (`A = -1.2`, `M = 0.0`, `Y = +1.2`). Coefficients are *always* generated on this grid (`0.1*(INT(25*RND) - 12)`), which is what makes the code lossless.
```
encode: chr(65 + round((a + 1.2) / 0.1))      # per coefficient, a1…a12
decode: ((ord(char) - 65) * 0.1) - 1.2
```
Figure codes in the paper are prefixed with `E` to denote a 2D quadratic map (e.g. `ECVQKGHQTPHTE`); the 12 letters after the prefix are the coefficients.

## Verified math decisions (physicist review)

Confirmed before coding; preserve these in `engine.py`:

- **Lyapunov method:** prefer the analytic **Jacobian / tangent-space** method (no `d0`, no finite-difference curvature bias) over two-trajectory; renormalize the tangent vector **every step**. Two-trajectory with `d0 = 1e-6` is acceptable and matches the paper bit-for-bit if exact replication is wanted. The Jacobian is:
  ```
  J = [ a2 + 2·a3·x + a4·y ,   a4·x + a5 + 2·a6·y ]
      [ a8 + 2·a9·x + a10·y ,  a10·x + a11 + 2·a12·y ]
  ```
- **Exponent unit & scale:** bits/iteration via one power of the growth ratio (see the factor-of-2 warning above). Whatever scale you adopt, scale the thresholds to match.
- **Acceptance gate (genuine strange attractor):** `L` is the load-bearing test, not `F`. Accept only if **bounded** (`|x|+|y| < 1e6`) AND `L` is *meaningfully* positive — floor `L > 0.005` on the paper's scale (`> 0.0025` on the corrected single-power scale). A bare `L > 0` is wrong: finite-N noise scatters true-zero exponents (limit cycles, quasiperiodic orbits) slightly positive.
- **Correlation dimension `F` is a descriptor/aesthetic filter, NOT the chaos gate.** A positive `L` already excludes limit cycles (D=1) and quasiperiodicity, more cheaply and reliably. `F > 1` is ambiguous near D≈1 (thin genuine attractors approach D→1) and noisy (±0.05 at the paper's N=500). Genuine 2D-map attractors have `1 < F < 2`.
- **Transient & run length:** discard the first ~100–1000 iterates before accumulating `L`; run ~11,000 total before accepting.

## Invariants to preserve

- The letter code and the coefficient grid are coupled: coefficients must stay on the `0.1`-step `[-1.2, 1.2]` lattice or encode/decode breaks. Don't introduce off-grid coefficients without changing the code scheme deliberately.
- Aesthetic sweet spot reported by the paper (paper scale): best-rated cases averaged `F = 1.30 ± 0.20`, `L = 0.21 ± 0.13`; most appealing have `L` below ~0.1 and `1.1 < F < 1.5`.

## Reference

The full BASIC reference implementation is in the paper's Appendix (page 332, lines 110–890). When in doubt about iteration counts, rejection thresholds, or the renormalization step, that listing is the authoritative source — read it from `paper/paper203.pdf`.
