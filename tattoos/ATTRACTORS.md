# Tattoo Reference — Sprott Strange Attractors

Three chosen designs, plus 14 further options: eight one-letter variants of the main
design and six fresh attractors in the same thin-line aesthetic. **Every figure is
labelled with the code that reproduces it and its twelve numeric coefficients**, so
anything here can be typed straight into the app.

Each code is lossless — the letters *are* the coefficients. The code alone
regenerates the figure exactly, on any machine, forever.

## Contents

- [The map](#the-map) — the equations behind every figure
- [The three chosen designs](#the-three-chosen-designs)
- [Variants of the main design](#variants-of-the-main-design) (8 options)
- [Fresh alternatives](#fresh-alternatives) (6 options)
- [Getting print files](#getting-print-files)
- [How sensitive is the main design?](#how-sensitive-is-the-main-design)
- [A closer code: `EJDSEOWPTHRBP`](#a-closer-code-ejdseowpthrbp)

## Summary

| Code | `L` (bits/iter) | `F` | Aspect | Character |
|---|---|---|---|---|
| `EJESDOXQTHQCP` | 0.4889 | 1.147 | 1.04 | Boomerang / double leaf — **the main one** |
| `ENJQBQOCXVJES` | 0.3203 | 1.190 | 0.23 | Tall hook with inward curl |
| `EFBJRLWVNCRNG` | 0.4127 | 1.183 | 0.76 | Ellipse with a comet tail |

`L > 0` means genuinely chaotic; `1 < F < 2` means fractal, between a line and a
filled area. The leading `E` is Sprott's prefix for "2D quadratic map" — the app
accepts codes with or without it.

---

## The map

Every figure here is the same two equations iterated millions of times, differing
only in the twelve constants:

```
x' = a1 + a2·x + a3·x² + a4·x·y + a5·y  + a6·y²
y' = a7 + a8·x + a9·x² + a10·x·y + a11·y + a12·y²
```

Start at `(x, y) = (0.05, 0.05)`, discard the first ~3000 iterates as transient, then
plot every point after. Letter → coefficient is `(letter − 'A')/10 − 1.2`, so
`A = −1.2`, `M = 0.0`, `Y = +1.2`, in steps of `0.1`. The 12 letters map to `a1…a12`
in order.

---

# The three chosen designs

## 1. `EJESDOXQTHQCP` — the main one

![EJESDOXQTHQCP](jesdoxqthqcp.png)

Two long tapering leaf-lobes meeting at a sharp cusp on the left: the upper hooks up and right, the lower sweeps down and right. Each lobe is a bundle of nested sheets that read as fine parallel lines with a hard dark outer edge — the densest and most detailed of the three. This is the one matched to the reference photo; see [why it isn't pixel-exact](#why-it-isnt-a-pixel-exact-match).

| | |
|---|---|
| 13-letter code | `EJESDOXQTHQCP` |
| 12-letter code | `JESDOXQTHQCP` |
| `a1…a6` | ` -0.3  -0.8   0.6  -0.9   0.2   1.1` |
| `a7…a12` | `  0.4   0.7  -0.5   0.4  -1.0   0.3` |
| Lyapunov `L` | 0.4889 bits/iteration |
| Correlation dim `F` | 1.147 ± 0.005 |
| Extent | `x ∈ [-0.60, 1.48]`, `y ∈ [-0.82, 1.18]` |
| Aspect (w:h) | 1.04 |
| Plate | 2140 × 2067 px |

## 2. `ENJQBQOCXVJES` — tall hook

![ENJQBQOCXVJES](njqbqocxvjes.png)

A slender vertical crescent curling inward at the bottom into a tight spiral, like a stylised `6` or a fish hook. The cleanest linework of the three — only a handful of distinct sheets, mostly single crisp lines. Roughly 3.5:1 tall, so it suits a forearm, spine or calf.

| | |
|---|---|
| 13-letter code | `ENJQBQOCXVJES` |
| 12-letter code | `NJQBQOCXVJES` |
| `a1…a6` | `  0.1  -0.3   0.4  -1.1   0.4   0.2` |
| `a7…a12` | ` -1.0   1.1   0.9  -0.3  -0.8   0.6` |
| Lyapunov `L` | 0.3203 bits/iteration |
| Correlation dim `F` | 1.190 ± 0.010 |
| Extent | `x ∈ [-0.10, 0.64]`, `y ∈ [-1.29, 1.89]` |
| Aspect (w:h) | 0.23 |
| Plate | 605 × 2140 px |

## 3. `EFBJRLWVNCRNG` — ellipse and tail

![EFBJRLWVNCRNG](fbjrlwvncrng.png)

A tilted open ellipse in the upper left, from which a long tapering ribbon sweeps down to the lower right and closes to a narrow point — comet-like, or a paisley with the loop left open. The sparsest of the three; almost every stroke is a single line, making it the most forgiving at small sizes.

| | |
|---|---|
| 13-letter code | `EFBJRLWVNCRNG` |
| 12-letter code | `FBJRLWVNCRNG` |
| `a1…a6` | ` -0.7  -1.1  -0.3   0.5  -0.1   1.0` |
| `a7…a12` | `  0.9   0.1  -1.0   0.5   0.1  -0.6` |
| Lyapunov `L` | 0.4127 bits/iteration |
| Correlation dim `F` | 1.183 ± 0.008 |
| Extent | `x ∈ [-1.01, 0.36]`, `y ∈ [-0.91, 0.91]` |
| Aspect (w:h) | 0.76 |
| Plate | 1651 × 2140 px |

---

# Variants of the main design

Each of these differs from `EJESDOXQTHQCP` by **exactly one letter** — one
coefficient moved by `0.1`. They keep the family resemblance while changing
proportions, sheet spacing and sometimes the number of visible folds. Similarity is
shape overlap with the main design (1.00 would be identical).

Several have `F` below 1.0. That is the correlation-dimension estimator going noisy
on very thin attractors, not a degenerate figure — all of these have a strongly
positive `L` and are genuinely chaotic. They are simply *thinner*, closer to a pure
line, which for line art is often exactly what you want.

### `EJETDOXQTHQCP`

![EJETDOXQTHQCP](var-EJETDOXQTHQCP.png)

| | |
|---|---|
| 13-letter code | `EJETDOXQTHQCP` |
| 12-letter code | `JETDOXQTHQCP` |
| `a1…a6` | ` -0.3  -0.8   0.7  -0.9   0.2   1.1` |
| `a7…a12` | `  0.4   0.7  -0.5   0.4  -1.0   0.3` |
| `L` / `F` | 0.4748 bits/iter · 1.230 |
| Changed from the main design | `a3` `+0.1` (similarity 0.98) |

### `EJESEOXQTHQCP`

![EJESEOXQTHQCP](var-EJESEOXQTHQCP.png)

| | |
|---|---|
| 13-letter code | `EJESEOXQTHQCP` |
| 12-letter code | `JESEOXQTHQCP` |
| `a1…a6` | ` -0.3  -0.8   0.6  -0.8   0.2   1.1` |
| `a7…a12` | `  0.4   0.7  -0.5   0.4  -1.0   0.3` |
| `L` / `F` | 0.4788 bits/iter · 1.253 |
| Changed from the main design | `a4` `+0.1` (similarity 0.97) |

### `EJESCOXQTHQCP`

![EJESCOXQTHQCP](var-EJESCOXQTHQCP.png)

| | |
|---|---|
| 13-letter code | `EJESCOXQTHQCP` |
| 12-letter code | `JESCOXQTHQCP` |
| `a1…a6` | ` -0.3  -0.8   0.6  -1.0   0.2   1.1` |
| `a7…a12` | `  0.4   0.7  -0.5   0.4  -1.0   0.3` |
| `L` / `F` | 0.3741 bits/iter · 0.921 |
| Changed from the main design | `a4` `-0.1` (similarity 0.97) |

### `EJERDOXQTHQCP`

![EJERDOXQTHQCP](var-EJERDOXQTHQCP.png)

| | |
|---|---|
| 13-letter code | `EJERDOXQTHQCP` |
| 12-letter code | `JERDOXQTHQCP` |
| `a1…a6` | ` -0.3  -0.8   0.5  -0.9   0.2   1.1` |
| `a7…a12` | `  0.4   0.7  -0.5   0.4  -1.0   0.3` |
| `L` / `F` | 0.3904 bits/iter · 0.951 |
| Changed from the main design | `a3` `-0.1` (similarity 0.96) |

### `EJESDOWQTHQCP`

![EJESDOWQTHQCP](var-EJESDOWQTHQCP.png)

| | |
|---|---|
| 13-letter code | `EJESDOWQTHQCP` |
| 12-letter code | `JESDOWQTHQCP` |
| `a1…a6` | ` -0.3  -0.8   0.6  -0.9   0.2   1.0` |
| `a7…a12` | `  0.4   0.7  -0.5   0.4  -1.0   0.3` |
| `L` / `F` | 0.5161 bits/iter · 1.116 |
| Changed from the main design | `a6` `-0.1` (similarity 0.96) |

### `EJESDOXQTHRCP`

![EJESDOXQTHRCP](var-EJESDOXQTHRCP.png)

| | |
|---|---|
| 13-letter code | `EJESDOXQTHRCP` |
| 12-letter code | `JESDOXQTHRCP` |
| `a1…a6` | ` -0.3  -0.8   0.6  -0.9   0.2   1.1` |
| `a7…a12` | `  0.4   0.7  -0.5   0.5  -1.0   0.3` |
| `L` / `F` | 0.4251 bits/iter · 1.004 |
| Changed from the main design | `a10` `+0.1` (similarity 0.94) |

### `EJESDOXQTIQCP`

![EJESDOXQTIQCP](var-EJESDOXQTIQCP.png)

| | |
|---|---|
| 13-letter code | `EJESDOXQTIQCP` |
| 12-letter code | `JESDOXQTIQCP` |
| `a1…a6` | ` -0.3  -0.8   0.6  -0.9   0.2   1.1` |
| `a7…a12` | `  0.4   0.7  -0.4   0.4  -1.0   0.3` |
| `L` / `F` | 0.5184 bits/iter · 1.214 |
| Changed from the main design | `a9` `+0.1` (similarity 0.92) |

### `EJESDOXPTHQCP`

![EJESDOXPTHQCP](var-EJESDOXPTHQCP.png)

| | |
|---|---|
| 13-letter code | `EJESDOXPTHQCP` |
| 12-letter code | `JESDOXPTHQCP` |
| `a1…a6` | ` -0.3  -0.8   0.6  -0.9   0.2   1.1` |
| `a7…a12` | `  0.3   0.7  -0.5   0.4  -1.0   0.3` |
| `L` / `F` | 0.4619 bits/iter · 1.172 |
| Changed from the main design | `a7` `-0.1` (similarity 0.92) |

---

# Fresh alternatives

Unrelated to the three above. These came from screening 2,000,000 random coefficient
sets and keeping only those with thin, near-1D sheets (low pixel coverage,
`1.0 < F < 1.35`) and moderate `L` — the combination that gives clean linework
rather than a fuzzy cloud. Chosen by eye from 24 finalists for how well each reads
as a single drawn stroke.

### `EPLBSNFORBBAD`

![EPLBSNFORBBAD](alt-EPLBSNFORBBAD.png)

Two counter-curled lobes meeting in an S — the most calligraphic of the set, reads like a single brush stroke.

| | |
|---|---|
| 13-letter code | `EPLBSNFORBBAD` |
| 12-letter code | `PLBSNFORBBAD` |
| `a1…a6` | `  0.3  -0.1  -1.1   0.6   0.1  -0.7` |
| `a7…a12` | `  0.2   0.5  -1.1  -1.1  -1.2  -0.9` |
| `L` / `F` / aspect | 0.1396 bits/iter · 1.101 · 0.54 |

### `ECMUGJJXYPGSG`

![ECMUGJJXYPGSG](alt-ECMUGJJXYPGSG.png)

Crossed double hook, anchor-like, with a sharp point at each end and a clean crossing in the middle.

| | |
|---|---|
| 13-letter code | `ECMUGJJXYPGSG` |
| 12-letter code | `CMUGJJXYPGSG` |
| `a1…a6` | ` -1.0   0.0   0.8  -0.6  -0.3  -0.3` |
| `a7…a12` | `  1.1   1.2   0.3  -0.6   0.6  -0.6` |
| `L` / `F` / aspect | 0.2847 bits/iter · 1.129 · 1.15 |

### `EGPPJELTUCAIV`

![EGPPJELTUCAIV](alt-EGPPJELTUCAIV.png)

A tapered V: two concave sweeps closing to a fine point. Simple enough to tattoo very small.

| | |
|---|---|
| 13-letter code | `EGPPJELTUCAIV` |
| 12-letter code | `GPPJELTUCAIV` |
| `a1…a6` | ` -0.6   0.3   0.3  -0.3  -0.8  -0.1` |
| `a7…a12` | `  0.7   0.8  -1.0  -1.2  -0.4   0.9` |
| `L` / `F` / aspect | 0.2737 bits/iter · 1.060 · 0.61 |

### `EGXXHLRVNAOEW`

![EGXXHLRVNAOEW](alt-EGXXHLRVNAOEW.png)

Teardrop with an inner wave folding back on itself — a closed outline holding fine internal detail.

| | |
|---|---|
| 13-letter code | `EGXXHLRVNAOEW` |
| 12-letter code | `GXXHLRVNAOEW` |
| `a1…a6` | ` -0.6   1.1   1.1  -0.5  -0.1   0.5` |
| `a7…a12` | `  0.9   0.1  -1.2   0.2  -0.8   1.0` |
| `L` / `F` / aspect | 0.2679 bits/iter · 1.279 · 0.74 |

### `EHUOUYODEVAFC`

![EHUOUYODEVAFC](alt-EHUOUYODEVAFC.png)

A broad curved sweep closing to a point, with a barbed hook at the base. Strongly directional.

| | |
|---|---|
| 13-letter code | `EHUOUYODEVAFC` |
| 12-letter code | `HUOUYODEVAFC` |
| `a1…a6` | ` -0.5   0.8   0.2   0.8   1.2   0.2` |
| `a7…a12` | ` -0.9  -0.8   0.9  -1.2  -0.7  -1.0` |
| `L` / `F` / aspect | 0.2029 bits/iter · 1.177 · 0.58 |

### `EVTHQOHKWIDKB`

![EVTHQOHKWIDKB](alt-EVTHQOHKWIDKB.png)

Two soft petals set nose to tail, nearly symmetric. The gentlest shape of the set.

| | |
|---|---|
| 13-letter code | `EVTHQOHKWIDKB` |
| 12-letter code | `VTHQOHKWIDKB` |
| `a1…a6` | `  0.9   0.7  -0.5   0.4   0.2  -0.5` |
| `a7…a12` | ` -0.2   1.0  -0.4  -0.9  -0.2  -1.1` |
| `L` / `F` / aspect | 0.0992 bits/iter · 1.041 · 0.78 |

---

# Getting print files

Run the app:

```bash
poetry run python -m uvicorn app.main:app --port 7000
```

Type any code from this file into **Reproduce by code** — with or without the leading
`E`. For the off-grid values, which have no code, paste the twelve numbers into
**Advanced — exact coefficients** instead. Then use:

- **PNG — black on white** — opaque white background, for printing or emailing a studio.
- **PNG — transparent** — black ink on transparency, for layering over a photo of the placement or dropping into a stencil file.

Both export at 2000 px on the long edge from a freshly generated 1,000,000-point
orbit.

All plates in this folder are regenerated by `render_plates.py` beside this note:

```bash
poetry run python tattoos/render_plates.py            # redraw all 18 plates
poetry run python tattoos/render_plates.py --verify    # check this note against the codes
```

They are rendered at higher quality than the app's live view:
8–16 million points, accumulated on a 2–3× supersampled grid and averaged down, so
the hairlines are properly anti-aliased rather than stair-stepped. The three main
designs are ~2100 px on the long edge; variants and alternatives ~1280 px.

For a stencil you will likely want the lines heavier than these: they are deliberately
fine so the internal structure stays visible, and a tattoo needs strokes that survive
ink spreading under skin. Ask the artist to trace the dark outer edges and the
strongest interior lines rather than every faint sheet.

Reproducing outside the app:

```python
from app.engine import decode, iterate
xs, ys = iterate(decode("EJESDOXQTHQCP"), num_steps=1_000_000, transient=2000)
```

```bash
curl "localhost:7000/api/attractor/EJESDOXQTHQCP?points=1000000"
```

---

# How sensitive is the main design?

Everything in this section is about `EJESDOXQTHQCP` specifically. There are two very
different regimes, depending on how far you move.

## One letter (±0.1) is a big step

Of the 24 possible single-letter changes:

| Outcome | Count | What happens |
|---|---|---|
| Essentially the same figure | 1 | `a4 −0.1` |
| Same figure, visibly redrawn | 10 | proportions and sheet spacing shift, topology holds |
| A *different* attractor | 10 | new shape, or collapse to a thin non-chaotic orbit |
| Dies completely | 3 | `a6 +0.1`, `a7 +0.1`, `a12 +0.1` — orbit escapes to infinity, nothing to plot |

So a one-letter typo has roughly a **1-in-8 chance of destroying the attractor** and
about a 50/50 chance of giving a different design. The code is not a smooth dial; it
is closer to a serial number.

If you want to explore by hand:

- **Tolerant:** `a3`, `a4`, `a10` — ±0.1 keeps the figure clearly recognisable.
- **Fragile:** `a2`, `a5`, `a6`, `a7`, `a9`, `a12` — ±0.1 in the wrong direction kills the orbit or produces something unrelated.

The [variants above](#variants-of-the-main-design) are the survivors, each with its
own code. In the app, the coefficient nubs step by exactly one letter, so you can
walk this neighbourhood yourself.

## Below one letter, it changes smoothly

Perturbing all twelve coefficients by small random amounts (σ = standard deviation;
60 trials each, shape measured against the reference photo):

| σ | Survives as an attractor | Shape |
|---|---|---|
| 0.002 | 100% | indistinguishable from the original |
| 0.005 | 93% | very slightly redrawn |
| 0.01 | 80% | visibly drifting |
| 0.05 | 83% | related but clearly a different figure |
| 0.1 (one letter) | 60% | usually unrelated |

The design holds its identity up to about **±0.005 per coefficient — roughly 5% of
one letter step** — and is unmistakably itself below ±0.002. There is no gradual
morph from one attractor into another: it keeps its shape, then crosses a
bifurcation and reorganises abruptly.

## Why it isn't a pixel-exact match

The reference photo and `EJESDOXQTHQCP` differ slightly — the photo's upper lobe is
a little narrower and more curled. The cause is the **0.1 quantisation grid**: the
A–Y code can only land on multiples of `0.1`, but the original was almost certainly
generated with continuous coefficients whose true values sit *between* letters, which
no code can express.

Letting the coefficients leave the grid and optimising against the photo closes most
of the gap. Two measures are quoted below, because each one alone can mislead:

- **Shape overlap** — dilation-tolerant Dice between the photo's ink and the orbit's occupancy, averaged over 80/112/144 grids. Blind to stroke weight.
- **Density match** — normalised cross-correlation of the two ink-density fields, blurred slightly. Amplitude-invariant, and sensitive to *where* the ink is concentrated.

| | shape overlap | density match | `L` | `F` |
|---|---|---|---|---|
| `EJESDOXQTHQCP` (the chosen design) | 0.716 | 0.471 | 0.492 | 1.10 |
| `EJDSEOWPTHRBP` (closest code found) | **0.915** | **0.744** | 0.505 | 1.16 |
| off-grid best | **0.933** | **0.922** | 0.416 | 1.04 |

The off-grid optimum:

```
-0.28796 -0.88347  0.60494 -0.85577  0.16573  0.97558
 0.33321  0.72554 -0.50655  0.50046 -1.08496  0.31775
```

Still a genuine strange attractor — `L = 0.416`, `F = 1.035` — and it survives rounding
to three decimals. Largest drift from the chosen design is `0.124`, i.e. slightly more
than one letter step, so this point is no longer "between letters" near
`EJESDOXQTHQCP`: its nearest grid point is six letters away.

**These off-grid values have no letter code** — that is the trade-off. You would carry
twelve 5-decimal numbers instead of thirteen letters. The app can still plot them:
open **Advanced — exact coefficients** in the sidebar and paste the block above (the
`a1…a6 =` table rows work too). It will report "off-grid", since no code exists.

### A closer code: `EJDSEOWPTHRBP`

![EJDSEOWPTHRBP](closest-match.png)

The off-grid search landed in a basin that the on-grid search had never visited. Its
nearest *working* grid point is a genuine 12-letter code that matches the photograph
far better than the chosen design — and is a healthier attractor on every measure:
`L = 0.505` (vs 0.492), `F = 1.163` (vs 1.100), and measure concentration 11.9%
(vs 19.2%), meaning its ink is spread more evenly along the sheets.

| | |
|---|---|
| 13-letter code | `EJDSEOWPTHRBP` |
| 12-letter code | `JDSEOWPTHRBP` |
| `a1…a6` | ` -0.3  -0.9   0.6  -0.8   0.2   1.0` |
| `a7…a12` | `  0.3   0.7  -0.5   0.5  -1.1   0.3` |
| Lyapunov `L` | 0.5052 bits/iteration |
| Correlation dim `F` | 1.163 ± 0.012 |
| Shape overlap / density match | 0.915 · 0.744 |

It differs from `EJESDOXQTHQCP` in **six** letters — `a2`, `a4`, `a6`, `a7`, `a10`,
`a11`, each by one step. That is why no amount of single-letter tuning from the chosen
design finds it: every intermediate one-letter move scores worse, so a hill climb
stops before reaching it. It took a continuous search to cross the gap.

`EJESDOXQTHQCP` remains the chosen design here — it was picked by eye, and that is the
right basis for a tattoo. `EJDSEOWPTHRBP` is recorded as the closest match to the
photograph that carries a code.

### What limits the fit

Both objectives are maximised, if left unconstrained, by **intermittent** orbits: ones
that idle near a periodic cycle and only occasionally sweep the full figure, piling
63–70% of the orbit into 1% of the occupied cells (genuine attractors here sit at
12–25%). The clumped ink imitates the photo's thick, bright-cored strokes, which is
what both measures reward. Those solutions score higher still — up to 0.934 shape
overlap — but their correlation dimension collapses to `F = 0.29–0.45`, below 1, so
they are not fractal curves at all; `L` falls to 0.18–0.23, and rounding their
coefficients to three decimals destroys them outright. They are artefacts of the
objective, not better matches, so nothing here is drawn from them. Every figure above
is gated on measure concentration to keep the search in genuine-attractor territory.

Left to right — the reference photo (no code; it is a photograph),
`EJESDOXQTHQCP`, and the off-grid optimum above. All three stretched to the photo's
framing:

![Photo vs grid code vs off-grid](compare3.png)

**The right-hand figure above is drawn from these twelve numbers** — the off-grid
optimum. It has no letter code; these values *are* its only identity — paste them into
**Advanced — exact coefficients** in the app to see it:

```
-0.28796 -0.88347  0.60494 -0.85577  0.16573  0.97558
 0.33321  0.72554 -0.50655  0.50046 -1.08496  0.31775
```

| | |
|---|---|
| `a1…a6` | `-0.28796  -0.88347   0.60494  -0.85577   0.16573   0.97558` |
| `a7…a12` | ` 0.33321   0.72554  -0.50655   0.50046  -1.08496   0.31775` |
| Lyapunov `L` | 0.4162 bits/iteration |
| Correlation dim `F` | 1.035 ± 0.006 |
| Shape overlap / density match | 0.933 · 0.922 |

The middle figure is `EJESDOXQTHQCP` (coefficients in
[its own section](#1-ejesdoxqthqcp--the-main-one)); the left is the photograph, which
has no coefficients at all.

---

# Reference

J. C. Sprott, *"Automatic Generation of Strange Attractors"*, Computers & Graphics
Vol. 17 No. 3 (1993) — `paper/paper203.pdf`. The coefficient grid, the letter
encoding and the `E` prefix convention are all from this paper.
