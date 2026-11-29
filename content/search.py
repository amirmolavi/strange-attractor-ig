"""Finding attractors for content: morph chains and name-to-attractor.

Final verdicts always go through `app.engine` (the same Lyapunov + dimension gate
the app's search uses), so every code we publish behaves identically in the app.
The vectorised screen below is only a fast pre-filter for large candidate sets.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
import math

import numpy as np

from app import engine
from content.render import quad, survival

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXY"


def strangeness(code: str) -> tuple[float, float] | None:
    """(L, F) if `code` passes the app's strange-attractor gate, else None."""
    c = engine.decode(code)
    lyap = engine.lyapunov(c)
    if lyap is None or lyap < engine.LYAPUNOV_ACCEPT_THRESHOLD:
        return None
    orbit = engine.iterate(c)
    if orbit is None:
        return None
    dim = engine.correlation_dimension(*orbit, seed=0)  # repeatable: codes must not flip
    if dim < engine.CORR_DIM_ACCEPT_THRESHOLD:
        return None
    return lyap, dim


def screen_lyapunov(codes: list[str] | np.ndarray, steps: int = 2000,
                    transient: int = 300) -> np.ndarray:
    """Approximate L (bits/iter) for many codes at once; NaN where they diverge.

    Same two-trajectory renormalisation as engine.lyapunov, vectorised across
    candidates, with a shorter run. Use only to shortlist. Accepts codes or an
    (n, 12) array of (possibly off-grid) coefficients.
    """
    if isinstance(codes, np.ndarray):
        a = codes.T  # already coefficients, (n, 12)
    else:
        a = np.array([engine.decode(c) for c in codes]).T  # (12, n)
    n = a.shape[1]
    d0 = engine.D0
    x = np.full(n, engine.INITIAL_X)
    y = np.full(n, engine.INITIAL_Y)
    xe, ye = x + d0, y.copy()
    total = np.zeros(n)
    with np.errstate(all="ignore"):
        for i in range(transient + steps):
            x, y = quad(a, x, y)
            xe, ye = quad(a, xe, ye)
            dx, dy = xe - x, ye - y
            d = np.sqrt(dx * dx + dy * dy)
            if i >= transient:
                total += np.log(d / d0)
            xe, ye = x + d0 * dx / d, y + d0 * dy / d
    lyap = total / steps / math.log(2)
    bad = ~(np.abs(x) + np.abs(y) < engine.DIVERGENCE_THRESHOLD) | ~np.isfinite(lyap)
    lyap[bad] = np.nan
    return lyap


# ---------------------------------------------------------------------------
# Morph chains
# ---------------------------------------------------------------------------

def lerp(a: list[float], b: list[float], t: float) -> np.ndarray:
    return (1 - t) * np.asarray(a) + t * np.asarray(b)


def path_ok(code_a: str, code_b: str, checks: int = 24, floor: float = 0.5,
            chaotic: bool = False, fine: int = 160, max_gap: float = 0.0) -> bool:
    """True if the straight line between two codes is safe to morph along.

    The in-between coefficients are off the A-Y grid; they can blow up even when
    both ends are fine, which would flash a black frame mid-reel. With
    `chaotic`, the path must also stay chaotic (L > 0) at `fine` points: a
    periodic window collapses the shape onto a dot or cycle and the frame goes
    dim. `max_gap` tolerates non-chaotic stretches up to that fraction of the
    path (0.05 = a few frames of a transit).
    """
    a, b = engine.decode(code_a), engine.decode(code_b)
    if not all(survival(lerp(a, b, t)) >= floor for t in np.linspace(0, 1, checks)):
        return False
    if chaotic:
        ts = np.linspace(0, 1, fine)[:, None]
        coeffs = (1 - ts) * np.asarray(a) + ts * np.asarray(b)
        ok = screen_lyapunov(coeffs, steps=1500) > engine.LYAPUNOV_ACCEPT_THRESHOLD
        longest = run = 0
        for v in ok:
            run = 0 if v else run + 1
            longest = max(longest, run)
        return longest <= max_gap * fine
    return True


def mutate(code: str, rng: np.random.Generator) -> str:
    """Shift 2-4 letters by up to +/-4 grid steps: a related but distinct shape."""
    letters = list(code)
    for p in rng.choice(12, size=int(rng.integers(2, 5)), replace=False):
        shift = int(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]))
        letters[p] = LETTERS[min(max(LETTERS.index(letters[p]) + shift, 0), 24)]
    return "".join(letters)


def random_strange(rng: np.random.Generator) -> str:
    while True:
        code = "".join(LETTERS[i] for i in rng.integers(0, 25, 12))
        if strangeness(code):
            return code


def auto_chain(start: str, count: int, rng: np.random.Generator, loop: bool = True,
               tries: int = 3000, chaotic: bool = True) -> list[str]:
    """`count` strange attractors, starting at `start`, joined by safe paths."""
    chain = [start]
    for _ in range(tries):
        if len(chain) == count:
            if not loop or path_ok(chain[-1], chain[0], chaotic=chaotic):
                return chain
            chain.pop()  # closing the loop failed; replace the last keyframe
            continue
        cand = mutate(chain[-1], rng)
        if cand in chain or not strangeness(cand) or not path_ok(chain[-1], cand, chaotic=chaotic):
            continue
        chain.append(cand)
    raise RuntimeError(f"could not build a {count}-attractor chain from {start}; try another seed")


# ---------------------------------------------------------------------------
# Your name as an attractor
# ---------------------------------------------------------------------------

def name_to_code(name: str) -> str:
    """Spell a name on the A-Y alphabet, repeated to fill 12 letters.

    Z isn't on the grid (the grid has 25 values), so it becomes Y.
    """
    letters = [("Y" if ch == "Z" else ch) for ch in name.upper() if "A" <= ch <= "Z"]
    if not letters:
        raise ValueError("name needs at least one letter A-Z")
    return "".join(itertools.islice(itertools.cycle(letters), 12))


def _neighbours(code: str, k: int, rng: np.random.Generator, cap: int = 60000) -> list[str]:
    """Codes differing from `code` in exactly k letters (sampled if too many)."""
    out = []
    if k <= 2:
        for pos in itertools.combinations(range(12), k):
            for subs in itertools.product(LETTERS, repeat=k):
                if any(code[p] == s for p, s in zip(pos, subs)):
                    continue
                c = list(code)
                for p, s in zip(pos, subs):
                    c[p] = s
                out.append("".join(c))
        return out
    seen = set()
    while len(seen) < cap:
        c = list(code)
        for p in rng.choice(12, size=k, replace=False):
            c[p] = LETTERS[(LETTERS.index(c[p]) + int(rng.integers(1, 25))) % 25]
        seen.add("".join(c))
    return list(seen)


def _distance(a: str, b: str) -> tuple[int, int]:
    """(letters changed, total alphabet distance) — smaller means closer to the name."""
    changed = sum(x != y for x, y in zip(a, b))
    return changed, sum(abs(ord(x) - ord(y)) for x, y in zip(a, b))


def nearest_strange(code: str, rng: np.random.Generator | None = None,
                    max_changes: int = 4, pool: int = 12) -> tuple[str, float, float]:
    """The strange attractor whose code is closest to `code`.

    Returns (code, L, F). Closest = fewest letters changed; among up to `pool` of those (smallest
    shifts first), the one with the highest correlation dimension wins.
    """
    rng = rng or np.random.default_rng(0)
    found = strangeness(code)
    if found:
        return code, *found
    for k in range(1, max_changes + 1):
        cands = _neighbours(code, k, rng)
        lyap = screen_lyapunov(cands)
        # A little headroom over the gate so the shortlist is mostly genuine.
        shortlist = [c for c, l in zip(cands, lyap) if l > 2 * engine.LYAPUNOV_ACCEPT_THRESHOLD]
        # Among the closest few that pass, keep the fullest shape (highest F):
        # many near-misses are thin wisps that make a weak image.
        passed: list[tuple[str, float, float]] = []
        best_dist = None
        for cand in sorted(shortlist, key=lambda c: _distance(code, c)):
            dist = _distance(code, cand)
            if best_dist is not None and (dist[0] > best_dist[0] or len(passed) >= pool):
                break
            found = strangeness(cand)
            if found:
                best_dist = best_dist or dist
                passed.append((cand, *found))
        if passed:
            return max(passed, key=lambda r: r[2])
    raise RuntimeError(f"no strange attractor within {max_changes} letters of {code}")


def fate(code: str) -> str:
    """Plain-English description of what a non-strange code does."""
    c = engine.decode(code)
    if engine.lyapunov(c) is None:
        return "blows up to infinity"
    return "settles into a dot or a simple loop instead of chaos"


# ---------------------------------------------------------------------------
# Fates, ranking, sweeps, bridges, mutants
# ---------------------------------------------------------------------------

def classify(code_or_coeffs) -> tuple[str, float | None, float | None]:
    """(fate, L, F) where fate is one of:

    "diverges"     the orbit runs off to infinity
    "fixed point"  it settles onto a single point
    "periodic"     it settles onto a loop or a finite cycle (L <= gate)
    "weak"         chaotic but thinner than a line (F < 1): not counted
    "strange"      passes the app's gate: a strange attractor
    """
    c = engine.decode(code_or_coeffs) if isinstance(code_or_coeffs, str) else list(code_or_coeffs)
    lyap = engine.lyapunov(c)
    if lyap is None:
        # engine.lyapunov also returns None when the two trajectories collapse
        # onto each other exactly (an exact fixed point), so check boundedness.
        if engine.iterate(c, num_steps=200) is not None:
            return "fixed point", None, None
        return "diverges", None, None
    orbit = engine.iterate(c, num_steps=4000)
    if orbit is None:
        return "diverges", lyap, None
    xs, ys = orbit
    if lyap < engine.LYAPUNOV_ACCEPT_THRESHOLD:
        spread = float(np.ptp(xs[-500:]) + np.ptp(ys[-500:]))
        return ("fixed point" if spread < 1e-6 else "periodic"), lyap, None
    dim = engine.correlation_dimension(xs, ys, seed=0)
    if dim < engine.CORR_DIM_ACCEPT_THRESHOLD:
        return "weak", lyap, dim
    return "strange", lyap, dim


def beauty(lyap: float, dim: float) -> float:
    """Aesthetic score from Sprott's survey (paper scale).

    Best-rated cases averaged F = 1.30 +/- 0.20 and L = 0.21 +/- 0.13; the most
    appealing had L below ~0.1-0.2 and 1.1 < F < 1.5. Higher is better.
    """
    return -((dim - 1.3) / 0.2) ** 2 - ((lyap - 0.18) / 0.15) ** 2


def random_codes(n: int, rng: np.random.Generator) -> list[str]:
    idx = rng.integers(0, 25, size=(n, 12))
    return ["".join(LETTERS[i] for i in row) for row in idx]


def find_beautiful(count: int, rng: np.random.Generator, pool: int = 40000,
                   exclude: set[str] | None = None) -> list[tuple[str, float, float]]:
    """`count` strange attractors ranked by `beauty`, best first.

    Screens `pool` random codes in one vectorised pass, confirms survivors with
    the engine, and skips codes in `exclude` (e.g. already posted).
    """
    exclude = exclude or set()
    found: list[tuple[str, float, float]] = []
    while len(found) < count * 3:
        cands = random_codes(pool, rng)
        lyap = screen_lyapunov(cands, steps=1500)
        for code in [c for c, l in zip(cands, lyap) if l > 2 * engine.LYAPUNOV_ACCEPT_THRESHOLD]:
            if code in exclude:
                continue
            st = strangeness(code)
            if st:
                found.append((code, *st))
    found.sort(key=lambda r: beauty(r[1], r[2]), reverse=True)
    return found[:count]


@dataclass
class Sweep:
    code: str
    position: int  # 0-based coefficient index (a1 = 0)
    lo: float
    hi: float
    values: np.ndarray  # fine grid over [lo, hi]
    lyap: np.ndarray  # screened L along it (bits/iter)


def sweep_profile(code: str, position: int, n: int = 241) -> tuple[np.ndarray, np.ndarray]:
    base = np.array(engine.decode(code))
    values = np.linspace(engine.COEFF_MIN, engine.COEFF_MAX, n)
    coeffs = np.repeat(base[None, :], n, axis=0)
    coeffs[:, position] = values
    return values, screen_lyapunov(coeffs, steps=1500)


def find_sweep(code: str, position: int | None = None) -> Sweep:
    """Pick a coefficient whose slider runs from order into chaos.

    For each position, scan the full A-Y range, keep the bounded stretch that
    contains the code's own value, and score it by how much of it is chaotic,
    how much is ordered, and how often it switches. The sweep is oriented to
    start in order and end in chaos.
    """
    base = engine.decode(code)
    best, best_score = None, -np.inf
    for pos in [position] if position is not None else range(12):
        values, lyap = sweep_profile(code, pos)
        i0 = int(np.argmin(np.abs(values - base[pos])))
        if not np.isfinite(lyap[i0]):
            continue
        lo = i0
        while lo > 0 and np.isfinite(lyap[lo - 1]):
            lo -= 1
        hi = i0
        while hi < len(values) - 1 and np.isfinite(lyap[hi + 1]):
            hi += 1
        # Trim the edges: right next to divergence the shape balloons.
        trim = max(1, (hi - lo) // 20)
        lo, hi = lo + trim, hi - trim
        if hi - lo < 20:
            continue
        seg = lyap[lo:hi + 1]
        chaotic = seg > engine.LYAPUNOV_ACCEPT_THRESHOLD
        frac = chaotic.mean()
        switches = int(np.sum(chaotic[1:] != chaotic[:-1]))
        score = (min(frac, 1 - frac) * 4 + min(switches, 8) * 0.25 + (hi - lo) / len(values)
                 + (1.0 if frac > 0 and not chaotic[0] or not chaotic[-1] else 0.0))
        if score > best_score:
            best_score, best = score, (pos, values[lo:hi + 1], seg)
    if best is None:
        raise RuntimeError(f"no coefficient of {code} has a usable sweep range")
    pos, vals, seg = best
    chaotic = seg > engine.LYAPUNOV_ACCEPT_THRESHOLD
    # Start on the ordered side: compare chaos in the first and last thirds.
    k = max(1, len(seg) // 3)
    if chaotic[:k].mean() > chaotic[-k:].mean():
        vals, seg = vals[::-1], seg[::-1]
    return Sweep(code, pos, float(vals[0]), float(vals[-1]), vals, seg)


def lattice_path(a: str, b: str, max_expand: int = 2500) -> list[str]:
    """A walk from a to b, one letter-step (0.1 in one coefficient) at a time,
    through codes that all screen as chaotic. Weighted A* on the A-Y lattice.

    Unrelated attractors are separated by seas of divergent maps, so a straight
    line between them almost never works; this hugs the chaotic region instead.
    """
    import heapq

    def dist(c: str) -> int:
        return sum(abs(ord(x) - ord(y)) for x, y in zip(c, b))

    ok: dict[str, bool] = {a: True, b: True}
    parent: dict[str, str | None] = {a: None}
    heap = [(dist(a), 0, a)]
    expanded = 0
    while heap and expanded < max_expand:
        _, g, cur = heapq.heappop(heap)
        if cur == b:
            path = [cur]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])  # type: ignore[arg-type]
            return path[::-1]
        expanded += 1
        nbrs = []
        for p in range(12):
            i = LETTERS.index(cur[p])
            for j in (i - 1, i + 1):
                if 0 <= j < 25:
                    nbrs.append(cur[:p] + LETTERS[j] + cur[p + 1:])
        unknown = [n for n in nbrs if n not in ok]
        if unknown:
            for n, l in zip(unknown, screen_lyapunov(unknown, steps=800, transient=200)):
                ok[n] = bool(l > 2 * engine.LYAPUNOV_ACCEPT_THRESHOLD)
        for n in nbrs:
            if ok[n] and n not in parent:
                parent[n] = cur
                heapq.heappush(heap, (g + 1 + 2 * dist(n), g + 1, n))
    raise RuntimeError(f"no chaotic lattice path from {a} to {b} within {max_expand} steps")


GAP = 0.05


def bridge(a: str, b: str, rng: np.random.Generator | None = None) -> list[str]:
    """Waypoints so a morph a -> ... -> b stays bounded and (mostly) chaotic.

    Finds a chaotic lattice walk, then keeps only as many points as needed: from
    each waypoint, jump to the farthest later one whose straight path is safe.
    "Safe" allows brief periodic windows (`GAP` of a leg): demanding chaos at
    every sample keeps ~half the walk, while ignoring chaos entirely lets the
    shape collapse to near-empty dots and cycles for most of the transit.
    Returns the intermediate codes (empty if the direct path is already safe).
    """
    if path_ok(a, b, chaotic=True, max_gap=GAP):
        return []
    walk = lattice_path(a, b)
    keep, i = [], 0
    while i < len(walk) - 1:
        j = len(walk) - 1
        while j > i + 1 and not path_ok(walk[i], walk[j], chaotic=True, max_gap=GAP):
            j = i + max(1, (j - i) * 2 // 3)
        keep.append(walk[j])
        i = j
    return keep[:-1]


def one_letter_mutants(code: str) -> list[tuple[str, int]]:
    """Every code one letter away, with the changed position."""
    out = []
    for p in range(12):
        for ch in LETTERS:
            if ch != code[p]:
                out.append((code[:p] + ch + code[p + 1:], p))
    return out


def signature(code: str, size: int = 24) -> np.ndarray | None:
    """Coarse normalised occupancy image, for comparing shapes."""
    from content.render import Orbits, bounds_of

    o = Orbits(engine.decode(code), seeds=512, transient=300)
    if o.empty:
        return None
    xs, ys = o.advance(64)
    b = bounds_of(xs, ys)
    if b is None:
        return None
    ok = np.isfinite(xs)
    u = ((xs[ok] - b[0]) / (b[1] - b[0]) * (size - 1)).astype(int).clip(0, size - 1)
    v = ((ys[ok] - b[2]) / (b[3] - b[2]) * (size - 1)).astype(int).clip(0, size - 1)
    img = np.zeros((size, size))
    np.add.at(img, (v, u), 1)
    img = np.sqrt(img)
    return img / (np.linalg.norm(img) or 1)


def diverse(codes: list[str], k: int) -> list[str]:
    """Greedy farthest-point pick of k visually different codes."""
    sigs = {c: signature(c) for c in codes}
    pool = [c for c in codes if sigs[c] is not None]
    if not pool:
        return []
    chosen = [pool[0]]
    while len(chosen) < min(k, len(pool)):
        best = max((c for c in pool if c not in chosen),
                   key=lambda c: min(np.linalg.norm(sigs[c] - sigs[o]) for o in chosen))
        chosen.append(best)
    return chosen
