"""Sonification: turn orbits into music for reels.

Each note comes from one point of an orbit: its x position (relative to the
attractor's extent) picks a pitch on a minor-pentatonic scale, its y position
sets the stereo pan. Chaos gives melodies that never repeat but stay in key;
a periodic orbit audibly loops; two orbits that start together play in
unison and then drift into counterpoint.

Pure numpy synthesis (plucked sine with a few harmonics, plus a sparse echo),
written as 16-bit stereo WAV with the standard library.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from content.render import quad

RATE = 44100
# A minor pentatonic, A2 upwards: semitone offsets within an octave.
SCALE = [0, 3, 5, 7, 10]
ROOT_HZ = 110.0


@dataclass
class Note:
    t: float  # start, seconds
    u: float  # pitch position 0..1 (low..high)
    pan: float = 0.0  # -1 left .. +1 right
    amp: float = 0.22
    dur: float = 0.9
    kind: str = "pluck"  # "pluck", "thud", "bell", "bass", "pulse"


def pitch(u: float, octaves: float = 2.6) -> float:
    steps = int(np.clip(u, 0, 0.999) * octaves * len(SCALE))
    octave, degree = divmod(steps, len(SCALE))
    return ROOT_HZ * 2 ** (octave + SCALE[degree] / 12)


def _voice(note: Note) -> np.ndarray:
    n = int(note.dur * RATE)
    t = np.arange(n) / RATE
    if note.kind == "thud":
        # Low, short, slightly noisy: the sound of an orbit escaping to infinity.
        f = 55.0
        env = np.exp(-t * 18)
        sig = np.sin(2 * np.pi * f * t * (1 - 0.3 * t)) + 0.15 * np.random.default_rng(1).normal(size=n)
        return sig * env
    if note.kind == "bass":
        # Soft floor: the root (A1, 55 Hz) with its octave, ringing long.
        # `u` is ignored; the bass stays on the root so the melody stays in key.
        env = np.minimum(t / 0.05, 1.0) * np.exp(-t * 1.2)
        sig = np.sin(2 * np.pi * 55.0 * t) + 0.5 * np.sin(2 * np.pi * 110.0 * t)
        return sig * env
    if note.kind == "pulse":
        # Gentle beat: a short low tap, much softer than a "thud".
        env = np.exp(-t * 12)
        sig = np.sin(2 * np.pi * 55.0 * t * (1 - 0.2 * t))
        return sig * env
    f = pitch(note.u)
    attack = np.minimum(t / 0.006, 1.0)
    if note.kind == "bell":
        env = attack * np.exp(-t * 2.2)
        sig = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 4)
    else:
        env = attack * np.exp(-t * 4.5)
        sig = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-t * 6)
               + 0.12 * np.sin(6 * np.pi * f * t) * np.exp(-t * 9))
    return sig * env


def synth(notes: list[Note], seconds: float, drone: bool = True, rich: bool = False) -> np.ndarray:
    """Mix notes into a (samples, 2) float array in [-1, 1].

    `rich` adds the bass floor and pulse from `rich_notes` and lengthens the
    echo, so the sound has a bottom and a beat. Default (False) is the
    original thin sonification, unchanged.
    """
    if rich:
        notes = rich_notes(notes, seconds)
    total = int(seconds * RATE)
    out = np.zeros((total + RATE * 2, 2))
    for note in notes:
        start = int(note.t * RATE)
        if start >= total:
            continue
        v = _voice(note) * note.amp
        left = np.sqrt((1 - note.pan) / 2)
        right = np.sqrt((1 + note.pan) / 2)
        end = min(start + v.size, out.shape[0])
        out[start:end, 0] += v[: end - start] * left
        out[start:end, 1] += v[: end - start] * right
    out = out[:total]
    if drone:
        t = np.arange(total) / RATE
        swell = 0.5 - 0.5 * np.cos(2 * np.pi * t / 8.0)
        pad = 0.035 * (np.sin(2 * np.pi * 55 * t) + 0.6 * np.sin(2 * np.pi * 82.5 * t)) * (0.6 + 0.4 * swell)
        fade = np.minimum(1, np.minimum(t / 1.5, (seconds - t) / 1.5))
        out += (pad * fade)[:, None]
    out = _echo(out, delay=0.31, feedback=0.38, taps=8) if rich else _echo(out)
    peak = np.max(np.abs(out)) or 1.0
    out = out / max(peak, 1.0) * 0.89  # normalise only if clipping
    # Short fades so the loop point doesn't click.
    ramp = min(total // 2, int(0.02 * RATE))
    if ramp:
        out[:ramp] *= np.linspace(0, 1, ramp)[:, None]
        out[-ramp:] *= np.linspace(1, 0, ramp)[:, None]
    return out


def _echo(x: np.ndarray, delay: float = 0.27, feedback: float = 0.32, taps: int = 5) -> np.ndarray:
    """Ping-pong echo: each repeat swaps channels and decays."""
    d = int(delay * RATE)
    out = x.copy()
    for k in range(1, taps + 1):
        shift = d * k
        if shift >= x.shape[0]:
            break
        src = x[:-shift] if k % 2 == 0 else x[:-shift, ::-1]
        out[shift:] += src * feedback**k
    return out


def bass_notes(seconds: float, interval: float = 2.0, amp: float = 0.14) -> list[Note]:
    """Soft root notes (A1), one every `interval` seconds, for the rich mix."""
    return [Note(t, 0.0, 0.0, amp, 1.8, "bass")
            for t in np.arange(0.0, seconds, interval)]


def pulse_notes(seconds: float, interval: float = 0.5, amp: float = 0.07) -> list[Note]:
    """Gentle beat, one soft tap every `interval` seconds, for the rich mix."""
    return [Note(t, 0.0, 0.0, amp, 0.3, "pulse")
            for t in np.arange(0.0, seconds, interval)]


def rich_notes(notes: list[Note], seconds: float) -> list[Note]:
    """A melody plus its bass floor and pulse: the richer arrangement."""
    return list(notes) + bass_notes(seconds) + pulse_notes(seconds)


def write_wav(samples: np.ndarray, path: Path) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Note generators
# ---------------------------------------------------------------------------

def orbit_notes(frame_coeffs: list[np.ndarray], frame_bounds: list[np.ndarray | None], fps: int,
                rate: float | list[float] = 5.0, amp: float = 0.2,
                silent: set[int] | None = None) -> list[Note]:
    """Melody that follows whichever map is on screen.

    One orbit is carried through the whole video; at each note time it takes
    one step of the *current* frame's map, so the tune morphs with the shape.
    `rate` is notes/second, constant or per frame.
    """
    notes: list[Note] = []
    x, y = 0.05, 0.05
    seconds = len(frame_coeffs) / fps
    t = 0.0
    while t < seconds:
        f = min(int(t * fps), len(frame_coeffs) - 1)
        r = rate[f] if isinstance(rate, list) else rate
        b = frame_bounds[f]
        if not (silent and f in silent) and b is not None:
            a = np.asarray(frame_coeffs[f])
            with np.errstate(all="ignore"):
                for _ in range(3):  # a few steps keeps successive notes less correlated
                    x, y = quad(a, np.float64(x), np.float64(y))
            if not (np.isfinite(x) and np.isfinite(y)) or abs(x) + abs(y) > 1e3:
                x, y = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
            else:
                u = (x - b[0]) / (b[1] - b[0] + 1e-12)
                pan = 2 * (y - b[2]) / (b[3] - b[2] + 1e-12) - 1
                notes.append(Note(t, float(u), float(np.clip(pan, -0.8, 0.8)), amp))
        t += 1.0 / max(r, 0.5)
    return notes
