"""Writes a rights-clean test track: a plucked-string 'acoustic guitar' (Karplus-Strong synthesis)
strumming Am-F-C-G, 48 kHz stereo FLAC. Nothing recorded, nothing licensed.

    python make_input.py                 # inputs/guitar-100bpm.flac, 8 bars at 100 BPM (19.2 s)
    python make_input.py 80 6            # inputs/guitar-80bpm.flac, 6 bars at 80 BPM (18 s)
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
NOTES = {"E2": 82.41, "F2": 87.31, "G2": 98.0, "A2": 110.0, "B2": 123.47, "C3": 130.81, "D3": 146.83,
         "E3": 164.81, "F3": 174.61, "G3": 196.0, "A3": 220.0, "B3": 246.94, "C4": 261.63, "E4": 329.63,
         "G4": 392.0}
CHORDS = {"Am": ["A2", "E3", "A3", "C4", "E4"], "F": ["F2", "C3", "F3", "A3", "C4"],
          "C": ["C3", "E3", "G3", "C4", "E4"], "G": ["G2", "B2", "D3", "G3", "B3", "G4"]}
# One bar: (beat, direction, velocity): down on every beat, up on the "and" of 2 and 4.
PATTERN = [(0, 1, 1.0), (1, 1, 0.7), (1.5, -1, 0.55), (2, 1, 0.8), (3, 1, 0.7), (3.5, -1, 0.55)]


def pluck(freq: float, seconds: float, rng: np.random.Generator, decay: float = 0.996) -> np.ndarray:
    n, period = int(SR * seconds), int(SR / freq)
    buf = rng.uniform(-1, 1, period)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % period]
        buf[i % period] = decay * 0.5 * (buf[i % period] + buf[(i + 1) % period])
    return out


def make(bpm: float, bars: int, path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    total = bars * 4 * beat
    y = np.zeros(int(SR * (total + 2)))
    cache: dict = {}
    for b in range(bars):
        notes = CHORDS[["Am", "F", "C", "G"][b % 4]]
        for pos, direction, vel in PATTERN:
            t0 = (b * 4 + pos) * beat
            for k, name in enumerate(notes if direction > 0 else notes[::-1][:4]):
                key = (name, int(rng.integers(0, 3)))
                if key not in cache:
                    cache[key] = pluck(NOTES[name], 1.6, np.random.default_rng(zlib.crc32(repr(key).encode())))
                start = int(SR * (t0 + k * 0.012))
                seg = cache[key] * vel * (0.9 + 0.1 * rng.random())
                y[start:start + len(seg)] += seg[:len(y) - start]
    y = y[:int(SR * total)]
    y = 0.6 * y / np.max(np.abs(y))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.stack([y, 0.97 * np.roll(y, 24)], -1).astype(np.float32), SR, subtype="PCM_16")
    return path


if __name__ == "__main__":
    bpm = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
    bars = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    out = make(bpm, bars, Path(__file__).resolve().parent / "inputs" / f"guitar-{bpm:g}bpm.flac")
    print(f"wrote {out} ({bars * 4 * 60 / bpm:.1f} s)")
