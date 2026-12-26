"""Fake tower: renders what a phone would hear when the Pi plays a manifest.

Used to test the analyzer before real recordings exist. Every quirk the
analyzer is supposed to find is planted here with a known value and written
to a ground-truth JSON alongside the audio.

Tine model: a struck metal tine heard through an amp. A clamped-free bar has
strongly inharmonic overtones (~6.27x, ~17.55x the fundamental); amp/pickup
nonlinearity adds some 2x and 3x. Overtone mix is a parameter so different
"instruments" can be simulated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from . import NUM_WIRES

DEFAULT_PARTIALS = [  # (ratio, amplitude, decay multiplier; >1 = dies faster)
    (1.0, 1.00, 1.0),
    (2.0, 0.22, 1.6),
    (3.0, 0.08, 2.2),
    (6.267, 0.30, 5.0),
    (17.55, 0.10, 12.0),
]


def make_tower(seed: int = 1, base_midi: int = 55) -> dict:
    rng = np.random.default_rng(seed)
    midi = [base_midi + i for i in range(NUM_WIRES)]
    midi[17], midi[18] = midi[18], midi[17]          # two wires swapped in the ribbon
    cents = rng.normal(0, 6, NUM_WIRES)
    cents[8] = 41.0                                   # one badly out of tune
    latency = 30 + rng.normal(0, 4, NUM_WIRES)
    latency[21] += 18                                 # one sluggish solenoid
    rearm = rng.uniform(60, 95, NUM_WIRES)
    level = rng.uniform(-4, 0, NUM_WIRES)
    return {
        "global_cents": -17.0,                        # whole tower a bit flat
        "midi": midi, "cents": cents.round(1).tolist(),
        "latency_ms": latency.round(1).tolist(), "rearm_ms": rearm.round(0).tolist(),
        "level_db": level.round(1).tolist(),
        "dead": [5], "flaky": {20: 0.28},             # wire 5 dead; wire 20 misses its first strike (seed 2) but not its second
        "min_pulse_ms": 6.0,
        "clock_ratio": 1.00004,                       # phone vs Pi clock
        "lead_in_s": 3.7,                             # phone started recording early
        "partials": DEFAULT_PARTIALS,
    }


def _strike(f0, dur, sr, level_db, partials, t60):
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for ratio, amp, dk in partials:
        f = f0 * ratio
        if f > sr * 0.45:
            continue
        tau = t60 / 6.9 / dk
        y += amp * np.exp(-t / tau) * np.sin(2 * np.pi * f * t + np.random.uniform(0, 6.28))
    att = int(0.002 * sr)
    y[:att] *= np.linspace(0, 1, att)
    click = np.random.randn(int(0.004 * sr)) * 0.15 * np.exp(-np.arange(int(0.004 * sr)) / (0.001 * sr))
    y[:len(click)] += click
    return y * 10 ** (level_db / 20)


def render(manifest: dict, tower: dict, out_wav: str | Path, sr: int = 44100, seed: int = 2) -> None:
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    total = manifest["duration_s"] * tower["clock_ratio"] + tower["lead_in_s"] + 3
    y = np.zeros(int(total * sr))
    last_strike = {}
    for e in manifest["events"]:
        w = e["wire"]; i = w - 1
        if w in tower["dead"] or e["pulse_ms"] < tower["min_pulse_ms"]:
            continue
        if w in tower["flaky"] and rng.random() < tower["flaky"][w]:
            continue
        if w in last_strike and (e["t"] - last_strike[w]) * 1000 < tower["rearm_ms"][i]:
            continue
        last_strike[w] = e["t"]
        m = tower["midi"][i] + (tower["cents"][i] + tower["global_cents"]) / 100
        f0 = 440 * 2 ** ((m - 69) / 12)
        t60 = float(np.interp(f0, [100, 1000], [6.0, 1.5]))
        lvl = tower["level_db"][i] - 6 + (0 if e["pulse_ms"] >= 10 else -1.5)
        s = _strike(f0, min(t60 * 1.2, 8), sr, lvl, tower["partials"], t60)
        t_obs = tower["lead_in_s"] + e["t"] * tower["clock_ratio"] + tower["latency_ms"][i] / 1000
        k = int(t_obs * sr)
        seg = y[k:k + len(s)]
        seg += s[:len(seg)]
    # room: a short diffuse tail, then wind/traffic rumble and mic hiss
    ir = rng.standard_normal(int(0.25 * sr)) * np.exp(-np.arange(int(0.25 * sr)) / (0.05 * sr)) * 0.015
    ir[0] = 1
    y = np.convolve(y, ir)[:len(y)]
    rumble = np.cumsum(rng.standard_normal(len(y))); rumble -= np.convolve(rumble, np.ones(2000) / 2000, "same")
    y += rumble / (np.abs(rumble).max() + 1e-9) * 0.01 + rng.standard_normal(len(y)) * 0.002
    y /= np.abs(y).max() * 1.1
    sf.write(str(out_wav), y.astype(np.float32), sr)


def save_truth(tower: dict, path: str | Path) -> None:
    t = dict(tower)
    t["flaky"] = {str(k): v for k, v in tower["flaky"].items()}
    Path(path).write_text(json.dumps(t, indent=1))
