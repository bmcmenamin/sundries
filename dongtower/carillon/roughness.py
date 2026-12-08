"""How harsh two tines sound together, from their measured overtones.

Uses the Plomp-Levelt sensory-dissonance curve in Sethares' parameterisation:
every pair of partials that are close-but-not-identical in frequency adds
roughness, weighted by the quieter one's amplitude. Summing over all partials
of two notes gives that interval's roughness *on this instrument* -- which is
the thing the arrangement linter cares about (e.g. whether thirds are sour).
"""
from __future__ import annotations

import numpy as np

B1, B2 = 3.5, 5.75
DSTAR, S1, S2 = 0.24, 0.0207, 18.96


def _pair(f1, a1, f2, a2) -> float:
    fmin = np.minimum(f1, f2)
    s = DSTAR / (S1 * fmin + S2)
    df = np.abs(f2 - f1)
    return float(np.sum(np.minimum(a1, a2) * (np.exp(-B1 * s * df) - np.exp(-B2 * s * df))))


def spectrum(f0: float, partials: list[list[float]]):
    """[ratio, dB] list (fundamental implied) -> (freqs, linear amps)."""
    fr = [f0] + [f0 * p[0] for p in partials]          # entries: [ratio, dB] or [ratio, dB, T60]
    am = [1.0] + [10 ** (p[1] / 20) for p in partials]
    return np.array(fr), np.array(am)


def between(spec_a, spec_b) -> float:
    fa, aa = spec_a
    fb, ab = spec_b
    F1, F2 = np.meshgrid(fa, fb)
    A1, A2 = np.meshgrid(aa, ab)
    return _pair(F1, A1, F2, A2)


def harmonic_reference(f0: float, n: int = 6):
    """A plain harmonic tone (piano/voice-like) to compare the tower against."""
    k = np.arange(1, n + 1)
    return f0 * k, 0.88 ** (k - 1)


def matrix(freqs: list[float | None], partial_lists: list[list]) -> list[list[float | None]]:
    specs = [spectrum(f, p) if f else None for f, p in zip(freqs, partial_lists)]
    n = len(specs)
    M = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if specs[i] is not None and specs[j] is not None and i != j:
                M[i][j] = round(between(specs[i], specs[j]), 4)
    return M


INTERVAL_NAMES = {1: "m2", 2: "M2", 3: "m3", 4: "M3", 5: "P4", 6: "TT", 7: "P5", 8: "m6",
                  9: "M6", 10: "m7", 11: "M7", 12: "P8", 13: "m9", 14: "M9", 15: "m10", 16: "M10",
                  17: "P11", 18: "TT+8", 19: "P12", 20: "m13", 21: "M13", 22: "m14", 23: "M14", 24: "P15"}


_SIMPLE = {1: "min 2nd", 2: "maj 2nd", 3: "min 3rd", 4: "maj 3rd", 5: "4th", 6: "tritone", 7: "5th",
           8: "min 6th", 9: "maj 6th", 10: "min 7th", 11: "maj 7th", 12: "octave"}


def plain_name(semis: int) -> str:
    """'maj 3rd', or for compound intervals 'maj 3rd + 8ve'; 24 = '2 octaves'."""
    if semis <= 12:
        return _SIMPLE[semis]
    return "2 octaves" if semis == 24 else f"{_SIMPLE[semis - 12]} + 8ve"


def by_interval(midis: list[int | None], freqs: list[float | None], partial_lists: list[list]) -> dict:
    """Average roughness per interval size, and the ratio vs. a harmonic tone at the same pitches.

    Pass only trustworthy wires here (the analyzer leaves out out-of-tune and
    unreliable ones) so one broken tine doesn't colour the whole instrument;
    the per-pair matrix keeps every wire.

    tower_rel / ref_rel: roughness of the interval relative to the average interval,
    on the tower and on a harmonic tone. ratio = tower_rel / ref_rel; ratio > 1 means
    the interval stands out as rougher on the tower than it would on a 'normal'
    instrument -- that's the number that says how much, e.g., the third matters.
    """
    pts = [(m, f, p) for m, f, p in zip(midis, freqs, partial_lists) if m is not None and f]
    raw = {}
    for semis in range(1, 25):
        tower, ref = [], []
        for m1, f1, p1 in pts:
            for m2, f2, p2 in pts:
                if m2 - m1 == semis:
                    tower.append(between(spectrum(f1, p1), spectrum(f2, p2)))
                    ref.append(between(harmonic_reference(f1), harmonic_reference(f1 * 2 ** (semis / 12))))
        if tower:
            raw[semis] = (float(np.mean(tower)), float(np.mean(ref)), len(tower))
    if not raw:
        return {}
    # Compare *shape*, not overall level: a purer-sounding instrument is less
    # rough everywhere, but what matters is which intervals stand out.
    mt = np.mean([v[0] for v in raw.values()])
    mr = np.mean([v[1] for v in raw.values()])
    out = {}
    for semis, (t, r, n) in raw.items():
        out[INTERVAL_NAMES[semis]] = {
            "semitones": semis, "label": plain_name(semis), "tower": round(t, 4), "harmonic_ref": round(r, 4),
            "tower_rel": round(t / mt, 2), "ref_rel": round(r / mr, 2),
            "ratio": round((t / mt) / max(r / mr, 1e-9), 2), "pairs": n}
    return out
