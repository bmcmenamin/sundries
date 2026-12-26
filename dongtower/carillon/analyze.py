"""Turn a phone recording of the test sequence into a tower profile.

Steps
  1. onset envelope of the recording (spectral flux)
  2. line the known sequence up against it (cross-correlation), then refine
     with a linear fit so phone-vs-Pi clock drift doesn't matter
  3. per scan strike: heard or not, pitch, overtones, level, decay
  4. per wire: status (ok / out_of_tune / unreliable / dead), relative latency
  5. pulse sweep -> shortest pulse the tower registers
     rearm sweep -> fastest re-strike per wire
  6. roughness table between every pair of wires, from the measured overtones

Pitch/overtone measurement uses the spectrum *after* a strike minus the
spectrum *before* it, so the previous note still ringing doesn't get mistaken
for the new one.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

from . import NUM_WIRES, roughness
from .audio import load_mono
from .profile import NoteInfo, Profile, note_name

HOP = 128
NFFT = 1024
TUNE_TOLERANCE_CENTS = 25.0
SPREAD_TOLERANCE_CENTS = 15.0
MIN_SNR_DB = 12.0
EXPECTED_WINDOW_CENTS = 70.0   # search this far either side of a wire's expected pitch


# --------------------------------------------------------------------------- onsets
def onset_envelope(x: np.ndarray, sr: int) -> np.ndarray:
    f, t, Z = signal.stft(x, sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    mag = np.log1p(1000 * np.abs(Z[f > 80]))
    flux = np.maximum(0, np.diff(mag, axis=1)).sum(axis=0)
    flux = np.concatenate([[0], flux])
    # remove slow background (wind, traffic), keep the sharp rises
    base = median_filter(flux, size=int(0.6 * sr / HOP) | 1)
    env = np.maximum(0, flux - base)
    return env / (np.percentile(env, 99.5) + 1e-12)


def frame_time(i, sr):  # centre of the analysis window for flux frame i
    return (i * HOP + NFFT / 2) / sr


def pick_peaks(env, sr):
    mad = np.median(np.abs(env - np.median(env))) + 1e-9
    h = np.median(env) + 8 * mad
    pk, props = signal.find_peaks(env, height=max(h, 0.04), distance=max(1, int(0.008 * sr / HOP)))
    return np.array([frame_time(i, sr) for i in pk]), props["peak_heights"]


# --------------------------------------------------------------------------- alignment
def coarse_offset(env, sr, events) -> float:
    fr = sr / HOP
    times = np.array([e["t"] for e in events])
    n = int((times.max() + 1) * fr) + 1
    train = np.zeros(n)
    train[(times * fr).astype(int)] = 1
    train = np.convolve(train, signal.windows.gaussian(int(0.08 * fr) | 1, std=0.02 * fr), "same")
    c = signal.correlate(env, train, mode="full", method="fft")
    lags = np.arange(-len(train) + 1, len(env))
    ok = lags >= -int(1.0 * fr)
    best = lags[ok][np.argmax(c[ok])]
    return frame_time(best, sr) - NFFT / 2 / sr


def nearest(peaks, t, lo, hi):
    """Index of the peak nearest t within [t+lo, t+hi], or None."""
    i = np.searchsorted(peaks, t + lo)
    best, bd = None, 1e9
    while i < len(peaks) and peaks[i] <= t + hi:
        d = abs(peaks[i] - t)
        if d < bd:
            best, bd = i, d
        i += 1
    return best


def fit_clock(events, peaks, b0):
    """Fit t_obs = a * t_seq + b using scan + sync strikes (robust)."""
    ts, to = [], []
    for e in events:
        if e["section"] not in ("scan", "sync"):
            continue
        j = nearest(peaks, e["t"] + b0, -0.04, 0.08)
        if j is not None:
            ts.append(e["t"]); to.append(peaks[j])
    ts, to = np.array(ts), np.array(to)
    a, b = 1.0, b0
    keep = np.ones(len(ts), bool)
    for _ in range(4):
        a, b = np.polyfit(ts[keep], to[keep], 1)
        r = to - (a * ts + b)
        keep = np.abs(r - np.median(r[keep])) < max(0.015, 3 * np.std(r[keep]))
    return a, b


# --------------------------------------------------------------------------- spectra
def _spec(x, sr, t0, dur, nfft=1 << 17):
    i0, i1 = int(t0 * sr), int((t0 + dur) * sr)
    if i0 < 0 or i1 > len(x):
        return None
    seg = x[i0:i1] * np.hanning(i1 - i0)
    return np.abs(np.fft.rfft(seg, nfft))


def strike_spectrum(x, sr, t, dur=0.5):
    post = _spec(x, sr, t + 0.03, dur)
    pre = _spec(x, sr, t - 0.02 - dur, dur)
    if post is None or pre is None:
        return None, None
    freqs = np.fft.rfftfreq(1 << 17, 1 / sr)
    return freqs, np.maximum(post - pre, 0)


def _interp_peak(freqs, mag, k):
    if 0 < k < len(mag) - 1:
        a, b, c = np.log(mag[k - 1:k + 2] + 1e-12)
        p = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
        return freqs[k] + p * (freqs[1] - freqs[0]), np.exp(b - 0.25 * (a - c) * p)
    return freqs[k], mag[k]


def measure_strike(x, sr, t, expected_hz=None):
    """-> dict(f0, level, snr_db, partials) or None if nothing new sounded.

    With `expected_hz` (the pitch this wire is supposed to play) the note is the
    strongest peak within EXPECTED_WINDOW_CENTS of it. A tine rings several
    unrelated partials, so "the lowest strong peak" is often not the note."""
    freqs, d = strike_spectrum(x, sr, t)
    if freqs is None:
        return None
    band = (freqs > 60) & (freqs < 12000)
    floor = np.median(d[band]) + 1e-12
    pk, _ = signal.find_peaks(d * band, prominence=floor * 20)
    if expected_hz is not None:
        win = 2 ** (EXPECTED_WINDOW_CENTS / 1200)
        near = pk[(freqs[pk] > expected_hz / win) & (freqs[pk] < expected_hz * win)]
        if len(near) == 0:
            return {"heard": False, "snr_db": 0.0}
        k0 = near[np.argmax(d[near])]
        snr = 20 * np.log10(d[k0] / floor)
        if snr < MIN_SNR_DB + 20:
            return {"heard": False, "snr_db": round(float(snr) - 20, 1)}
        f0, a0 = _interp_peak(freqs, d, k0)
    else:
        if len(pk) == 0:
            return None
        mags = d[pk]
        snr = 20 * np.log10(mags.max() / floor)
        if snr < MIN_SNR_DB + 20:  # floor of a 2^17 zero-padded diff spectrum sits ~20 dB low
            return {"heard": False, "snr_db": round(float(snr) - 20, 1)}
        strong = pk[mags >= 0.25 * mags.max()]
        k0 = strong.min()
        f0, a0 = _interp_peak(freqs, d, k0)
    parts = []
    for k in pk:
        f, a = _interp_peak(freqs, d, k)
        if f > 1.3 * f0 and a >= a0 * 10 ** (-35 / 20):
            parts.append((f / f0, 20 * np.log10(a / a0)))
    parts.sort(key=lambda p: -p[1])
    return {"heard": True, "f0": float(f0), "level": float(20 * np.log10(a0)),
            "snr_db": round(float(snr) - 20, 1), "partials": parts[:10]}


def partial_tracks(x, sr, t, freqs, dur=0.82):
    """For each frequency: (T60 seconds, level in dB at the moment of the strike).

    Fits a straight line to the dB track after the strike and extrapolates back
    to the strike, so fast-fading overtones aren't under-counted the way a
    window-averaged spectrum would."""
    i0, i1 = int((t + 0.03) * sr), int((t + 0.03 + dur) * sr)
    if i1 > len(x):
        return [None] * len(freqs)
    f, tt, Z = signal.stft(x[i0:i1], sr, nperseg=4096, noverlap=4096 - 512, boundary=None, padded=False)
    mag = np.abs(Z)
    out = []
    for fr in freqs:
        band = (f > fr * 0.985) & (f < fr * 1.015)
        if not band.any() or len(tt) < 4:
            out.append((None, None)); continue
        db = 20 * np.log10(mag[band].max(axis=0) + 1e-12)
        since = tt + 0.03                          # seconds since the strike
        keep = db > db.max() - 45                  # ignore frames lost in the noise
        if keep.sum() < 3:
            out.append((0.1, float(db.max()))); continue
        slope, icept = np.polyfit(since[keep], db[keep], 1)
        t60 = float(np.clip(-60 / slope, 0.05, 30)) if slope < -0.5 else 30.0
        out.append((t60, float(icept)))
    return out


def merge_partials(lists, min_count):
    flat = sorted((tuple(p) for l in lists for p in l), key=lambda p: p[0])
    clusters = []
    for p in flat:
        if clusters and abs(p[0] / clusters[-1][-1][0] - 1) < 0.02:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    out = []
    for cl in clusters:
        if len(cl) < min_count:
            continue
        row = [round(float(np.mean([c[0] for c in cl])), 3), round(float(np.mean([c[1] for c in cl])), 1)]
        t60s = [c[2] for c in cl if len(c) > 2 and c[2]]
        if t60s:
            row.append(round(float(np.median(t60s)), 2))      # [ratio, dB, T60 s]
        out.append(row)
    return sorted(out, key=lambda p: -p[1])[:8]


# --------------------------------------------------------------------------- main
def analyze(recording, manifest_path, out_profile=None, base_midi=None) -> tuple[Profile, str]:
    """`base_midi`: the MIDI note wire 1 is supposed to play (wires climb chromatically from
    there). Given, each wire is measured at its own expected pitch; omitted, the pitch is
    guessed from the spectrum alone."""
    manifest = json.loads(Path(manifest_path).read_text())
    events = manifest["events"]

    def expected_hz(wire):
        return None if base_midi is None else float(440 * 2 ** ((base_midi + wire - 1 - 69) / 12))

    x, sr = load_mono(recording)
    env = onset_envelope(x, sr)
    peaks, heights = pick_peaks(env, sr)

    b0 = coarse_offset(env, sr, events)
    a, b = fit_clock(events, peaks, b0)
    seq_to_rec = lambda t: a * t + b  # noqa: E731

    # ---- scan: per-strike measurements
    per_wire = {w: [] for w in range(1, NUM_WIRES + 1)}
    for e in events:
        if e["section"] != "scan":
            continue
        te = seq_to_rec(e["t"])
        j = nearest(peaks, te, -0.03, 0.06)
        t_on = peaks[j] if j is not None else te
        m = measure_strike(x, sr, t_on, expected_hz(e["wire"]))
        heard = bool(j is not None and m and m.get("heard"))
        rec = {"heard": heard, "t": t_on, "resid_ms": (t_on - te) * 1000 if j is not None else None}
        if heard:
            rec.update(m)
            tr = partial_tracks(x, sr, t_on, [m["f0"]] + [m["f0"] * r for r, _ in m["partials"]])
            (t60_f0, db_f0), rest = tr[0], tr[1:]
            rec["t60"] = t60_f0
            if db_f0 is not None:
                rec["partials"] = [(r, round(db0 - db_f0, 1) if db0 is not None else db, t6)
                                   for (r, db), (t6, db0) in zip(m["partials"], rest)]
        per_wire[e["wire"]].append(rec)

    # ---- per wire summary
    raw = []
    for w, recs in per_wire.items():
        heard = [r for r in recs if r["heard"]]
        info = {"wire": w, "n": len(recs), "heard": heard}
        if heard:
            fs = np.array([r["f0"] for r in heard])
            mf = 69 + 12 * np.log2(fs / 440)
            info["midi_float"] = float(np.median(mf))
            info["spread_cents"] = float((mf.max() - mf.min()) * 100)
            info["f0"] = float(440 * 2 ** ((info["midi_float"] - 69) / 12))
        raw.append(info)

    devs = np.array([(r["midi_float"] * 100 + 50) % 100 - 50 for r in raw if "midi_float" in r])
    ang = devs / 100 * 2 * np.pi
    global_c = float(np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi) * 100) if len(devs) else 0.0

    lat_all = [r["resid_ms"] for i in raw for r in i["heard"] if r["resid_ms"] is not None]
    lat_med = float(np.median(lat_all)) if lat_all else 0.0
    max_level = max((r["level"] for i in raw for r in i["heard"]), default=0.0)

    notes = []
    for r in raw:
        n = NoteInfo(wire=r["wire"], hits=f"{len(r['heard'])}/{r['n']}", notes=[])
        if not r["heard"]:
            n.status = "dead"
            n.notes.append("never heard")
            notes.append(n)
            continue
        mf = r["midi_float"] - global_c / 100
        n.midi = int(round(mf)) if base_midi is None else base_midi + r["wire"] - 1
        n.cents = round((mf - n.midi) * 100, 1)
        n.freq_hz = round(r["f0"], 2)
        lats = [h["resid_ms"] for h in r["heard"] if h["resid_ms"] is not None]
        n.latency_ms = round(float(np.median(lats)) - lat_med, 1) if lats else None
        n.level_db = round(float(np.median([h["level"] for h in r["heard"]])) - max_level, 1)
        t60s = [h["t60"] for h in r["heard"] if h.get("t60")]
        n.t60_s = round(float(np.median(t60s)), 2) if t60s else None
        n.partials = merge_partials([h["partials"] for h in r["heard"]],
                                    min_count=max(1, len(r["heard"]) // 2 + len(r["heard"]) % 2))
        n.status = "ok"
        if len(r["heard"]) < r["n"]:
            n.status = "unreliable"
            n.notes.append(f"missed {r['n'] - len(r['heard'])} of {r['n']} test strikes")
        if r["spread_cents"] > SPREAD_TOLERANCE_CENTS:
            n.status = "unreliable"
            n.notes.append(f"pitch varied {r['spread_cents']:.0f} cents between strikes")
        if abs(n.cents) > TUNE_TOLERANCE_CENTS and n.status == "ok":
            n.status = "out_of_tune"
        if abs(n.cents) > TUNE_TOLERANCE_CENTS:
            n.notes.append(f"{n.cents:+.0f} cents off")
        notes.append(n)

    # duplicate / missing pitches
    by_midi = {}
    for n in notes:
        if n.midi is not None:
            by_midi.setdefault(n.midi, []).append(n.wire)
    dupes = {note_name(m): ws for m, ws in by_midi.items() if len(ws) > 1}
    lat_by_wire = {n.wire: (n.latency_ms or 0.0) + lat_med for n in notes}

    def heard_at(w, t_seq, lo=-0.015, hi=0.02):
        te = seq_to_rec(t_seq) + lat_by_wire.get(w, lat_med) / 1000
        j = nearest(peaks, te, lo, hi)
        return j

    # ---- pulse sweep
    pulse_rows = []
    for e in events:
        if e["section"] != "pulse":
            continue
        j = heard_at(e["wire"], e["t"], -0.02, 0.03)
        m = measure_strike(x, sr, peaks[j], expected_hz(e["wire"])) if j is not None else None
        ok = bool(j is not None and m and m.get("heard"))
        pulse_rows.append({"wire": e["wire"], "pulse_ms": e["pulse_ms"], "heard": ok,
                           "level_db": round(m["level"] - max_level, 1) if ok else None})
    pulses = sorted({r["pulse_ms"] for r in pulse_rows}, reverse=True)
    min_pulse = None
    for p in pulses:
        if all(r["heard"] for r in pulse_rows if r["pulse_ms"] == p):
            min_pulse = p
        else:
            break
    rec_pulse = None
    if min_pulse is not None:
        rec_pulse = float(min(40.0, max(2 * min_pulse, min_pulse + 5)))

    # ---- rearm sweep
    rearm_rows = []
    pairs = {}
    for e in events:
        if e["section"] == "rearm":
            pairs.setdefault((e["wire"], e["gap_ms"]), {})[e["pair"]] = e
    # A strike's own attack leaves a few small bumps in the onset envelope for
    # ~50 ms, so "a peak near where strike b should be" isn't proof. Compare
    # against single strikes of the same wire at the same delay (scan strikes
    # are the control) and require a clearly bigger bump.
    fr = sr / HOP

    def env_max(t0, t1):
        i0, i1 = int(t0 * fr), int(t1 * fr) + 1
        return float(env[max(0, i0):max(i0 + 1, i1)].max()) if i1 > 0 else 0.0

    for (w, g), pr in pairs.items():
        ja = heard_at(w, pr["a"]["t"])
        if ja is None:
            rearm_rows.append({"wire": w, "gap_ms": g, "result": "inconclusive"}); continue
        ta = peaks[ja]
        d = g / 1000 * a
        b_val = env_max(ta + d - 0.010, ta + d + 0.012)
        ctrl = [env_max(h["t"] + d - 0.010, h["t"] + d + 0.012) for h in per_wire[w] if h["heard"]]
        ctrl_val = max(ctrl) if ctrl else 0.0
        a_val = env_max(ta - 0.004, ta + 0.004)
        ok = b_val > max(2.5 * ctrl_val, 0.2 * a_val)
        rearm_rows.append({"wire": w, "gap_ms": g, "result": "heard" if ok else "missed",
                           "bump": round(b_val, 3), "control": round(ctrl_val, 3)})
    rearm_by_wire = {}
    for w in sorted({r["wire"] for r in rearm_rows}):
        rows = sorted([r for r in rearm_rows if r["wire"] == w and r["result"] != "inconclusive"],
                      key=lambda r: -r["gap_ms"])
        best = None
        for r in rows:
            if r["result"] == "heard":
                best = r["gap_ms"]
            else:
                break
        rearm_by_wire[w] = best
    measured = [v for v in rearm_by_wire.values() if v]
    rec_rearm = float(np.ceil(max(measured) * 1.3 / 5) * 5) if measured else None
    # one global re-arm, from the single wire that was swept (no per-wire values)

    # ---- roughness
    freqs = [n.freq_hz for n in notes]
    plists = [n.partials for n in notes]
    midis = [n.midi for n in notes]
    good = [n for n in notes if n.status == "ok"]   # interval averages: healthy wires only

    prof = Profile(
        notes=notes, global_cents_offset=round(global_c, 1), assumed=False,
        pulse_ms=rec_pulse or 40.0, rearm_ms=rec_rearm or 250.0,
        source=str(Path(recording).name),
        extra={
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "clock_ratio": round(float(a), 6), "sequence_starts_at_s": round(float(b), 3),
            "pulse_sweep": {"min_reliable_ms": min_pulse, "rows": pulse_rows},
            "rearm_sweep": {"min_gap_ms_by_wire": rearm_by_wire, "rows": rearm_rows,
                            "note": "gaps are strike-start to strike-start"},
            "duplicate_pitches": dupes,
            "roughness_by_interval": roughness.by_interval([n.midi for n in good], [n.freq_hz for n in good],
                                                           [n.partials for n in good]),
            "roughness_note": "interval averages use only wires with status ok; the matrix has every wire",
            "roughness_matrix": roughness.matrix(freqs, plists),
        })
    if out_profile:
        prof.save(out_profile)
    return prof, report(prof)


# --------------------------------------------------------------------------- report
def report(p: Profile) -> str:
    L = []
    L.append(f"Tower profile from {p.source}")
    L.append(f"Tower tuning: {p.global_cents_offset:+.0f} cents vs A440 (all notes judged relative to this)")
    playable = [n for n in p.notes if n.midi is not None]
    if playable:
        lo, hi = min(n.midi for n in playable), max(n.midi for n in playable)
        L.append(f"Range heard: {note_name(lo)} – {note_name(hi)}")
    L.append("")
    L.append("wire  note  status       cents  latency  level   T60   hits")
    for n in p.notes:
        L.append(f"{n.wire:>4}  {note_name(n.midi):<4}  {n.status:<11} "
                 f"{'' if n.cents is None else f'{n.cents:+5.0f}':>6}  "
                 f"{'' if n.latency_ms is None else f'{n.latency_ms:+5.1f}ms':>7}  "
                 f"{'' if n.level_db is None else f'{n.level_db:+5.1f}':>5}  "
                 f"{'' if n.t60_s is None else f'{n.t60_s:4.1f}s':>5}  {n.hits}"
                 + (f"   ({'; '.join(n.notes)})" if n.notes else ""))
    ex = p.extra
    problems = [n for n in p.notes if n.status != "ok"]
    L.append("")
    L.append("Health check: " + ("all 25 wires OK" if not problems else
             ", ".join(f"wire {n.wire} {n.status.replace('_', ' ')}" for n in problems)))
    if ex.get("duplicate_pitches"):
        L.append("Same pitch on several wires: " +
                 ", ".join(f"{k} on wires {v}" for k, v in ex["duplicate_pitches"].items()))
    order = [n.wire for n in sorted(playable, key=lambda n: n.midi)]
    if order != sorted(order):
        L.append("Wires are not in pitch order -- the profile's wire->note map takes care of this.")
    ps = ex["pulse_sweep"]
    L.append("")
    if ps["rows"]:
        L.append(f"Shortest pulse that always registered: {ps['min_reliable_ms']} ms  -> use {p.pulse_ms:.0f} ms")
    else:
        L.append(f"Pulse: fixed at {p.pulse_ms:.0f} ms (no pulse sweep in this test)")
    # loudness vs pulse, per wire relative to its longest pulse (mic/room colour cancels out)
    lv = {}
    for w in {r["wire"] for r in ps["rows"]}:
        rows = [r for r in ps["rows"] if r["wire"] == w and r["heard"]]
        if not rows:
            continue
        ref = max(rows, key=lambda r: r["pulse_ms"])["level_db"]
        for r in rows:
            lv.setdefault(r["pulse_ms"], []).append(r["level_db"] - ref)
    if len(lv) > 2:
        means = {k: float(np.mean(v)) for k, v in lv.items()}
        spread = max(means.values()) - min(means.values())
        L.append(f"Loudness across pulse lengths varies by {spread:.1f} dB "
                 + ("-> pulse length gives no useful dynamics" if spread < 3
                    else "-> pulse length may work as dynamics: " +
                    ", ".join(f"{k}ms {v:+.1f}dB" for k, v in sorted(means.items(), reverse=True))))
    rs = ex["rearm_sweep"]["min_gap_ms_by_wire"]
    if rs:
        L.append("Fastest re-strike heard: " + ", ".join(f"wire {w}: {g} ms" for w, g in rs.items())
                 + f"  -> default re-arm {p.rearm_ms:.0f} ms")
    bi = ex["roughness_by_interval"]
    if bi:
        L.append("")
        L.append("Interval roughness, relative to the average interval (1.0 = average):")
        items = list(bi.items())
        for chunk in (items[:12], items[12:]):
            if not chunk:
                continue
            L.append("        " + " ".join(f"{k:>5}" for k, _ in chunk))
            L.append("  tower " + " ".join(f"{v['tower_rel']:5.2f}" for _, v in chunk))
            L.append("  piano " + " ".join(f"{v['ref_rel']:5.2f}" for _, v in chunk))
        worse = [roughness.plain_name(v["semitones"]) for v in bi.values() if v["ratio"] > 1.3 and v["tower_rel"] >= 0.8]
        L.append("  Rougher here than on a normal instrument: " + (", ".join(worse) if worse else "nothing stands out"))
    L.append("")
    L.append("Levels are approximate: they include the mic's and the surroundings' colouring.")
    return "\n".join(L)
