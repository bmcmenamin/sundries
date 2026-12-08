"""The fixed test sequence.

The Pi plays this (wire-addressed, with an explicit pulse length per strike);
you record it on a phone and upload the recording. Because the sequence is
fixed and known, the analyzer can line the recording up against it and say
exactly which strikes were heard -- so the same run doubles as a dead-note
health check.

Sections
  sync    irregular strikes on one wire, so alignment can't lock on the wrong beat
  scan    every wire, `repeats` times -> pitch, level, partials, relative latency, dead notes
  pulse   a few wires at shrinking pulse lengths -> shortest pulse the tower registers
  rearm   strike pairs on a few wires with shrinking gaps -> fastest re-strike per wire
"""
from __future__ import annotations

import json
from pathlib import Path

from . import NUM_WIRES

SYNC_WIRE = 13
SYNC_OFFSETS = [0.0, 0.35, 1.25, 1.55, 2.80]          # deliberately uneven
PULSE_STEPS_MS = [40, 25, 15, 10, 7, 5, 3, 2, 1]
REARM_GAPS_MS = [500, 350, 250, 180, 130, 100, 75, 55, 40, 30]
SWEEP_WIRES = [1, 13, 25]                              # low / mid / high
SCAN_PULSE_MS = 40                                     # comfortably long for the scan
REARM_PULSE_MS = 20   # gaps are start-to-start, so the release time is gap - pulse


def build(repeats: int = 3, scan_spacing: float = 1.0, sweep_wires=SWEEP_WIRES) -> dict:
    ev = []
    t = 0.0

    def add(wire, pulse, section, **tag):
        ev.append({"t": round(t, 4), "wire": wire, "pulse_ms": pulse,
                   "section": section, **tag})

    for off in SYNC_OFFSETS:
        t = off
        add(SYNC_WIRE, SCAN_PULSE_MS, "sync")
    t = SYNC_OFFSETS[-1] + 2.5

    for r in range(repeats):
        for w in range(1, NUM_WIRES + 1):
            add(w, SCAN_PULSE_MS, "scan", rep=r)
            t += scan_spacing
    t += 1.5

    # wires interleaved so the same tine is never re-struck while still loud
    for p in PULSE_STEPS_MS:
        for w in sweep_wires:
            add(w, p, "pulse")
            t += 1.0
    t += 1.0

    for g in REARM_GAPS_MS:
        for w in sweep_wires:
            add(w, REARM_PULSE_MS, "rearm", pair="a", gap_ms=g)
            t += g / 1000
            add(w, REARM_PULSE_MS, "rearm", pair="b", gap_ms=g)
            t += 1.2
    duration = t + 2.0
    return {"version": 1, "num_wires": NUM_WIRES, "duration_s": round(duration, 3),
            "repeats": repeats, "scan_spacing_s": scan_spacing, "events": ev}


def save(path: str | Path, **kw) -> dict:
    m = build(**kw)
    Path(path).write_text(json.dumps(m, indent=1))
    return m
