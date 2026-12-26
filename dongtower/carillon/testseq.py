"""The fixed test sequence.

The Pi plays this (wire-addressed, with an explicit pulse length per strike);
you record it on a phone and upload the recording. Because the sequence is
fixed and known, the analyzer can line the recording up against it and say
exactly which strikes were heard -- so the same run doubles as a dead-note
health check.

Sections
  sync    irregular strikes on one wire, so alignment can't lock on the wrong beat
  scan    four chromatic scales (up, down, up, down) -> pitch, delay, level, dead notes
  rearm   pairs of strikes on one mid-range wire with shrinking gaps -> the global re-arm time

The pulse sweep was dropped (2026-12-26): the pulse is fixed at SCAN_PULSE_MS. The analyzer
still reads a pulse section if an older sequence file has one.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import NUM_WIRES

VERSION = 4
SYNC_WIRE = 13
SYNC_OFFSETS = [0.0, 0.35, 1.25, 1.55, 2.80]          # deliberately uneven
SCAN_PULSE_MS = 40
REARM_WIRE = 14                                        # mid-range, even wire: the one note swept for the global re-arm
REARM_GAPS_MS = [500, 350, 250, 180, 130, 100, 75, 55, 40, 30]   # strike-start to strike-start
REARM_PULSE_MS = 20


def build(repeats: int = 4, scan_spacing: float = 1.0) -> dict:
    """Sync strikes, then `repeats` chromatic scales, alternately up and down."""
    sync = [{"t": off, "wire": SYNC_WIRE, "pulse_ms": SCAN_PULSE_MS, "section": "sync"}
            for off in SYNC_OFFSETS]
    start = SYNC_OFFSETS[-1] + 2.5
    wires = range(1, NUM_WIRES + 1)
    scan = [{"t": round(start + (r * NUM_WIRES + i) * scan_spacing, 4), "wire": w,
             "pulse_ms": SCAN_PULSE_MS, "section": "scan", "rep": r}
            for r in range(repeats)
            for i, w in enumerate(wires if r % 2 == 0 else reversed(wires))]
    rearm_start = start + repeats * NUM_WIRES * scan_spacing + 1.5
    # pair k starts after every earlier pair has finished and its tine has had 1.2 s to quieten
    pair_starts = [rearm_start + sum(g / 1000 + 1.2 for g in REARM_GAPS_MS[:k]) for k in range(len(REARM_GAPS_MS))]
    rearm = [{"t": round(t0 + dt, 4), "wire": REARM_WIRE, "pulse_ms": REARM_PULSE_MS,
              "section": "rearm", "pair": pair, "gap_ms": g}
             for t0, g in zip(pair_starts, REARM_GAPS_MS)
             for pair, dt in (("a", 0.0), ("b", g / 1000))]
    duration = pair_starts[-1] + REARM_GAPS_MS[-1] / 1000 + 3.2
    return {"version": VERSION, "num_wires": NUM_WIRES, "duration_s": round(duration, 3),
            "repeats": repeats, "scan_spacing_s": scan_spacing, "events": sync + scan + rearm}


def save(path: str | Path, **kw) -> dict:
    m = build(**kw)
    Path(path).write_text(json.dumps(m, indent=1))
    return m


def is_current(path: str | Path) -> bool:
    """True if the file on disk is the sequence this code would write."""
    try:
        return json.loads(Path(path).read_text()).get("version") == VERSION
    except (OSError, ValueError):
        return False
