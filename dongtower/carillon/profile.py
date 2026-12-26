"""Tower profile: what each wire actually plays, plus timing limits.

A profile is produced by `carillon analyze` from a recording of the test
sequence. Until a real recording exists, `carillon default-profile` writes an
assumed chromatic profile so the validator can still run.

Note statuses
  ok           plays, in tune
  out_of_tune  plays, but more than `tune_tolerance_cents` off the tower's own tuning
  unreliable   some test strikes missed, or pitch inconsistent between strikes
  dead         never heard
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from . import NUM_WIRES

PLAYABLE = ("ok", "out_of_tune", "unreliable")

# Fallbacks used when a profile has no measured timing yet. Deliberately
# conservative; the analyzer replaces them with measured values.
DEFAULT_PULSE_MS = 30.0   # 2x the 15 ms shortest pulse that always sounded (tower test 2026-12-24)
DEFAULT_REARM_MS = 250.0


@dataclass
class NoteInfo:
    wire: int
    status: str = "ok"
    midi: int | None = None          # nearest MIDI note, after removing the tower's global offset
    freq_hz: float | None = None
    cents: float | None = None       # deviation from the tower's own tuning (global offset removed)
    hits: str | None = None          # e.g. "3/3"
    latency_ms: float | None = None  # relative to the tower median; positive = sounds late
    level_db: float | None = None    # relative to the loudest wire
    t60_s: float | None = None
    rearm_ms: float | None = None    # measured min re-strike gap for this wire, if tested
    partials: list[list[float]] = field(default_factory=list)  # [ratio_to_f0, dB_rel_f0]
    notes: list[str] = field(default_factory=list)


@dataclass
class Profile:
    notes: list[NoteInfo]
    global_cents_offset: float = 0.0
    pulse_ms: float = DEFAULT_PULSE_MS
    rearm_ms: float = DEFAULT_REARM_MS
    assumed: bool = True             # True until built from a real recording
    source: str | None = None
    extra: dict = field(default_factory=dict)  # pulse/rearm sweep details, roughness, ...

    # ---- lookups -------------------------------------------------------
    def wire_for_midi(self, include=PLAYABLE) -> dict[int, NoteInfo]:
        """MIDI note -> best wire playing it (lowest note_cost)."""
        out: dict[int, NoteInfo] = {}
        for n in self.notes:
            if n.midi is None or n.status not in include:
                continue
            cur = out.get(n.midi)
            if cur is None or note_cost(n) < note_cost(cur):
                out[n.midi] = n
        return out

    def rearm_for(self, wire: int) -> float:
        n = self.notes[wire - 1]
        return n.rearm_ms if n.rearm_ms else self.rearm_ms

    # ---- io -------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        d = asdict(self)
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Profile":
        d = json.loads(Path(path).read_text())
        d["notes"] = [NoteInfo(**n) for n in d["notes"]]
        return cls(**d)


def default_profile(base_midi: int = 55) -> Profile:
    """Assumed: wire 1 = base_midi, chromatic upward, all in tune."""
    notes = [NoteInfo(wire=w, midi=base_midi + w - 1, notes=["assumed, not measured"])
             for w in range(1, NUM_WIRES + 1)]
    return Profile(notes=notes, assumed=True, source="default")


def note_cost(n: NoteInfo) -> float:
    """How much to avoid this wire, 0 = perfect. Only the note itself counts --
    tuning error and missed strikes -- never which intervals it makes.

    tuning: free up to 8 cents off, rising to 0.9 at ~38 cents
    misses: 1.2 x the fraction of test strikes not heard
    status floors keep it consistent with the analyzer's labels
    """
    c = abs(n.cents or 0.0)
    tune = min(1.0, max(0.0, (c - 8) / 30)) * 0.9
    miss = 0.0
    if n.hits and "/" in n.hits:
        a, b = n.hits.split("/")
        miss = 1 - int(a) / max(1, int(b))
    cost = tune + 1.2 * miss
    floor = {"out_of_tune": 0.6, "unreliable": 0.8}.get(n.status, 0.0)
    return round(max(cost, floor), 3)


MIDI_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi: int | None) -> str:
    if midi is None:
        return "?"
    return f"{MIDI_NAMES[midi % 12]}{midi // 12 - 1}"
