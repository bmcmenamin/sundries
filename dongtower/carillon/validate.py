"""Songs vs. the tower, in two separate steps.

  fit       Rewrite a song into a NEW MIDI file the tower can play:
              1. key: try every shift in +-24 semitones; pick the one that leans least on
                 weak notes (tuning error, missed test strikes). The top voice counts double.
              2. each part (track + channel) moves by whole octaves so it sits in range, then
                 notes still off the instrument move by octaves onto a playable wire, or are
                 dropped if that pitch class isn't on the tower at all
              3. several notes on one wire at the same instant -> one strike
              4. re-strikes faster than the wire's re-arm time -> later one dropped
            Only those notes change. Tracks, tempo, timing, durations, lyrics and every other
            event are kept as they were. The original file is never touched.

  validate  Check a file exactly as written; change nothing. The Pi plays files as written,
            so a song has to validate to be played. Statuses:
              PASS  every note is on a working wire, no re-strike too fast
              WARN  playable, but uses weak notes (out of tune / unreliable wires)
              FAIL  a note isn't on the tower, or re-strikes too fast -> run fit
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import mido

from .profile import PLAYABLE, Profile, note_cost, note_name

WEAK = 0.25          # note_cost at which a wire is worth mentioning
FOLD_COST = 1.0
DROP_COST = 3.0
UNISON_WINDOW_S = 0.010
DRUM_CHANNEL = 9


@dataclass
class Strike:
    t: float          # seconds
    tick: int         # absolute tick (for bar.beat)
    pitch: int        # MIDI pitch as written
    vel: int
    dur: float
    channel: int
    track: int
    on_ref: tuple = ()             # (track, message index) of the note-on
    off_ref: tuple | None = None   # ... and of its note-off
    tower_pitch: int | None = None
    wire: int | None = None


@dataclass
class Result:
    status: str = "PASS"               # PASS / WARN / FAIL
    duration_s: float = 0.0
    n_notes: int = 0
    issues: list[dict] = field(default_factory=list)
    strikes: list[Strike] = field(default_factory=list)   # what the tower will strike


@dataclass
class FitResult:
    transpose: int = 0
    n_in: int = 0
    n_kept: int = 0
    changes: list[dict] = field(default_factory=list)
    check: Result | None = None        # validate() of the written file


# --------------------------------------------------------------------------- midi in
def read_notes(path) -> tuple[list[Strike], mido.MidiFile, list[str]]:
    mf = mido.MidiFile(str(path))
    warnings = []
    tempo = 500000
    events = []
    for ti, tr in enumerate(mf.tracks):
        tick = 0
        for mi, msg in enumerate(tr):
            tick += msg.time
            events.append((tick, ti, mi, msg))
    events.sort(key=lambda e: e[0])
    secs = 0.0
    last_tick = 0
    open_notes = {}
    out = []
    drums = 0
    for tick, ti, mi, msg in events:
        secs += mido.tick2second(tick - last_tick, mf.ticks_per_beat, tempo)
        last_tick = tick
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            if msg.channel == DRUM_CHANNEL:
                drums += 1
                continue
            s = Strike(secs, tick, msg.note, msg.velocity, 0.0, msg.channel, ti, on_ref=(ti, mi))
            open_notes.setdefault((msg.channel, msg.note), []).append(s)
            out.append(s)
        elif msg.type in ("note_off", "note_on"):
            lst = open_notes.get((msg.channel, msg.note))
            if lst:
                s = lst.pop(0)
                s.dur = secs - s.t
                s.off_ref = (ti, mi)
    if drums:
        warnings.append(f"{drums} drum-channel notes ignored")
    return out, mf, warnings


def bar_beat(mf: mido.MidiFile, tick: int) -> str:
    num, den = 4, 4
    for tr in mf.tracks:
        for msg in tr:
            if msg.type == "time_signature":
                num, den = msg.numerator, msg.denominator
                break
    beat_ticks = mf.ticks_per_beat * 4 / den
    beat = tick / beat_ticks
    return f"{int(beat // num) + 1} beat {beat % num + 1:g}"


def _where(mf, s: Strike) -> str:
    return f"{s.t:6.2f}s (bar {bar_beat(mf, s.tick)})"


def _weak_report(strikes: list[Strike], profile: Profile) -> list[dict]:
    """One line per weak wire the song uses, worst first."""
    used = {}
    for s in strikes:
        used[s.wire] = used.get(s.wire, 0) + 1
    out = []
    for w, k in sorted(used.items(), key=lambda kv: -note_cost(profile.notes[kv[0] - 1]) * kv[1]):
        n = profile.notes[w - 1]
        if note_cost(n) >= WEAK:
            why = []
            if n.cents is not None and abs(n.cents) > 8:
                why.append(f"{n.cents:+.0f}¢")
            if n.hits and not n.hits.startswith(n.hits.split("/")[-1] + "/"):
                why.append(f"heard {n.hits} in test")
            out.append({"kind": "weak", "msg": f"{note_name(n.midi)} (wire {w}, {', '.join(why) or n.status}) used {k}×"})
    return out


# --------------------------------------------------------------------------- validate: check only
def validate(midi_path, profile: Profile, max_seconds: float | None = None) -> Result:
    strikes, mf, warns = read_notes(midi_path)
    r = Result(n_notes=len(strikes))
    r.issues += [{"kind": "info", "msg": w} for w in warns]
    if profile.assumed:
        r.issues.append({"kind": "info", "msg": "profile is assumed, not measured -- run the tower test"})
    if not strikes:
        r.status = "FAIL"
        r.issues.append({"kind": "error", "msg": "no notes in file"})
        return r
    playable = profile.wire_for_midi(PLAYABLE)

    on_tower = []
    for s in strikes:
        n = playable.get(s.pitch)
        if n is None:
            dead = any(x.midi == s.pitch for x in profile.notes)
            r.issues.append({"kind": "off", "t": s.t, "msg":
                             f"{_where(mf, s)}: {note_name(s.pitch)} "
                             + ("is on a dead wire" if dead else "isn't on the tower")})
            continue
        s.tower_pitch, s.wire = s.pitch, n.wire
        on_tower.append(s)

    on_tower.sort(key=lambda s: (s.t, -s.vel))
    final, last, merged = [], {}, 0
    for s in on_tower:
        prev = last.get(s.wire)
        if prev is not None:
            gap = (s.t - prev.t) * 1000
            if gap <= UNISON_WINDOW_S * 1000:
                merged += 1                     # the tower strikes once; harmless
                continue
            need = profile.rearm_for(s.wire)
            if gap < need:
                r.issues.append({"kind": "rearm", "t": s.t, "msg":
                                 f"{_where(mf, s)}: {note_name(s.pitch)} re-struck after {gap:.0f} ms, "
                                 f"wire {s.wire} needs {need:.0f} ms"})
                continue
        last[s.wire] = s
        final.append(s)
    if merged:
        r.issues.append({"kind": "info", "msg": f"{merged} same-instant duplicate notes (struck once)"})
    r.issues += _weak_report(final, profile)
    r.strikes = final
    r.duration_s = max((s.t for s in final), default=0.0)
    if max_seconds and r.duration_s > max_seconds:
        r.issues.append({"kind": "warn", "msg": f"lasts {r.duration_s:.1f}s, longer than {max_seconds:.0f}s"})

    kinds = {i["kind"] for i in r.issues}
    if not final or kinds & {"off", "rearm", "error"}:
        r.status = "FAIL"
    elif kinds & {"weak", "warn"}:
        r.status = "WARN"
    return r


# --------------------------------------------------------------------------- fit: rewrite to a new file
def _place(pitch, playable):
    """Best (tower_pitch, cost, how) for one note."""
    if pitch in playable:
        return pitch, note_cost(playable[pitch]), "direct"
    best = None
    for k in range(-4, 5):
        p = pitch + 12 * k
        if k and p in playable:
            c = FOLD_COST + note_cost(playable[p]) + 0.1 * abs(k)
            if best is None or c < best[1]:
                best = (p, c, "octave")
    return best or (None, DROP_COST, "drop")


def _parts(strikes: list[Strike]) -> dict[tuple[int, int], list[Strike]]:
    """Notes grouped by (track, channel): one instrument line."""
    return {key: [s for s in strikes if (s.track, s.channel) == key]
            for key in sorted({(s.track, s.channel) for s in strikes})}


def _part_octave(part: list[Strike], shift: int, weight: dict, cost: dict) -> tuple[float, int, int]:
    """(cost, |octaves|, octaves): the whole-octave move that suits this part best after `shift`.
    Ties go to the smaller move."""
    return min((sum(weight[id(s)] * cost[s.pitch + shift + 12 * k] for s in part), abs(k), k)
               for k in range(-4, 5))


def _part_name(mf: mido.MidiFile, track: int, channel: int) -> str:
    names = (m.name for m in mf.tracks[track] if m.type == "track_name")
    return f"{next(names, f'track {track}')} (channel {channel + 1})"


def fit(midi_path, profile: Profile, out_path, transpose: int | None = None) -> FitResult:
    strikes, mf, warns = read_notes(midi_path)
    fr = FitResult(n_in=len(strikes))
    fr.changes += [{"kind": "info", "msg": w} for w in warns]
    playable = profile.wire_for_midi(PLAYABLE)
    if not strikes or not playable:
        raise ValueError("no notes in file" if not strikes else "profile has no playable wires")

    # 1. key. The top voice (highest note sounding at each onset -- usually the
    # melody) counts double, so if something has to move it's the accompaniment.
    weight = {}
    for s in strikes:
        sounding = [o for o in strikes if o.t <= s.t + 0.02 and o.t + max(o.dur, 0.05) > s.t]
        weight[id(s)] = 2.0 if s.pitch >= max(o.pitch for o in sounding) else 1.0
    parts = _parts(strikes)
    cost = {p: _place(p, playable)[1] for p in range(-80, 220)}    # by tower pitch, for speed
    if transpose is None:
        transpose = min((sum(_part_octave(part, sh, weight, cost)[0] for part in parts.values()), abs(sh), sh)
                        for sh in range(-24, 25))[2]
    fr.transpose = transpose

    # 2. each part (track + channel) moves by whole octaves to sit in range; then notes
    # still off the instrument move one by one
    octaves = {key: _part_octave(part, transpose, weight, cost)[2] for key, part in parts.items()}
    fr.changes += [{"kind": "part", "msg": f"{_part_name(mf, *key)}: moved {abs(k)} octave{'s' * (abs(k) > 1)} "
                                            f"{'up' if k > 0 else 'down'}"}
                   for key, k in sorted(octaves.items()) if k]
    new_pitch, delete = {}, set()
    kept = []
    for s in strikes:
        shifted = s.pitch + transpose + 12 * octaves[s.track, s.channel]
        tp, _, how = _place(shifted, playable)
        if how == "drop":
            fr.changes.append({"kind": "dropped", "msg": f"{_where(mf, s)}: {note_name(shifted)} "
                                                         "isn't on the tower in any octave"})
            delete |= {s.on_ref, s.off_ref}
            continue
        if how == "octave":
            fr.changes.append({"kind": "octave", "msg": f"{_where(mf, s)}: {note_name(shifted)} "
                                                        f"-> {note_name(tp)}"})
        s.tower_pitch, s.wire = tp, playable[tp].wire
        kept.append(s)

    # 3 + 4. unisons and too-fast re-strikes, per wire
    kept.sort(key=lambda s: (s.t, -s.vel))
    last, merged = {}, 0
    for s in kept:
        prev = last.get(s.wire)
        if prev is not None:
            gap = (s.t - prev.t) * 1000
            if gap <= UNISON_WINDOW_S * 1000:
                merged += 1
                delete |= {s.on_ref, s.off_ref}
                continue
            need = profile.rearm_for(s.wire)
            if gap < need:
                fr.changes.append({"kind": "rearm", "msg": f"{_where(mf, s)}: {note_name(s.tower_pitch)} "
                                                           f"re-struck after {gap:.0f} ms (needs {need:.0f}) -> dropped"})
                delete |= {s.on_ref, s.off_ref}
                continue
        last[s.wire] = s
        new_pitch[s.on_ref] = s.tower_pitch
        if s.off_ref:
            new_pitch[s.off_ref] = s.tower_pitch
        fr.n_kept += 1
    if merged:
        fr.changes.append({"kind": "info", "msg": f"{merged} notes landed on a wire already striking at that "
                                                  "instant (merged)"})
    delete.discard(None)

    # write: same file, only the affected note events changed or removed
    out = mido.MidiFile(type=mf.type, ticks_per_beat=mf.ticks_per_beat)
    for ti, tr in enumerate(mf.tracks):
        nt = mido.MidiTrack()
        carry = 0
        if ti == 0:
            nt.append(mido.MetaMessage("text", text=f"fitted for tower: transpose {transpose:+d} "
                                                    f"(from {Path(midi_path).name})", time=0))
        for mi, msg in enumerate(tr):
            if (ti, mi) in delete:
                carry += msg.time                # keep everything after it in place
                continue
            if (ti, mi) in new_pitch:
                msg = msg.copy(note=new_pitch[(ti, mi)])
            nt.append(msg.copy(time=msg.time + carry))
            carry = 0
        out.tracks.append(nt)
    out.save(str(out_path))

    fr.check = validate(out_path, profile)
    return fr


# --------------------------------------------------------------------------- output
def summary(r: Result, name: str, max_lines: int = 25) -> str:
    L = [f"{name}: {r.status}  ({len(r.strikes)} strikes, {r.duration_s:.1f}s)"]
    order = {"off": 0, "rearm": 1, "error": 0, "weak": 2, "warn": 3}
    issues = sorted(r.issues, key=lambda i: order.get(i["kind"], 4))
    for i in issues[:max_lines]:
        L.append(f"    [{i['kind']}] {i['msg']}")
    if len(issues) > max_lines:
        L.append(f"    ... {len(issues) - max_lines} more")
    if r.status == "FAIL":
        L.append("    -> run `carillon fit` to make a playable version")
    return "\n".join(L)


def fit_summary(fr: FitResult, name: str, out_name: str, max_lines: int = 25) -> str:
    counts = {}
    for c in fr.changes:
        counts[c["kind"]] = counts.get(c["kind"], 0) + 1
    moved = counts.get("octave", 0)
    lost = counts.get("dropped", 0) + counts.get("rearm", 0)
    L = [f"{name} -> {out_name}",
         f"  transpose {fr.transpose:+d}, {moved} moved by octave, {lost} dropped; {fr.n_kept}/{fr.n_in} notes kept"]
    if fr.n_in and lost > 0.2 * fr.n_in:
        L.append(f"  heavily altered ({lost} of {fr.n_in} notes dropped) -- listen before using")
    order = {"part": -1, "dropped": 0, "rearm": 1, "octave": 2}
    for c in sorted(fr.changes, key=lambda c: order.get(c["kind"], 3))[:max_lines]:
        L.append(f"    [{c['kind']}] {c['msg']}")
    if len(fr.changes) > max_lines:
        L.append(f"    ... {len(fr.changes) - max_lines} more")
    if fr.check:
        L.append("  result: " + summary(fr.check, out_name).split("\n", 1)[0].split(": ", 1)[1])
        L += [l for l in summary(fr.check, out_name).split("\n")[1:] if "[weak]" in l]
    return "\n".join(L)


def strike_list(r: Result, profile: Profile) -> list[dict]:
    """What the Pi player sends: wire + time, fired early by each wire's measured latency."""
    rows = []
    for s in r.strikes:
        lat = profile.notes[s.wire - 1].latency_ms or 0.0
        rows.append({"t": s.t - lat / 1000, "wire": s.wire, "pitch": s.tower_pitch})
    shift = -min(0.0, min(x["t"] for x in rows)) if rows else 0.0
    for row in rows:
        row["t"] = round(row["t"] + shift, 4)
    rows.sort(key=lambda x: x["t"])
    return rows
