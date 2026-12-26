"""Chord thinning in the MIDI simplifier: python3 tests/test_simplify.py"""
import sys
from pathlib import Path

import mido

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carillon import simplify as S

fails = 0


def check(cond, msg):
    global fails
    print(("  ok   " if cond else "  FAIL ") + msg)
    fails += 0 if cond else 1


def song(*chords, channel=0, track=0):
    """A MidiFile with one chord (a list of pitches) per beat; each chord given as (beat, pitches)."""
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    last = 0
    for beat, pitches in chords:
        t = beat * 480
        for i, p in enumerate(pitches):
            tr.append(mido.Message("note_on", channel=channel, note=p, velocity=80, time=t - last if i == 0 else 0))
            last = t
    mf.tracks.append(tr)
    return mf


def pitches_at(mf, beat):
    t = 0
    out = []
    for m in mf.tracks[0]:
        t += m.time
        if m.type == "note_on" and t == beat * 480:
            out.append(m.note)
    return sorted(out)


C3, E3, G3, C4, E4, G4, C5 = 48, 52, 55, 60, 64, 67, 72
B3, D4, F4, A3 = 59, 62, 65, 57

print("thinning")
out = S.simplify(song((0, [C3, E3, G3, C4, E4, G4, C5])))
check(pitches_at(out, 0) == [C3, E3, E4, C5], f"7-note C chord: inner C, the G's go; outer C and E pairs stay -> {pitches_at(out, 0)}")

out = S.simplify(song((0, [C3, G3, E4])))
check(pitches_at(out, 0) == [C3, E4], "triad: fifth dropped")

out = S.simplify(song((0, [C3, G3, B3, E4])))
check(pitches_at(out, 0) == [C3, B3, E4], "seventh chord: fifth dropped, root, third and seventh stay")

out = S.simplify(song((0, [C3, F4, B3])))
check(pitches_at(out, 0) == sorted([C3, F4, B3]), "not a triad or seventh (no fifth): untouched")

out = S.simplify(song((0, [C3, E3])))
check(pitches_at(out, 0) == [C3, E3], "two notes are never touched")

out = S.simplify(song((0, [C3, D4, F4, A3 + 12, B3 + 12, 80, 84])))
check(len(pitches_at(out, 0)) == 4 and min(pitches_at(out, 0)) == C3, "cluster: capped at 4, bass kept")

print("voices are independent")
mf = song((0, [C3, G3, E4]))
other = mido.MidiTrack([mido.Message("note_on", channel=1, note=70, velocity=80, time=0)])
mf.tracks.append(other)
out = S.simplify(mf)
check(pitches_at(out, 0) == [C3, E4] and any(m.type == "note_on" and m.channel == 1 for m in out.tracks[1]),
      "another channel's note isn't merged into the chord")

print("grouping window")
mf = mido.MidiFile(ticks_per_beat=480)
mf.tracks.append(mido.MidiTrack([
    mido.Message("note_on", note=C3, velocity=80, time=0),
    mido.Message("note_on", note=G3, velocity=80, time=5),    # 5 ticks late: same chord
    mido.Message("note_on", note=E4, velocity=80, time=5),
    mido.Message("note_on", note=G3, velocity=80, time=480),  # next beat, alone
]))
out = S.simplify(mf)
ons = sorted(m.note for m in out.tracks[0] if m.type == "note_on")
check(ons == sorted([C3, E4, G3]), f"slightly staggered chord is thinned, next beat untouched -> {ons}")

def onset_ticks(mf):
    t, out = 0, []
    for m in mf.tracks[0]:
        t += m.time
        if m.type == "note_on":
            out.append((t, m.note))
    return out


print("quantizing")
mf = mido.MidiFile(ticks_per_beat=480)
mf.tracks.append(mido.MidiTrack([
    mido.Message("note_on", channel=0, note=C3, velocity=80, time=0),
    mido.Message("note_on", channel=1, note=D4, velocity=80, time=30),    # ~31 ms late, other channel
    mido.Message("note_on", channel=1, note=E4, velocity=80, time=480),   # a beat later
]))
ons = onset_ticks(S.simplify(mf))
check(ons == [(0, C3), (0, D4), (510, E4)], f"near-simultaneous notes of two channels start together -> {ons}")

print("fast repeats")
mf = mido.MidiFile(ticks_per_beat=480)
mf.tracks.append(mido.MidiTrack(
    [mido.Message("note_on", note=C4, velocity=80, time=0 if i == 0 else 115) for i in range(5)]))   # ~120 ms apart
check([t for t, _ in onset_ticks(S.simplify(mf))] == [0, 460], "same pitch every 120 ms: one strike per 0.4 s kept")

mf = mido.MidiFile(ticks_per_beat=480)
mf.tracks.append(mido.MidiTrack(
    [mido.Message("note_on", note=C4 + i, velocity=80, time=0 if i == 0 else 96) for i in range(8)]))  # ~100 ms apart
check(len(onset_ticks(S.simplify(mf))) == 8, "a fast scale run is left alone")

def from_ticks(*notes):
    """A one-track file from (tick, channel, pitch) triples."""
    mf = mido.MidiFile(ticks_per_beat=480)
    prev = 0
    track = mido.MidiTrack()
    for tick, ch, p in sorted(notes):
        track.append(mido.Message("note_on", channel=ch, note=p, velocity=80, time=tick - prev))
        prev = tick
    mf.tracks.append(track)
    return mf


print("repeats consider the other notes")
F3 = 53
chord = (C3, F3, B3)   # not a triad: the thinning leaves it alone
beats = [0, 480, 960, 1440]
mf = from_ticks(*[(t, 0, p) for t in beats for p in chord],
                *[(t, 1, C3) for t in (120, 240, 360, 600, 720, 840, 1080, 1200, 1320)])   # C3 on every sixteenth
ons = onset_ticks(S.simplify(mf))
check(sorted(ons) == sorted((t, p) for t in beats for p in chord),
      f"quarter-note chords stay whole, the sixteenth-note C between them goes -> {sorted({t for t, _ in ons})}")

mf = from_ticks(*[(t, 0, p) for t in (0, 115, 230, 345, 460) for p in chord])   # the same chord every ~120 ms
ons = onset_ticks(S.simplify(mf))
check(sorted(ons) == sorted((t, p) for t in (0, 460) for p in chord),
      f"an identical chord repeated fast is kept once per 0.4 s -> {sorted({t for t, _ in ons})}")

print("thinning across voices")
tune = [72, 74, 76, 72, 79, 77, 76, 74, 72]
ticks = [0, 480, 1200, 1680, 2160, 2880, 3360, 3840, 4560]            # an uneven rhythm
low, high = (36, 41, 47, 50), (55, 58, 62, 65)
mf = from_ticks(*[(t, 0, p) for t, p in zip(ticks, tune)],
                *[(t, 1, p) for t in ticks for p in low],
                *[(t, 2, p) for t in ticks for p in high])
out = S.simplify(mf)
by_tick = {}
for t, p in onset_ticks(out):
    by_tick.setdefault(t, []).append(p)
check(all(len(ps) <= 5 for ps in by_tick.values()), f"no moment has more than 5 notes (sizes {sorted({len(v) for v in by_tick.values()})})")
check(all(p in by_tick[t] for t, p in zip(ticks, tune)), "every melody note survives")
check(all(36 in ps for ps in by_tick.values()), "the lowest note survives")
check(S.melody_voice([e for e in S.absolute(mf) if e.is_onset], 480) == (0, 0), "the single-note, uneven-rhythm voice is picked as the melody")

print()
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
