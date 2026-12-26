"""Reduce a MIDI file to what the tower can use: no percussion, no MIDI effects, one
instrument, uniform notes, no leading silence.

Kept: relative timing, tempo, pitches, tracks and meta events (names, lyrics, signatures).
Dropped: everything else on a channel (bends, controllers, aftertouch) and SysEx.
The settings are the constants below.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from itertools import accumulate, groupby, pairwise
from pathlib import Path

import mido

# Program 0, bank 0: the only preset in dongtower.sf2 (carillon/soundbank.py), so a song
# opens on the tower's own tines in AUSampler or any SoundFont player.
INSTRUMENT = 0
NOTE_SECONDS = 1.0  # shorter only when the same pitch is struck again first
QUANTIZE_WINDOW_S = 0.06  # notes starting this close together (any voice) start together
MIN_REPEAT_GAP_S = 0.4  # the same pitch is not struck again sooner than this (fast scale runs are fine)
MAX_CHORD_NOTES = 4  # per voice
MAX_MOMENT_NOTES = 5  # across all voices, melody notes excepted
VELOCITY = 90

DRUM_CHANNEL = 9  # "channel 10" counted from 1
PERCUSSIVE_PROGRAMS = frozenset(range(112, 128))  # percussion and sound effects

DEFAULT_TEMPO = 500_000  # microseconds per beat


@dataclass(frozen=True)
class Event:
    tick: int  # absolute
    track: int
    msg: mido.Message | mido.MetaMessage

    @property
    def is_onset(self) -> bool:
        return self.msg.type == "note_on" and self.msg.velocity > 0


@dataclass(frozen=True)
class Tempo:
    tick: int
    seconds: float
    us_per_beat: int


@dataclass(frozen=True)
class TempoMap:
    ticks_per_beat: int
    changes: tuple[Tempo, ...]

    @classmethod
    def from_events(cls, ticks_per_beat: int, events: list[Event]) -> TempoMap:
        def advance(prev: Tempo, e: Event) -> Tempo:
            elapsed = mido.tick2second(e.tick - prev.tick, ticks_per_beat, prev.us_per_beat)
            return Tempo(e.tick, prev.seconds + elapsed, e.msg.tempo)

        sets = (e for e in events if e.msg.type == "set_tempo")
        return cls(ticks_per_beat, tuple(accumulate(sets, advance, initial=Tempo(0, 0.0, DEFAULT_TEMPO))))

    def after(self, tick: int, seconds: float) -> int:
        """The tick that falls `seconds` after `tick`."""
        start = self.changes[bisect_right(self.changes, tick, key=lambda c: c.tick) - 1]
        end_s = start.seconds + mido.tick2second(tick - start.tick, self.ticks_per_beat, start.us_per_beat) + seconds
        end = self.changes[bisect_right(self.changes, end_s, key=lambda c: c.seconds) - 1]
        return end.tick + round(mido.second2tick(end_s - end.seconds, self.ticks_per_beat, end.us_per_beat))


def read(path: Path) -> mido.MidiFile:
    try:
        return mido.MidiFile(path)
    except (OSError, ValueError):  # usually a data byte over 127
        return mido.MidiFile(path, clip=True)


def absolute(mf: mido.MidiFile) -> list[Event]:
    """All events in time order; at one tick, instrument changes come first."""
    events = (
        Event(tick, i, msg)
        for i, track in enumerate(mf.tracks)
        for tick, msg in zip(accumulate(m.time for m in track), track)
    )
    return sorted(events, key=lambda e: (e.tick, e.msg.type != "program_change"))


def melodic_onsets(events: list[Event]) -> list[Event]:
    """Note starts that are neither on the drum channel nor on a percussive instrument.

    The instrument belongs to the channel, not the track, and can change mid-song,
    so this walks the whole song in time order.
    """
    programs: dict[int, int] = {}

    def keep(e: Event) -> bool:
        if e.msg.type == "program_change":
            programs[e.msg.channel] = e.msg.program
        return (
            e.is_onset
            and e.msg.channel != DRUM_CHANNEL
            and programs.get(e.msg.channel, 0) not in PERCUSSIVE_PROGRAMS
        )

    return [e for e in events if keep(e)]


def chord_root(pitch_classes: set[int], bass: int) -> int | None:
    """The root of a triad or seventh chord (root, one third, fifth, maybe a seventh), else None.
    The bass note's pitch class is tried first, so a chord that fits two ways reads from its bass."""
    def fits(root: int) -> bool:
        rel = {(pc - root) % 12 for pc in pitch_classes}
        return {0, 7} <= rel <= {0, 3, 4, 7, 10, 11} and len(rel & {3, 4}) == 1

    return next((pc for pc in [bass, *sorted(pitch_classes - {bass})] if fits(pc)), None)


def thin_chord(notes: list[Event], max_notes: int = MAX_CHORD_NOTES, protected: frozenset[int] = frozenset()) -> list[Event]:
    """Thin one chord (note starts at one moment), after arrangingforcarillon.com/lessons/techniques/harmony:
    1. of each pitch class, keep only the lowest and highest note (drops the doubled inner ones)
    2. in a triad or seventh chord, drop the fifth
    3. more than max_notes left: keep the lowest note, then fill up with the third and
       seventh, then pitch classes not yet present, then the higher notes.
    Pitches in `protected` are never removed (they can take the chord past max_notes)."""
    by_pitch = {e.msg.note: e for e in notes}
    if len(by_pitch) < 3:
        return notes
    pitches = sorted(by_pitch)
    outer = protected & set(pitches) | {p for pc in {p % 12 for p in pitches} for p in (min(q for q in pitches if q % 12 == pc),
                                                              max(q for q in pitches if q % 12 == pc))}
    root = chord_root({p % 12 for p in outer}, min(outer) % 12)
    fifth = None if root is None else (root + 7) % 12
    kept = sorted(p for p in outer if p % 12 != fifth or p in protected)

    def guide(p: int) -> bool:
        return root is not None and (p - root) % 12 in (3, 4, 10, 11)

    def fill(chosen: list[int], pool: list[int]) -> list[int]:
        if len(chosen) >= max_notes or not pool:
            return chosen
        best = max(pool, key=lambda p: (guide(p), p % 12 not in {c % 12 for c in chosen}, p))
        return fill([*chosen, best], [p for p in pool if p != best])

    start = sorted(protected & set(kept) | {kept[0]})
    final = kept if len(kept) <= max_notes else fill(start, [p for p in kept if p not in start])
    return [by_pitch[p] for p in sorted(final)]




def first_in_window(ticks: list[int], tempo: TempoMap, window_s: float) -> list[int]:
    """For each tick (ascending), the first tick of the group it falls in: a group is everything
    within `window_s` of its first tick, so groups never chain on."""
    window = lambda start: tempo.after(start, window_s) - start  # noqa: E731
    return list(accumulate(ticks, lambda s, t: s if t - s <= window(s) else t))


def quantize(onsets: list[Event], tempo: TempoMap) -> list[Event]:
    """Notes that start within QUANTIZE_WINDOW_S of each other, on any track or channel, start
    together, on the first one's tick. A pitch that then lands twice at one tick is struck once."""
    ordered = sorted(onsets, key=lambda e: e.tick)
    starts = first_in_window([e.tick for e in ordered], tempo, QUANTIZE_WINDOW_S)
    snapped = [replace(e, tick=s) for s, e in zip(starts, ordered)]
    return list({(e.tick, e.msg.note): e for e in reversed(snapped)}.values())   # the earliest voice wins


def thin_chords(onsets: list[Event]) -> list[Event]:
    """Apply thin_chord to each chord (same tick, after quantize) of each track and channel."""
    key = lambda e: (e.track, e.msg.channel, e.tick)  # noqa: E731
    return [e for _, chord in groupby(sorted(onsets, key=key), key=key) for e in thin_chord(list(chord))]






def drop_fast_repeats(onsets: list[Event], tempo: TempoMap) -> list[Event]:
    """Thin out fast repeats while the slower material around them stays whole.

    Anything struck with other notes at the same moment is a chord, and chords come first:
    a chord is kept whole, unless the very same chord was already kept less than
    MIN_REPEAT_GAP_S earlier. A note struck alone is then kept only if its pitch hasn't been
    struck (by a kept chord or an earlier kept solo note) within MIN_REPEAT_GAP_S either side of it.
    So quarter-note chords with one tone repeating on sixteenths keep the chords and lose the
    sixteenths, while runs and arpeggios, where the pitches differ, are untouched."""
    gap = lambda start: tempo.after(start, MIN_REPEAT_GAP_S) - start  # noqa: E731

    def spaced(ticks: list[int]) -> list[int]:
        """The ticks (ascending) that are a full gap after the last one kept."""
        last_kept = accumulate(ticks, lambda last, t: t if t >= last + gap(last) else last)
        return [t for t, kept in zip(ticks, last_kept) if t == kept]

    def near(a: int, b: int) -> bool:
        first, second = min(a, b), max(a, b)
        return second - first < gap(first)

    at = {tick: sorted({e.msg.note for e in grp})
          for tick, grp in groupby(sorted(onsets, key=lambda e: e.tick), key=lambda e: e.tick)}
    by_chord = groupby(sorted((tuple(p), t) for t, p in at.items() if len(p) > 1), key=lambda pt: pt[0])
    chord_ticks = {t for _, grp in by_chord for t in spaced(sorted(t for _, t in grp))}
    chords = {t: at[t] for t in chord_ticks}

    def solo_kept(pitch: int, ticks: list[int]) -> set[int]:
        struck = sorted(t for t, ps in chords.items() if pitch in ps)
        clear = [t for t in ticks if not any(near(t, s) for s in struck[max(0, bisect_right(struck, t) - 1):][:2])]
        return set(spaced(clear))

    solos = {p: sorted(t for t, ps in at.items() if ps == [p]) for p in {p for ps in at.values() for p in ps}}
    solo_ticks = {p: solo_kept(p, ts) for p, ts in solos.items()}
    return [e for e in onsets
            if e.tick in chord_ticks or (len(at[e.tick]) == 1 and e.tick in solo_ticks[e.msg.note])]


def melody_voice(onsets: list[Event], ticks_per_beat: int) -> tuple[int, int] | None:
    """The (track, channel) most likely to carry the tune. Its score is the product of
      - one note at a time (chords and pads score low),
      - a varied rhythm (a repeating accompaniment figure has a steady one),
      - how much of the song it covers (a short fill doesn't carry the tune),
      - register: bass-range voices count for little, rising to full weight from C5.
    None if no voice has at least 8 note starts."""
    voice = lambda e: (e.track, e.msg.channel)  # noqa: E731
    song_moments = len({e.tick for e in onsets})

    def score(notes: list[Event]) -> float:
        by_tick = Counter(e.tick for e in notes)
        ticks = sorted(by_tick)
        steps = Counter(round((b - a) * 16 / ticks_per_beat) for a, b in pairwise(ticks))   # in 64th notes
        single = sum(n == 1 for n in by_tick.values()) / len(by_tick)
        varied = 1 - max(steps.values(), default=0) / max(sum(steps.values()), 1)
        coverage = len(by_tick) / song_moments
        register = min(max((sum(e.msg.note for e in notes) / len(notes) - 48) / 24, 0.1), 1.0)
        return single * varied * coverage * register

    voices = {v: list(g) for v, g in groupby(sorted(onsets, key=voice), key=voice)}
    scored = {v: score(notes) for v, notes in voices.items() if len({e.tick for e in notes}) >= 8}
    return max(scored, key=scored.get, default=None)


def thin_moments(onsets: list[Event], tempo: TempoMap) -> list[Event]:
    """Thin across voices: a moment with more than MAX_MOMENT_NOTES different pitches is cut down
    with the chord rules, taking notes from the accompaniment. The melody voice's notes and the
    lowest note stay, so each voice's rhythm and the tune survive."""
    melody = melody_voice(onsets, tempo.ticks_per_beat)

    def thin(moment: list[Event]) -> list[Event]:
        if len({e.msg.note for e in moment}) <= MAX_MOMENT_NOTES:
            return moment
        tune = frozenset(e.msg.note for e in moment if (e.track, e.msg.channel) == melody)
        return thin_chord(moment, MAX_MOMENT_NOTES, tune)

    return [e for _, m in groupby(sorted(onsets, key=lambda e: e.tick), key=lambda e: e.tick) for e in thin(list(m))]


def uniform_notes(onsets: list[Event], tempo: TempoMap) -> list[Event]:
    """A note-on and note-off pair for each distinct (tick, channel, pitch)."""
    unique = {(e.msg.channel, e.msg.note, e.tick): e for e in onsets}
    ordered = [unique[k] for k in sorted(unique)]

    def pair(e: Event, following: Event | None) -> tuple[Event, Event]:
        ch, note = e.msg.channel, e.msg.note
        full = max(tempo.after(e.tick, NOTE_SECONDS), e.tick + 1)
        restruck = following is not None and (following.msg.channel, following.msg.note) == (ch, note)
        end = min(full, following.tick) if restruck else full
        return (
            Event(e.tick, e.track, mido.Message("note_on", channel=ch, note=note, velocity=VELOCITY)),
            Event(end, e.track, mido.Message("note_off", channel=ch, note=note)),
        )

    followers = [b for _, b in pairwise(ordered)] + [None]
    return [event for e, nxt in zip(ordered, followers) for event in pair(e, nxt)]


def instrument_changes(notes: list[Event]) -> list[Event]:
    first_track = {e.msg.channel: e.track for e in reversed(notes)}
    return [
        Event(0, track, mido.Message("program_change", channel=ch, program=INSTRUMENT))
        for ch, track in sorted(first_track.items())
    ]


def to_track(events: list[Event]) -> mido.MidiTrack:
    # At one tick: meta, instrument, note ends, note starts. end_of_track goes last.
    rank = {"program_change": 1, "note_off": 2, "note_on": 3, "end_of_track": 4}
    last = max((e.tick for e in events), default=0)
    ordered = sorted(
        (Event(last, e.track, e.msg) if e.msg.type == "end_of_track" else e for e in events),
        key=lambda e: (e.tick, rank.get(e.msg.type, 0)),
    )
    previous = [0] + [e.tick for e in ordered]
    return mido.MidiTrack(e.msg.copy(time=e.tick - before) for e, before in zip(ordered, previous))


def simplify(mf: mido.MidiFile) -> mido.MidiFile:
    events = absolute(mf)
    tempo = TempoMap.from_events(mf.ticks_per_beat, events)
    onsets = quantize(melodic_onsets(events), tempo)
    notes = uniform_notes(thin_moments(drop_fast_repeats(thin_chords(onsets), tempo), tempo), tempo)
    meta = [e for e in events if e.msg.is_meta and e.msg.type != "sequencer_specific"]
    silence = min((e.tick for e in notes), default=0)
    kept = [replace(e, tick=max(e.tick - silence, 0)) for e in instrument_changes(notes) + meta + notes]
    return mido.MidiFile(
        type=mf.type,
        ticks_per_beat=mf.ticks_per_beat,
        charset=mf.charset,
        tracks=[to_track([e for e in kept if e.track == i]) for i in range(len(mf.tracks))],
    )


def simplify_file(source: Path, dest: Path) -> int:
    """Write the simplified copy of `source` to `dest`. Returns the number of notes written."""
    out = simplify(read(source))
    out.save(dest)
    return sum(m.type == "note_on" for t in out.tracks for m in t)
