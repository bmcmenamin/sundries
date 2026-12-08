"""Small MIDI files that exercise the validator."""
import sys
from pathlib import Path

import mido


def write(path, notes, bpm=120, tpb=480, extra_tracks=()):
    """notes: list of (beat, pitch, beats_long[, channel])"""
    mf = mido.MidiFile(ticks_per_beat=tpb)
    for ns in [notes, *extra_tracks]:
        tr = mido.MidiTrack(); mf.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
        ev = []
        for n in ns:
            b, p, l, ch = (*n, 0) if len(n) == 3 else n
            ev.append((int(b * tpb), 1, mido.Message("note_on", note=p, velocity=90, channel=ch)))
            ev.append((int((b + l) * tpb), 0, mido.Message("note_off", note=p, velocity=0, channel=ch)))
        ev.sort(key=lambda e: (e[0], e[1]))
        now = 0
        for t, _, m in ev:
            m.time = t - now; now = t; tr.append(m)
    mf.save(path)


def main(out):
    out = Path(out); out.mkdir(exist_ok=True)
    # Westminster Quarters (public domain), written in E major an octave low
    E, Gs, Fs, B = 52, 56, 54, 47
    q = [Gs, Fs, E, B, E, Gs, Fs, B, E, Fs, Gs, E, Gs, E, Fs, B, B, Fs, Gs, E]
    write(out / "westminster.mid", [(i * 1.0 + (i // 4), p, 1) for i, p in enumerate(q)], bpm=80)

    # Ode to Joy (public domain) in D, with a low bass line
    mel = [66, 66, 67, 69, 69, 67, 66, 64, 62, 62, 64, 66, 66, 64, 64]
    bass = [(i * 2, p, 2) for i, p in enumerate([38, 45, 38, 45, 43, 38, 45, 38])]
    write(out / "ode.mid", [(i, p, 1) for i, p in enumerate(mel)], bpm=110, extra_tracks=[bass])

    # Stress: fast repeated notes, a trill, drums, very wide range
    fast = [(i * 0.25, 72, 0.25) for i in range(16)]                 # 16ths at 150 bpm = 100 ms
    trill = [(4 + i * 0.125, 74 + (i % 2), 0.125) for i in range(16)]  # 32nds = 50 ms per wire pair
    wide = [(8 + i * 0.5, p, 0.5) for i, p in enumerate([24, 36, 60, 96, 108, 61])]
    drums = [(i * 0.5, 36, 0.25, 9) for i in range(16)]
    write(out / "stress.mid", fast + trill + wide, bpm=150, extra_tracks=[drums])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test_midis")
