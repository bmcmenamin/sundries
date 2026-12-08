"""Hear the tower without the tower.

Each playable wire is rebuilt from its measured profile: its actual pitch
(mistuning included), the overtones the analyzer found with their strike-time
levels and individual decay times, and a short strike click. Resynthesis gives
clean samples -- no room noise, no neighbouring tine still ringing -- that
still sound like this particular tower.

Outputs
  .sf2        SoundFont for MuseScore, FluidSynth, most DAWs (via a SoundFont player)
  .sfz + wav  for SFZ samplers (sforzando etc.)
  .wav        a song rendered exactly as the tower will play it (the file as written --
              run `carillon fit` first for songs that need it)

Mapping: each MIDI key the tower can play sounds its wire; keys it can't
play are silent, so you hear immediately when a part falls off the instrument.
Velocity is ignored, like the tower. Notes ring out fully regardless of key-up.
"""
from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np

from .profile import PLAYABLE, NoteInfo, Profile, note_name

SR = 44100
MAX_LEN_S = 8.0
# used only when a profile has no measured overtones (assumed profile, before any tower test)
GENERIC_PARTIALS = [[2.0, -13.0, None], [3.0, -22.0, None], [6.267, -10.5, None], [17.55, -20.0, None]]


# ----------------------------------------------------------------------------- synthesis
def _note_params(n: NoteInfo) -> tuple[float, float, list]:
    f0 = n.freq_hz or 440.0 * 2 ** ((n.midi - 69) / 12)
    t60 = n.t60_s or float(np.interp(f0, [100, 1000], [6.0, 1.5]))
    partials = n.partials if n.partials else GENERIC_PARTIALS
    return f0, t60, partials


def tine(n: NoteInfo, sr: int = SR) -> np.ndarray:
    """One strike of this wire as float32 audio, peak around -3 dBFS."""
    f0, t60, partials = _note_params(n)
    comps = [(f0, 0.0, t60)]
    for p in partials:
        ratio, db = p[0], p[1]
        pt60 = p[2] if len(p) > 2 and p[2] else t60 / ratio ** 0.7
        comps.append((f0 * ratio, db, pt60))
    length = min(MAX_LEN_S, max(c[2] for c in comps) + 0.2)
    t = np.arange(int(length * sr)) / sr
    rng = np.random.default_rng(n.wire)                    # same sample every time
    y = np.zeros_like(t)
    for f, db, t6 in comps:
        if f >= sr * 0.45:
            continue
        y += 10 ** (db / 20) * np.exp(-6.91 * t / t6) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    # strike: 1.5 ms rise plus a short bright click
    att = int(0.0015 * sr)
    y[:att] *= np.linspace(0, 1, att)
    k = int(0.004 * sr)
    click = rng.standard_normal(k) * np.exp(-np.arange(k) / (0.0008 * sr))
    click = np.diff(click, prepend=0)                     # brighten
    y[:k] += 0.12 * click
    fade = int(0.05 * sr)
    y[-fade:] *= np.linspace(1, 0, fade)
    # equal loudness across wires (measured levels include the phone and the room)
    ref = np.sqrt(np.mean(y[: int(0.2 * sr)] ** 2)) + 1e-12
    y *= 0.18 / ref
    peak = np.abs(y).max()
    if peak > 0.7:
        y *= 0.7 / peak
    return y.astype(np.float32)


def key_map(profile: Profile) -> dict[int, NoteInfo]:
    """MIDI key -> wire that plays it (best wire if several)."""
    return {m: n for m, n in profile.wire_for_midi(PLAYABLE).items() if 0 <= m <= 127}


# ----------------------------------------------------------------------------- song preview
def render_strikes(strikes, profile: Profile, sr: int = SR, tail_s: float = 3.0) -> np.ndarray:
    """strikes: iterable of (time_s, wire). Returns mono float32."""
    strikes = sorted(strikes)
    if not strikes:
        return np.zeros(sr, np.float32)
    cache = {}
    end = strikes[-1][0] + tail_s
    out = np.zeros(int(end * sr) + 1, np.float32)
    for t, w in strikes:
        if w not in cache:
            cache[w] = tine(profile.notes[w - 1], sr)
        s = cache[w]
        i = int(t * sr)
        seg = out[i:i + len(s)]
        seg += s[:len(seg)]
    peak = np.abs(out).max()
    if peak > 0.95:
        out *= 0.95 / peak
    return out


def preview_song(midi_path, profile: Profile, sr: int = SR) -> tuple[np.ndarray, object]:
    """The file as the tower will play it (exactly as written). Returns (audio, validation result);
    for a FAIL the audio holds only the notes that would sound -- callers should refuse it."""
    from .validate import validate
    r = validate(midi_path, profile)
    return render_strikes([(s.t, s.wire) for s in r.strikes], profile, sr), r


def wav_bytes(y: np.ndarray, sr: int = SR) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ----------------------------------------------------------------------------- SFZ
def write_sfz(profile: Profile, folder: str | Path, name: str = "dongtower") -> Path:
    import soundfile as sf
    folder = Path(folder)
    (folder / "samples").mkdir(parents=True, exist_ok=True)
    lines = [f"// {name}: resynthesized from tower test '{profile.source}'. One wire per key;",
             "// keys the tower can't play are silent. Velocity ignored, notes ring out.",
             "<control> default_path=samples/", "<global> loop_mode=one_shot amp_veltrack=0"]
    for m, n in sorted(key_map(profile).items()):
        fn = f"wire{n.wire:02d}_{note_name(m).replace('#', 's')}.wav"
        sf.write(str(folder / "samples" / fn), tine(n), SR, subtype="PCM_16")
        lines.append(f"<region> sample={fn} key={m} pitch_keycenter={m}")
    out = folder / f"{name}.sfz"
    out.write_text("\n".join(lines) + "\n")
    return out


# ----------------------------------------------------------------------------- SF2
def _chunk(cid: bytes, data: bytes) -> bytes:
    pad = b"\0" if len(data) % 2 else b""
    return cid + struct.pack("<I", len(data)) + data + pad


def _list(kind: bytes, *chunks: bytes) -> bytes:
    return _chunk(b"LIST", kind + b"".join(chunks))


def _name20(s: str) -> bytes:
    return s.encode("ascii", "replace")[:19].ljust(20, b"\0")


def _zstr(s: str) -> bytes:
    b = s.encode("ascii", "replace") + b"\0"
    return b + (b"\0" if len(b) % 2 else b"")


# generator operators (SoundFont 2.04 spec, section 8.1.2)
G_INSTRUMENT, G_SAMPLEID, G_KEYRANGE, G_ROOTKEY, G_SAMPLEMODES, G_RELEASEVOL = 41, 53, 43, 58, 54, 38


def write_sf2(profile: Profile, path: str | Path, name: str = "Dong Tower") -> Path:
    keys = sorted(key_map(profile).items())
    if not keys:
        raise ValueError("profile has no playable wires")

    # ---- sample data: 16-bit, each followed by 46 zero samples (spec)
    pcm, headers = [], []
    pos = 0
    for m, n in keys:
        y = np.clip(tine(n) * 32767, -32768, 32767).astype("<i2")
        start, end = pos, pos + len(y)
        pcm.append(y.tobytes() + b"\0\0" * 46)
        headers.append((f"w{n.wire:02d} {note_name(m)}", start, end, m))
        pos = end + 46
    smpl = b"".join(pcm)

    # ---- one instrument: a global zone (modulators that cancel velocity) + one zone per key
    gens, mods, bags = [], [], []

    def zone(g, md=()):
        bags.append((len(gens), len(mods)))
        gens.extend(g)
        mods.extend(md)

    release = 8000   # max allowed (~100 s): key-up mustn't shorten the tine's own decay
    # SF2 default modulators: velocity->attenuation (src 0x0502, 960 cB) and
    # velocity->filter cutoff (src 0x0102, -2400 cents). Same modulator with amount 0 overrides them.
    zone([(G_RELEASEVOL, struct.pack("<h", release))],
         [(0x0502, 48, 0, 0, 0), (0x0102, 8, 0, 0, 0)])
    for i, (m, n) in enumerate(keys):
        zone([(G_KEYRANGE, bytes([m, m])), (G_ROOTKEY, struct.pack("<h", m)),
              (G_SAMPLEMODES, struct.pack("<h", 0)), (G_SAMPLEID, struct.pack("<H", i))])
    bags.append((len(gens), len(mods)))                    # terminal

    inst = _name20(name) + struct.pack("<H", 0) + _name20("EOI") + struct.pack("<H", len(bags) - 1)
    ibag = b"".join(struct.pack("<HH", g, md) for g, md in bags)
    imod = b"".join(struct.pack("<HHhHH", *md) for md in mods) + b"\0" * 10
    igen = b"".join(struct.pack("<H", op) + amt for op, amt in gens) + b"\0" * 4

    shdr = b""
    for nm, start, end, root in headers:
        shdr += _name20(nm) + struct.pack("<IIIIIBbHH", start, end, start + 8, end - 8, SR, root, 0, 0, 1)
    shdr += _name20("EOS") + b"\0" * 26

    # ---- one preset pointing at the instrument
    phdr = (_name20(name) + struct.pack("<HHHIII", 0, 0, 0, 0, 0, 0)
            + _name20("EOP") + struct.pack("<HHHIII", 0, 0, 1, 0, 0, 0))
    pbag = struct.pack("<HH", 0, 0) + struct.pack("<HH", 1, 0)
    pmod = b"\0" * 10
    pgen = struct.pack("<Hh", G_INSTRUMENT, 0) + b"\0" * 4

    info = _list(b"INFO", _chunk(b"ifil", struct.pack("<HH", 2, 1)), _chunk(b"isng", _zstr("EMU8000")),
                 _chunk(b"INAM", _zstr(name)),
                 _chunk(b"ICMT", _zstr(f"Resynthesized from tower test {profile.source}. "
                                       "Unplayable keys are silent; velocity ignored.")))
    sdta = _list(b"sdta", _chunk(b"smpl", smpl))
    pdta = _list(b"pdta", _chunk(b"phdr", phdr), _chunk(b"pbag", pbag), _chunk(b"pmod", pmod),
                 _chunk(b"pgen", pgen), _chunk(b"inst", inst), _chunk(b"ibag", ibag),
                 _chunk(b"imod", imod), _chunk(b"igen", igen), _chunk(b"shdr", shdr))
    body = b"sfbk" + info + sdta + pdta
    path = Path(path)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path
