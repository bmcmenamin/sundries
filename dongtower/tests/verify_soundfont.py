import sys, numpy as np, soundfile as sf, subprocess, mido
sys.path.insert(0, ".")
from carillon.profile import Profile, note_name
from carillon import soundbank as sb
"""Load the SoundFont in FluidSynth (apt install fluidsynth) and check every key:
pitch = measured wire pitch, unplayable keys silent, velocity ignored, natural ring-out."""
p = Profile.load(sys.argv[1] if len(sys.argv) > 1 else "sim_out/profile.json")
sb.write_sf2(p, "/tmp/dong.sf2")
keys = list(range(53, 82))
mf = mido.MidiFile(ticks_per_beat=480); tr = mido.MidiTrack(); mf.tracks.append(tr)
tr.append(mido.MetaMessage("set_tempo", tempo=500000))   # 1 beat = 0.5 s
ev = []
for i, k in enumerate(keys):                                # one key every 3 s, key-up after 0.2 s
    ev += [(i * 6 * 480, mido.Message("note_on", note=k, velocity=100)),
           (i * 6 * 480 + 192, mido.Message("note_off", note=k, velocity=0))]
base = len(keys) * 6 * 480
for j, v in enumerate((20, 127)):                           # velocity check on key 62
    ev += [(base + j * 6 * 480, mido.Message("note_on", note=62, velocity=v)),
           (base + j * 6 * 480 + 192, mido.Message("note_off", note=62, velocity=0))]
ev.sort(key=lambda e: e[0]); now = 0
for t, m in ev:
    m.time = t - now; now = t; tr.append(m)
mf.save("/tmp/keys.mid")
subprocess.run(["fluidsynth", "-ni", "-g", "1.0", "-r", "44100", "-F", "/tmp/keys_fs.wav", "/tmp/dong.sf2", "/tmp/keys.mid"],
               check=True, capture_output=True)
y, sr = sf.read("/tmp/keys_fs.wav"); y = y.mean(axis=1) if y.ndim > 1 else y
km = sb.key_map(p)
def seg(t0, t1): return y[int(t0 * sr):int(t1 * sr)]
bad = 0
for i, k in enumerate(keys):
    t = i * 3.0
    s = seg(t + 0.05, t + 1.05)
    rms = 20 * np.log10(np.sqrt(np.mean(s ** 2)) + 1e-9)
    ring = 20 * np.log10(np.sqrt(np.mean(seg(t + 1.5, t + 1.7) ** 2)) + 1e-9)
    raw = sb.tine(km[k]) if k in km else None
    if raw is not None:   # same windows on the raw sample (no key-up at all)
        rr = lambda a, b: 20 * np.log10(np.sqrt(np.mean(raw[int(a * sr):int(b * sr)] ** 2)) + 1e-9)
        natural = rr(1.5, 1.7) - rr(0.05, 1.05)
    if k not in km:
        before = 20 * np.log10(np.sqrt(np.mean(seg(t - 0.25, t - 0.05) ** 2)) + 1e-9)
        ok = rms < -70 or rms < before          # no new sound (only the previous note's tail)
        print(f"{note_name(k):4} no wire    {rms:6.1f} dB after key-down vs {before:6.1f} before  {'silent ✓' if ok else 'NOT SILENT ✗'}")
        bad += not ok; continue
    spec = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 18)); f = np.fft.rfftfreq(1 << 18, 1 / sr)
    band = (f > 60) & (f < 5000)
    peaks = np.where(band & (spec > 0.3 * spec[band].max()))[0]
    k0 = peaks.min()
    while spec[k0 + 1] > spec[k0]: k0 += 1                 # climb to the top of the first peak
    a_, b_, c_ = np.log(spec[k0 - 1:k0 + 2]); f0 = f[k0] + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) * (f[1] - f[0])
    want = km[k].freq_hz
    cents = 1200 * np.log2(f0 / want)
    ok = abs(cents) < 1 and abs((ring - rms) - natural) < 1.5
    bad += not ok
    print(f"{note_name(k):4} wire {km[k].wire:2}  {f0:7.2f} Hz vs measured {want:7.2f} ({cents:+.1f}¢)  after key-up {ring - rms:+.1f} dB vs natural {natural:+.1f}  {'✓' if ok else '✗'}")
v1 = seg(base / 960 + 0.05, base / 960 + 1.05); v2 = seg(base / 960 + 3.05, base / 960 + 4.05)
d = 20 * np.log10(np.sqrt(np.mean(v2 ** 2)) / np.sqrt(np.mean(v1 ** 2)))
print(f"velocity 20 vs 127 on D4: {d:+.2f} dB difference {'✓' if abs(d) < 0.5 else '✗'}")
bad += abs(d) >= 0.5
print("ALL OK" if not bad else f"{bad} problems")
