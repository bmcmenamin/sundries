# Dial-a-Dong: carillon tower control

Brenton's hobby project: a rotary-phone dial-in that plays songs on a church tower's
electromechanical carillon. This folder has the Teensy firmware, the Raspberry Pi
server and web page, the tower test/profile tools, the song fit/validate tools and
the soundbank. README.md has the user-facing detail. This file is the working
context for continuing development.

## Hardware (as stated by Brenton)
- Schulmerich electromechanical carillon: a small solenoid strikes a metal tine,
  amplified to the tower. These are not cast bells. The amp is turned on by hand at
  the tower, so there are no quiet hours in software.
- 25 notes. Exact range is unknown until the first tower test (default assumption:
  G3–G5 chromatic, `--base-midi 55`).
- Note lines idle at 18 V and trigger when grounded. Holding a line grounded gives **one** chime,
  so the firmware sends pulses.
- 40-pin ribbon from the original keyboard: notes on wires 1–25, ground on wire 28.
- Interface: Teensy 4.1 → PC847 optocouplers, on several small perfboards (not a
  strip breadboard). Components were still arriving as of 2026-12-08.
- Pi 5 (4 GB) runs the server. The amp's output is a weird high-voltage signal:
  **don't tap it**. Tower tests use a phone microphone.
- Rotary phone line via a Grandstream ATA (not wired up yet).

## Decisions Brenton made (keep these)
- **Firmware has hard limits, separate from the validator.** Compile-time ceilings in the firmware;
  runtime settings over USB serial, stored in EEPROM, clamped to the ceilings. Every
  refused strike is reported (DROP/GUARD), never silent.
- No polyphony limit.
- **`fit` and `validate` are separate.** `carillon fit` writes a NEW MIDI file (key choice,
  octave moves, dropped too-fast re-strikes; everything else in the file is kept).
  `carillon validate` only checks a file as written. The Pi plays songs **exactly as
  written** and never adjusts them on the fly. After a new profile, songs are
  re-checked, never rewritten.
- **Harsh intervals are never penalised.** They may be intentional; Brenton wants
  to learn to harmonise this tower. Key choice minimises use of weak *individual*
  notes (tuning error, missed test strikes) only. The interval-harshness chart is
  information only, and its averages use healthy wires only.
- Songs live in `~/carillon-data/songs` on the Pi. **No upload from the web page**:
  songs are picked from a dropdown.
- The web page is HTTPS by default (self-made certificate; HTTP redirects to it; `/api/*`
  still works on HTTP for local scripts). The Pi is named **dongtower**, so the address is `https://dongtower.local`.
- Tower test on the phone: one button records with the page's own microphone access,
  plays the test, stops by itself, uploads, and shows results. Keep the on-page text minimal.
- **Look and feel:** a normal web app that takes *cues* from the tower's control panel
  (dark warm charcoal, gold letter-spaced caps in Jost, cream primary buttons, thin
  gold rule). No imitation of physical objects: no rivets, lamps, stamps, paper or
  textures. Status shows as red/amber pills in the header, only when something
  needs attention.
- Soundbank: tines resynthesized from measured pitch, overtones and per-overtone
  decay → .sf2 / .sfz. Unplayable keys are silent, velocity is ignored, notes ring out.

## Status (2026-12-08)
Built and tested against a **simulated** tower. Nothing has run on real hardware yet.
- `firmware/`: core logic passes 80 host tests (`firmware/test`). Cross-compiles against
  the Teensy 4 core; never flashed. **`WIRE_PINS` in `src/main.cpp` is a guess.**
  Check it against the perfboard (and `ACTIVE_HIGH`).
- Pi server + page: `tests/test_pi.py` (fake Teensy) passes end to end.
  `tests/test_record_browser.py` runs the one-button test in headless Chrome with
  simulated tower audio as the mic (~3 min). Never tried on a real phone.
- Analyzer: on simulated recordings, pitch is within ~0.5¢, latency within ~1.5 ms,
  decay times within ~4%, and every planted fault is found.
- Soundbank verified in FluidSynth (`tests/verify_soundfont.py`): exact pitches,
  silent keys, velocity ignored, natural ring-out.

## Next steps
1. Check `WIRE_PINS`, flash the Teensy, run `pi/setup.sh` on the Pi.
2. First real tower test from the phone. Then sanity-check the analyzer on real
   tines (its thresholds were tuned on simulated audio) and the resynthesized
   soundbank against the real sound.
3. Phone line: Grandstream ATA → something on the Pi that maps dialled numbers to
   `POST /api/queue {"song": ..., "source": "phone"}`.
4. Karaoke catalog arranger (planned, not started): find the melody from the lyric-aligned
   track in .kar files, find the chorus where the title appears in the lyrics, cut
   ~30 s, keep a sparse bass, then `fit` → validate → preview → quick human rating.
   Brenton wants a very large catalog.

## Working here
```
make venv        # + ffmpeg; fluidsynth/playwright for the extra tests
make test        # firmware host tests + Pi end-to-end tests
make firmware    # compile only; deploy and flash steps are in DEPLOY.md
.venv/bin/python -m carillon serve --fake --port 8080 --https-port 8443 --data /tmp/demo   # no hardware needed
```
`carillon/sim.py` renders fake tower recordings with planted faults, and `simulate` exposes it on the
command line. Use it for anything that would otherwise need the real tower.
