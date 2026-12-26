# carillon — dial-a-dong tower software

Teensy 4.1 firmware, Pi 5 control server, tower test/profile tools and song validator.

```
firmware/          Teensy sketch (PlatformIO), protocol doc, host-side tests
carillon/          Python package (Pi server + command-line tools)
  web.py, static/  control page + JSON API
  station.py       songs, profiles, test runs, schedules
  player.py        the only thing that sends strikes
  teensy.py        serial link (real + fake)
  analyze.py, testseq.py, roughness.py, validate.py, sim.py
pi/carillon.service
tests/             test_pi.py (end to end, fake Teensy), make_test_midis.py
```

## Pi setup

From your Mac (see [DEPLOY.md](DEPLOY.md) for imaging the Pi, updates and flashing):

```
make setup
```

This installs what's needed, names the Pi **carillon**, sets up the service and
reboots. Then open **https://carillon.local** on anything on the wifi (plain
`http://` redirects there). The name works with no router or DNS changes:
the Pi announces it on the local network (mDNS). It's still worth reserving a
fixed IP for the Pi in your router, for the phone line and anything else that
uses the IP.

HTTPS is needed so the phone can record the tower test (phone browsers only allow
the microphone on HTTPS pages). The Pi makes its own certificate, covering
`carillon.local` and its current IP addresses, and replaces it automatically if
the name or IP changes. Browsers warn about it; tap through. To get rid of the
warning for good, open `http://carillon.local/tower.crt` on the phone and install
it as a trusted certificate (iPhone: install the profile, then turn it on under
Settings → General → About → Certificate Trust Settings). Or put a real certificate
at `~/carillon-data/tls/cert.pem` and `key.pem`, which is never replaced. `/api/*`
still answers on plain HTTP, for local scripts such as the phone line.

To try it with no hardware: `python -m carillon serve --fake --port 8080 --https-port 8443 --data /tmp/demo`.

The page takes its colours and lettering from the tower's control panel. It shows
a status line in the header (amber or red only when something needs attention:
controller offline, clock not set, no tower test yet, wires needing attention),
now playing with STOP / skip, the queue, a song search box, one-time schedules, and a
Library page for editing artist/title/version/file name and ingesting new MIDI files. A
Debug button reveals the tower test with its results, the pin bench and firmware messages.

**Songs** live on the Pi in `<data>/songs/` (`.mid`, `.midi`, `.kar`); copy them in
over the network or a USB stick, and there's no upload from the page. Every file is
checked against the current tower profile. Only playable songs appear in the
dropdowns, and the page says how many were hidden. Each song's report shows what
was adjusted.

**Tower test from the phone:** tap **Run tower test**. The phone records with voice
processing turned off and shows a level meter. The tower plays the sequence,
recording stops on its own when the last note has rung out, and the file uploads
and is analyzed automatically. Cancel stops both the recording and the tower. The
"Manual" section plays the test alone and lets you upload any recording instead.

Tower test results show on the page once a recording has been processed, and every
past test stays available from a dropdown. Each result shows:
- a headline ("22 of 25 wires OK") with counts of dead, out-of-tune and unreliable wires
- **what changed since the previous test**: wires that died or recovered, tuning or timing drift
- a colour-coded grid of all 25 wires (tap one for cents, timing, ring time, hits)
- pulse, loudness, re-strike and timing findings in plain language
- a bar chart of how harsh each interval sounds on the tower compared with a normal instrument
- the full text report, collapsed

A new test isn't used until you tap "Use this profile", so a bad recording can't replace a good profile.

Behaviour worth knowing:
- STOP ends the current song, clears the queue and tells the Teensy to release every line.
- Running the tower test stops anything playing first.
- Schedules wait until the Pi's clock has synced from the internet. One that is
  more than 10 minutes overdue (Pi was off) is skipped rather than played late.
- Songs play exactly as written. Adopting a profile re-checks every song (it never
  changes them) and pushes per-wire pulse, re-arm and the pitch→wire map into the
  Teensy's EEPROM. The Pi also re-pushes whenever the
  Teensy reconnects.
- Every refusal from the firmware (re-arm, disabled, watchdog guard) is logged, and
  the page's Firmware Messages list (in Debug mode) shows the latest, and `/api/status`
  keeps a count per song in its history.
- There's no login: anyone on the wifi can use the page.
- `POST /api/queue/random {"source": "phone"}` queues a random playable song, avoiding
  the last different songs queued or played within a day: up to 20 of them, or half the
  number of playable songs in the library if that is fewer (if that rules out every playable song, the one
  from longest ago). History is forgotten when the server
  restarts.

## Dial-a-Dong (phone line)

`phone/` runs Asterisk on the Pi, logged into voip.ms as one more sub-account
(internal extension 2, so **102**; rotary phones dial `2`). It answers, plays the
dong, hangs up, waits 1 s and asks the server for a random song. Hanging up
early still counts. The house phone rings the barn as soon as it's lifted, so it
has no easy way to call the tower; the barn phone and Linphone do. Nothing blocks
other callers, and only your own voip.ms sub-accounts can reach the extension.

Setup, once:
1. In voip.ms create a sub-account for the tower with internal extension `2`.
2. `make phone`. The first run stops and tells you to fill in
   `~/carillon-data/phone/phone.env` on the Pi (sub-account name and password).
3. `make phone` again. It builds Asterisk from source (Debian 13 has no package;
   several minutes), converts the dong sound and starts the `dialadong` service.

`DONG=/path/to/sound.mp3 make phone` uses a different sound (it isn't kept in the
repo). `make logs` shows the phone line too. Asterisk is updated by hand: change the
version and checksum in `phone/build_asterisk.sh`. `make phone-test` places a real
call through it in a Debian 13 container, against a stand-in for voip.ms.

## Firmware

See `firmware/PROTOCOL.md` and the wiring in `firmware/WIRING.md` (Teensy → relay modules →
ribbon). **Check `WIRE_PINS` in `firmware/src/main.cpp` against your wiring before flashing.** Flash with `make flash` (see [DEPLOY.md](DEPLOY.md)).
`make test` runs the firmware host tests and the Pi tests.

## Command-line tools

```
python -m carillon testseq        testseq.json
python -m carillon default-profile profile.json --base-midi 67
python -m carillon analyze        recording.m4a testseq.json profile.json
python -m carillon fit            originals/*.mid --profile profile.json --out-dir songs/   # or -o out.mid
python -m carillon validate       songs/*.mid --profile profile.json [--json report.json]
python -m carillon simulate       testseq.json fake.wav --truth truth.json
python -m carillon serve          [--data ~/carillon-data] [--port 80] [--fake] [--serial-port /dev/ttyACM0]
```

### Tower test (tuning + health check)

The sequence (~2.5 min) goes: `sync` (uneven strikes for alignment) → `scan`
(every wire × 3) → `pulse` (40→1 ms on wires 1/13/25) → `rearm` (strike pairs
500→30 ms apart). The analyzer lines the recording up with the sequence, which
handles clock drift and an early or late recording start. Per wire it reports the
note the wire actually plays, cents off the tower's own tuning, status (`ok` /
`out_of_tune` / `unreliable` / `dead`), relative latency, rough level, decay and
overtones. Tower-wide it reports the shortest reliable pulse, the re-arm time,
whether pulse length changes loudness, and an interval-roughness table, covering
two octaves, built from the measured overtones. Interval averages use only healthy wires; out-of-tune and unreliable wires are left out but kept in the per-pair table the linter uses. Re-running the same sequence later
is the dead-note check.

### Fit and validate: two separate steps

**`carillon fit`** rewrites a song into a **new** MIDI file the tower can play.
The original is never touched, and the default output is `<name>.auto-arranged.mid`.
1. Picks the key (see below).
2. Moves notes the tower can't reach by octaves onto playable wires. Notes whose
   pitch class doesn't exist on any working wire are dropped.
3. Merges notes that land on one wire at the same instant.
4. Drops re-strikes faster than the wire's re-arm time.

Only those notes change. Tracks, tempo, timing, durations, lyrics and all other
events stay as they were, and a text event records the transposition. Each change
is reported with its time and bar. `--transpose N` forces a key. Fitting an
already-fitted file changes nothing.

**`carillon validate`** checks a file **as written** and changes nothing:
- `PASS`: every note is on a working wire and no re-strike is too fast.
- `WARN`: playable, but uses weak (out-of-tune or unreliable) wires; each is listed once.
- `FAIL`: a note isn't on the tower (or is on a dead wire), or re-strikes too fast.
  Run `fit`.

Drums are ignored in both steps.

**On the Pi,** songs play exactly as written. The page only offers songs that
validate and says how many are hidden because they need fitting. After a new tower
test, songs are re-checked but never rewritten. A song that used a wire that has
since died shows as needing a refit, and you decide when to refit it.
`carillon render` also plays the file as written. The Pi
fires each wire early by its measured latency.

`fit`'s key choice looks only at the **notes themselves**, never at intervals. Each wire gets
an avoidance score from its measured tuning error (free up to 8¢, rising to about
38¢) and the share of test strikes that were missed. The key with the least use
of weak notes wins, with the melody counting double. Any weak note a song still
uses is listed once in the report, with how many times it's used.

Harsh intervals are deliberately **not** penalised. They may be intentional, and
learning to harmonise this particular tower is part of the fun. The "interval
harshness" chart is there to inform that, and nothing acts on it.

### Soundbank: hear the tower while writing MIDI

Every tower test produces a set of tower sounds. Each wire is resynthesized from
its measured pitch (mistuning included), its overtones with their strike-time
levels and individual decay times, and a short strike click. That gives clean
samples with no room noise or bleed from other tines, which still sound like this
tower.

- **Download** from the test results on the phone page (`.sf2` or a zipped `.sfz`), or
  `python -m carillon soundbank profile.json dongtower.sf2 --sfz dongtower/`.
- One key per wire. Keys the tower can't play are **silent**, so you hear at once
  when a part falls off the instrument. Velocity is ignored, like the tower. Notes
  ring out on their own after key-up.
- **Previews** play a song exactly as the tower will, i.e. the file as written. The page no
  longer has a button for it (the `/api/songs/<name>/preview.wav` endpoint remains); from the
  command line: `python -m carillon render song.mid out.wav --profile profile.json`.
- Before any tower test, the soundbank uses a generic tine sound.
- `tests/verify_soundfont.py` loads the SoundFont in FluidSynth and checks every
  key's pitch, silent keys, velocity and ring-out.

## Testing status

- Analyzer: tested with fake recordings that have planted faults. Pitch comes out
  within ~0.5¢ and latency within ~1.5 ms, and every planted fault is found.
- Firmware core: 80 host tests. The sketch cross-compiles against the Teensy 4 core
  but hasn't been flashed.
- Pi server: `tests/test_pi.py` exercises every endpoint with a fake Teensy,
  including strike timing (±3 ms), stop/skip, schedules, and the full test → analyze
  → adopt flow.
- Nothing has run on real hardware yet.
