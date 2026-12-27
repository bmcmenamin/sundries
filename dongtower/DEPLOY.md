# Deploy and flash

Everything runs from the Mac. The Teensy stays plugged into the Pi by USB.

**Not yet tried on real hardware:** `make setup`, `make deploy` and `make flash`.

## Mac, once
`make venv`, then `make test` and `make firmware`.

## Pi, once
1. In Raspberry Pi Imager (Raspberry Pi OS Lite 64-bit) set: hostname `carillon`,
   your Mac's username, wifi, and SSH with your public key.
2. Boot it, then `make setup`. It installs packages, the Teensy USB rules and the service.

If your Pi user or address differs: `make setup HOST=user@address`.

## Wiring test (before the first real flash)
Wiring is in `firmware/WIRING.md`. With relay modules the simplest check is the web Pin Bench
(below): hold a pin on and listen for the click. The interactive script that follows was written
for the optocoupler board and its diode-mode steps don't apply to relays.

**Ribbon cable disconnected from the tower.** Run `make bench`. It flashes a bench firmware
that holds one Teensy pin on at a time. Put the meter in diode mode, black probe on ribbon
wire 28, find the note wire that reads as on, and type its number (`none`, `back`, `repeat`,
`quit` also work; pins answered `none` are asked again next run). A second pass confirms wires 1–25 in order, then prints `WIRE_PINS` to
paste into `firmware/src/main.cpp`. Progress is saved in `~/carillon-data/bench-wiring.json`;
`make bench ARGS=--restart` starts over, and `make bench ARGS=--all` holds every output on
for tracing the board. Finish with `make flash` to restore the real firmware.

**Pin bench on the web page:** `make bench ARGS=--flash-only` flashes the bench firmware and
leaves it; the page then shows a Pin Bench section at the bottom with an on/off button per
Teensy pin. `make flash` restores the real firmware.

## First flash
1. **Check `WIRE_PINS` and `RELAY_OPEN_DRAIN` in `firmware/src/main.cpp` against the board.**
   Relay modules trigger on LOW: "on" drives the pin LOW, "off" releases it.
   Do this with the ribbon cable disconnected from the tower.
2. Plug the Teensy into the Pi and run `make flash`. A new Teensy has no serial port,
   so press its button when asked.

## Day to day
| Change | Command |
|---|---|
| Python or web page | `make deploy` |
| Firmware | `make test`, then `make flash` |
| `pi/` setup, service or USB rules | `make setup` |
| See server logs | `make logs` |
| Push songs: arrange on your computer (`python -m carillon arrange raw.mid --out-dir arranged`), then push; the Pi only fits them to the tower's range (no sudo) | `make songs SONGS="arranged/A.mid arranged/B.mid"` |
| Power the Pi off (asks for the sudo password; wait for the green LED to stop blinking, then unplug) | `make shutdown` |

`make flash` builds on the Mac, copies the `.hex`, stops the server, flashes, checks the
Teensy answers `PING`, and restarts the server. Don't flash while a song is playing.

`make deploy` and `make flash` copy your working tree, including uncommitted changes.
Files deleted locally are deleted on the Pi. Songs and profiles in `~/carillon-data`
are never touched.

## If flashing fails
- Press the button on the Teensy while `make flash` is waiting (60 s). A Teensy 4.1
  can always be recovered this way.
- Roll back: `git checkout <good commit> -- firmware`, then `make flash`.
