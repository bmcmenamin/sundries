# Deploy and flash

Everything runs from the Mac. The Teensy stays plugged into the Pi by USB.

**Not yet tried on real hardware:** `make setup`, `make deploy` and `make flash`.

## Mac, once
`make venv`, then `make test` and `make firmware`.

## Pi, once
1. In Raspberry Pi Imager (Raspberry Pi OS Lite 64-bit) set: hostname `dongtower`,
   your Mac's username, wifi, and SSH with your public key.
2. Boot it, then `make setup`. It installs packages, the Teensy USB rules and the service.

If your Pi user or address differs: `make setup HOST=user@address`.

## First flash
1. **Check `WIRE_PINS` and `ACTIVE_HIGH` in `firmware/src/main.cpp` against the perfboard.**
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

`make flash` builds on the Mac, copies the `.hex`, stops the server, flashes, checks the
Teensy answers `PING`, and restarts the server. Don't flash while a song is playing.

`make deploy` and `make flash` copy your working tree, including uncommitted changes.
Files deleted locally are deleted on the Pi. Songs and profiles in `~/carillon-data`
are never touched.

## If flashing fails
- Press the button on the Teensy while `make flash` is waiting (60 s). A Teensy 4.1
  can always be recovered this way.
- Roll back: `git checkout <good commit> -- firmware`, then `make flash`.
