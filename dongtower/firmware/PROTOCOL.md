# Teensy carillon controller — protocol

USB composite device: **serial + MIDI**. Settings live in EEPROM, so nothing
needs reflashing to change them.

## Limits

| | compile-time ceiling | runtime default |
|---|---|---|
| pulse (how long a line is grounded) | 1–100 ms | 40 ms |
| re-arm (strike start → next strike start, same wire) | 20–5000 ms | 250 ms |
| release between strikes | ≥ 5 ms, always | |

Runtime values are clamped into the ceilings, and the reply says when that
happened. A line held past 100 ms (+1 ms) is forced off and reported as `GUARD`.
A hardware watchdog resets the board if the loop hangs. Pins come up
high-impedance on reset, so the relays are off and every line is idle (see WIRING.md).

## MIDI

- Channels 1–15: note → wire through the `MAP` table. The Pi pushes this table from the profile,
  so any DAW can play the tower at concert pitch.
- Channel 16: note number = wire number (1–25).
- Velocity is ignored, and so is note-off. CC 120/123 releases everything.

## Serial (115200, one command per line, case-insensitive)

| command | effect | reply |
|---|---|---|
| `S <wire>` | strike with that wire's pulse and re-arm | none on success |
| `T <wire> <ms>` | test strike: explicit pulse, only the 20 ms floor applies | none on success |
| `PANIC` | release all lines now | `OK panic` |
| `ENABLE 0\|1` | refuse/allow strikes (0 also panics) | `OK enabled n` |
| `PULSE <wire\|*> <ms>` | set pulse | `OK pulse w v [clamped]` |
| `REARM <wire\|*> <ms>` | set re-arm | `OK rearm w v [clamped]` |
| `MAP <note> <wire>` / `MAP CLEAR` | MIDI note → wire (0 = unmapped) | `OK map …` |
| `GET` | dump config | `CFG …` lines, then `END` |
| `STATS` | counters since boot | `STATS strikes n drop_rearm n …` |
| `SAVE` / `LOAD` / `DEFAULTS` | EEPROM write / reload / reset (DEFAULTS doesn't save) | `OK …` |
| `PING` | | `PONG carillon-fw 1 wires=25` |

Lines the board sends unprompted:

- `DROP <wire> <rearm|busy|disabled|bad_wire>`: a strike was refused. Refusals are never silent.
- `DROP note <n> unmapped`
- `GUARD <wire> held <ms> ms`
- `READY carillon-fw 1 wires=25`: after boot or `LOAD`

## Before flashing

Check `WIRE_PINS` and `RELAY_OPEN_DRAIN` in `src/main.cpp` against the wiring in `WIRING.md`.
The default is pins 0–12 → wires 1–13 and pins 14–25 → wires 14–25, with pin 13
left for the onboard LED, which blinks on each strike.

Host tests: `cd test && g++ -std=c++17 -I../src ../src/carillon_core.cpp test_core.cpp && ./a.out`
