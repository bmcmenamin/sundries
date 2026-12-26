# Wiring: Teensy → relay modules → tower

Design decided 2026-12-12. **Not built or tested yet.** Module pinouts vary a little between
makers: follow the silkscreen on your boards where it differs from this page.

Each tower note line idles at **-18 V** (measured against ribbon wire 28) and drives its
solenoid directly (~100 Ω, 0.2–0.35 A). Grounding the line for ~40 ms makes one chime. A relay
contact does that. The first build used PC847 optocouplers; they can't carry the coil current
(50 mA max) and are retired.

## Block diagram

```
 Pi 5 ──USB──► Teensy 4.1                              5 V 3 A adapter
               │ 25 GPIO pins (3.3 V)                    │
               │ 3V3 ───────────────► module VCC         ├─ fuse (3 A PTC) ─┬─► module JD-VCC (x4)
               │ GND ───────────────► module GND         │                  ├─ 1000 µF + 0.1 µF
               │ pin ───────────────► module IN1..IN8    └─ GND ────────────┴─► module coil GND (x4)
               ▼
        relay module (x4)
        coil side  : IN, VCC(3V3), GND, JD-VCC(5 V), coil GND     <- never touches the tower
        contact side: COM, NO                                      <- only touches the tower
               │ NO  ─► ribbon wire n (note line, idles at -18 V)
               │ COM ─► ribbon wire 28 (ground), all COMs joined in one bus
               ▼
        40-pin ribbon ─► tower
```

## Power

- **Coil supply:** a 5 V adapter of at least 3 A. Put a 3 A resettable fuse in series, then a
  1000 µF electrolytic (10 V or more) and a 0.1 µF ceramic across 5 V and GND, close to where the
  modules connect. Run 5 V to `JD-VCC` on all four modules, and the supply's GND to each module's
  coil-side GND (the GND next to the `JD-VCC` jumper header).
- **Remove the `VCC`–`JD-VCC` jumper on every module.** That keeps the coil supply separate from
  the logic side.
- **Logic side:** `VCC` on each module goes to the Teensy's **3V3** pin (not 5 V: Teensy 4.1 pins are
  not 5 V tolerant, and a 5 V module would pull a released pin toward 4 V). Module `GND` (the input
  header) goes to Teensy GND.
- **Do not connect** the 5 V supply's GND, or the module coil ground, to ribbon wire 28 or to Teensy
  GND. The relay contacts are the only link between the electronics and the tower.
- The Teensy keeps taking its power from the Pi's USB.

## Signal and contacts

- Firmware drives an input **LOW to close** the relay and **releases** the pin (input, high-Z) to open
  it, so a reset or a crash leaves every relay open (`RELAY_OPEN_DRAIN 1` in `firmware/src/*/main.cpp`).
- On each relay, join **COM** to ribbon wire 28. All 25 COMs share one ground bus; that's fine, the
  keyboard's switches share it too. Wire **NO** (normally open) to that note's ribbon wire.
- Use the **NO** contact, never NC, so an unpowered relay is an open switch.

## Wire → Teensy pin → module channel

| Wire | Teensy pin | Module | IN | | Wire | Teensy pin | Module | IN |
|---|---|---|---|---|---|---|---|---|
| 1 | 34 | D | 1 | | 14 | 28 | B | 5 |
| 2 | 22 | C | 7 | | 15 | 41 | D | 8 |
| 3 | 35 | D | 2 | | 16 | 27 | B | 4 |
| 4 | 21 | C | 6 | | 17 | 16 | C | 1 |
| 5 | 36 | D | 3 | | 18 | 25 | B | 2 |
| 6 | 23 | C | 8 | | 19 | 17 | C | 2 |
| 7 | 37 | D | 4 | | 20 | 26 | B | 3 |
| 8 | 31 | B | 8 | | 21 | 18 | C | 3 |
| 9 | 38 | D | 5 | | 22 | 24 | B | 1 |
| 10 | 30 | B | 7 | | 23 | 19 | C | 4 |
| 11 | 39 | D | 6 | | 24 | 7 | A | 8 |
| 12 | 29 | B | 6 | | 25 | 20 | C | 5 |
| 13 | 40 | D | 7 | | | | | |

Measured 2026-12-24 with the bench scan. The pin column is `WIRE_PINS` in `firmware/src/main.cpp`.
Modules are the four relay boards in the order of their Teensy pins: A = 0-7, B = 24-31, C = 16-23,
D = 34-41 (IN 1-8 in that order). A1-A7 are spare (pins 0-6).

## Bring-up, in this order

1. **Ribbon off the tower, Teensy out of its socket.** Power the 5 V supply and measure with a
   meter before the Teensy goes in (a first Teensy died with nothing else obviously wrong; the
   `VCC`–`JD-VCC` jumper left on would feed 5 V into the 3V3 rail):
   - 5 V at each `JD-VCC`.
   - **0 V** (not 5 V) at the socket's 3V3 pin, at every module `VCC`, and at all 32 signal pins.
   Any 5 V there means a jumper is still in or a wire is crossed: fix it first. Then insert the
   Teensy and connect USB from the Pi.
2. Flash the **bench firmware** (`make bench ARGS=--flash-only`). Hold each pin on from the Pin
   Bench and listen for the relay click. Check that wire *n* gives a click on the channel above.
3. Check continuity across a closed relay's COM and NO, and that an open relay shows no
   continuity.
4. Plug the ribbon into the tower with the amp on. Hold one pin on: it should chime once. Keep
   the bench firmware's "hold" short, as it has no pulse limit.
5. Flash the real firmware (`make flash`) and run the full tower test (Debug → Tower Test). A
   relay takes 5–10 ms to close; the test finds the shortest pulse that always sounds (15 ms on
   2026-12-24, so 30 ms is the default).

## Parts

| Qty | Part |
|---|---|
| 4 | 8-channel 5 V relay module, opto-isolated, SRD-05VDC-SL-C relays, `JD-VCC` jumper, 3.3 V input |
| 1 | 5 V 3 A adapter (5.5 × 2.1 mm barrel) with a PCB barrel jack or screw terminal |
| 1 | 3 A resettable fuse (PTC) |
| 1 | 1000 µF electrolytic, 10 V or more, plus 0.1 µF ceramic |
| 25 | 2.54 mm jumper wires or a ribbon connector for the 25 note wires, plus the wire-28 ground bus |
