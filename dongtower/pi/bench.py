"""Learn which ribbon wire each Teensy pin drives (needs firmware/bench). Run via `make bench`.

Scan: one pin is held on at a time; type the ribbon wire of the relay that clicks.
Check: wires 1-25 are then switched on in order so each can be confirmed.
Answers are saved after every step, so quitting and rerunning resumes. Pins answered
`none` are asked again on the next run, so fix the solder and just rerun.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import serial

from teensy_usb import find_port

PINS = (*range(0, 8), *range(24, 32), *range(16, 24), *range(34, 42))  # relay pins; same list as firmware/bench/main.cpp
WIRES = range(1, 26)
SAVE = Path.home() / "carillon-data" / "bench-wiring.json"
NOTHING_ON = """If a pin turns nothing on (no click): while it is held ON, measure DC volts from that Teensy pin to GND.
  about 3.3 V: the Teensy is fine; the relay input wire or module may be bad (does its LED light?)
  about 0 V:   check the solder at the Teensy pin, or for a short to ground
Type `none` to move on. After a fix, run it again: only the `none` pins are asked."""


@dataclass(frozen=True)
class Wiring:
    """What has been learned. pin -> ribbon wire, or None for 'nothing turned on'."""

    answers: tuple[tuple[int, int | None], ...] = ()

    @classmethod
    def from_dict(cls, answers: dict) -> Wiring:
        items = tuple(sorted((int(p), w) for p, w in answers.items()))
        wires = [w for _, w in items if w is not None]
        if len(set(wires)) != len(wires) or not all(p in PINS for p, _ in items) or not all(w in WIRES for w in wires):
            raise ValueError("saved wiring is inconsistent")
        return cls(items)

    @property
    def by_pin(self) -> dict[int, int | None]:
        return dict(self.answers)

    @property
    def by_wire(self) -> dict[int, int]:
        return {w: p for p, w in self.answers if w is not None}

    @property
    def missing_wires(self) -> list[int]:
        return [w for w in WIRES if w not in self.by_wire]

    def assign(self, pin: int, wire: int | None) -> Wiring:
        """Give `pin` this wire, taking the wire away from any other pin."""
        kept = {p: w for p, w in self.answers if wire is None or w != wire}
        return Wiring.from_dict({**kept, pin: wire})

    def forget(self, pins: set[int]) -> Wiring:
        return Wiring(tuple((p, w) for p, w in self.answers if p not in pins))

    def next_unanswered(self, after: int = -1) -> int | None:
        todo = [p for p in PINS if p not in self.by_pin]
        return next((p for p in todo if p > after), todo[0] if todo else None)


@dataclass(frozen=True)
class Scan:
    wiring: Wiring
    pin: int | None  # None: every pin has an answer
    visited: tuple[int, ...] = ()

    def reply(self, text: str) -> tuple[Scan, str]:
        """(next state, message) for one typed line. repeat/quit are handled by the caller."""
        if text == "back":
            if not self.visited:
                return self, "nothing to go back to"
            return replace(self, pin=self.visited[-1], visited=self.visited[:-1]), ""
        if text == "" and self.pin in self.wiring.by_pin:
            return self._advance(self.wiring), ""
        if text == "none":
            return self._advance(self.wiring.assign(self.pin, None)), ""
        number = text.removesuffix("!")
        if not (number.isdigit() and int(number) in WIRES):
            return self, "type a wire number 1-25, or none / back / repeat / quit"
        wire = int(number)
        owner = self.wiring.by_wire.get(wire)
        if owner not in (None, self.pin) and not text.endswith("!"):
            return self, (f"wire {wire} was already given to pin {owner}. Check the probe. "
                          f"Type {wire}! to move it here (pin {owner} gets asked again).")
        return self._advance(self.wiring.assign(self.pin, wire)), ""

    def _advance(self, wiring: Wiring) -> Scan:
        return Scan(wiring, wiring.next_unanswered(after=self.pin), (*self.visited, self.pin))


def wire_pins_source(wiring: Wiring) -> str:
    pins = [wiring.by_wire[w] for w in WIRES]
    return ("static const uint8_t WIRE_PINS[tower::NUM_WIRES] = {\n"
            f"    {', '.join(map(str, pins[:13]))},  // wires 1-13\n"
            f"    {', '.join(map(str, pins[13:]))}  // wires 14-25\n"
            "};")


def report(wiring: Wiring) -> str:
    table = "\n".join(f"  wire {w:2d} <- pin {wiring.by_wire.get(w, '?')}" for w in WIRES)
    dead = [p for p, w in wiring.answers if w is None]
    if not wiring.missing_wires:
        return f"{table}\n\n{wire_pins_source(wiring)}"
    return (f"{table}\n\nNOT COMPLETE. Wires never seen: {wiring.missing_wires}\n"
            f"Pins that turned nothing on: {dead}\n{NOTHING_ON}")


def load(path: Path) -> Wiring:
    """Saved answers, minus `none` ones (retest them) and pins no longer scanned."""
    saved = json.loads(path.read_text())["pins"] if path.exists() else {}
    return Wiring.from_dict({p: w for p, w in saved.items() if w is not None and int(p) in PINS})


def save(path: Path, wiring: Wiring) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"pins": wiring.by_pin}, indent=1))
    tmp.replace(path)


class Bench:
    def __init__(self, link):
        self.link = link

    def _command(self, command: str, expect: str) -> None:
        self.link.write(f"{command}\n".encode())
        reply = self.link.readline().decode(errors="replace").strip()
        if reply != expect:
            sys.exit(f"Teensy replied {reply!r} to {command!r}. Is the bench firmware flashed?")

    def on(self, pin: int) -> None:
        self._command(f"PIN {pin}", f"OK on {pin}")

    def off(self) -> None:
        self._command("OFF", "OK off")

    def all_on(self) -> None:
        self._command("ALL", "OK all")


def scan(bench: Bench, wiring: Wiring, path: Path, ask=input) -> Wiring | None:
    """Ask about every unanswered pin. None if the user quit."""
    print(NOTHING_ON)
    state = Scan(wiring, wiring.next_unanswered())
    while state.pin is not None:
        bench.on(state.pin)
        before = state.wiring.by_pin.get(state.pin, "not answered")
        print(f"\nTeensy pin {state.pin} is ON.  Wires not found yet: {state.wiring.missing_wires}")
        hint = "" if before == "not answered" else f" [Enter keeps {before or 'none'}]"
        text = ask(f"Which ribbon wire?{hint} ").strip().lower()
        if text == "quit":
            return None
        if text == "repeat":
            bench.off()
            ask("Off. Press Enter to turn it on again ")
            continue
        state, message = state.reply(text)
        print(message, end="\n" if message else "")
        save(path, state.wiring)
    return state.wiring


def check(bench: Bench, wiring: Wiring, ask=input) -> set[int] | None:
    """Switch on each known wire in order. Pins the user rejected, or None if they quit."""
    wrong: set[int] = set()
    for wire, pin in sorted(wiring.by_wire.items()):
        bench.on(pin)
        text = ask(f"Wire {wire:2d} should be ON (pin {pin}). Enter = yes, n = no, quit: ").strip().lower()
        while text not in ("", "n", "quit"):
            text = ask("Enter, n or quit: ").strip().lower()
        if text == "quit":
            return None
        wrong |= {pin} if text == "n" else set()
    return wrong


def trace(bench: Bench, ask=input) -> None:
    bench.all_on()
    ask("Every output is ON. Press Enter to turn them off ")


def run(bench: Bench, path: Path, ask=input) -> None:
    wiring = scan(bench, load(path), path, ask)
    if wiring is None:
        print(f"Stopped. Progress is saved in {path}.")
        return
    bench.off()
    print("\n" + report(wiring))
    ask("\nCheck pass: wires will switch on in order. Press Enter to start ")
    wrong = check(bench, wiring, ask)
    if wrong is None:
        print("Check pass stopped. The scan is still saved.")
    elif wrong:
        save(path, wiring.forget(wrong))
        print(f"{len(wrong)} wrong. Run it again to re-scan just pins {sorted(wrong)}.")
    elif wiring.missing_wires:
        print(f"Confirmed what was found, but wires {wiring.missing_wires} are still missing. "
              "Fix the board, then run it again.")
    else:
        print(f"All 25 confirmed. Saved in {path}.\n\n{wire_pins_source(wiring)}")


def main() -> None:
    if "--restart" in sys.argv:
        SAVE.unlink(missing_ok=True)
    port = find_port() or sys.exit("No Teensy serial port found")
    with serial.Serial(port, 115200, timeout=2) as link:
        bench = Bench(link)
        try:
            trace(bench) if "--all" in sys.argv else run(bench, SAVE)
        except (KeyboardInterrupt, EOFError):
            print("\nStopped. Progress is saved.")
        finally:
            bench.off()


if __name__ == "__main__":
    main()
