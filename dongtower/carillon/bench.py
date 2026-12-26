"""The wiring bench: hold individual Teensy pins on from the web page.

Only the bench firmware (firmware/bench, flashed with `make bench ARGS=--flash-only`)
can do this; the real firmware never holds a line longer than its pulse ceiling.
"""
from __future__ import annotations

from dataclasses import dataclass

from .teensy import LinkBase

FIRMWARE = "bench"


class BenchUnavailable(Exception):
    """The board isn't running the bench firmware."""


@dataclass(frozen=True)
class BenchState:
    pins: tuple[int, ...]       # every pin the firmware can drive
    on: frozenset[int]

    @classmethod
    def from_reply(cls, line: str) -> BenchState:
        """Parse `OK bench pins 0,1,2 on 1` (`on -` when nothing is on)."""
        words = line.split()
        if words[:2] != ["OK", FIRMWARE] or words[2:3] != ["pins"] or words[4:5] != ["on"]:
            raise ValueError(f"unexpected bench reply: {line!r}")
        numbers = lambda csv: tuple(int(n) for n in csv.split(",") if n != "-")
        return cls(numbers(words[3]), frozenset(numbers(words[5])))

    def to_json(self) -> dict:
        return {"pins": [{"pin": p, "on": p in self.on} for p in self.pins]}


class Bench:
    def __init__(self, link: LinkBase):
        self.link = link

    def _ask(self, line: str) -> str:
        if self.link.version != FIRMWARE:
            raise BenchUnavailable("the bench firmware isn't flashed: run `make bench ARGS=--flash-only`")
        reply = self.link.command(line)[-1]
        if not reply.startswith("OK"):
            raise ValueError(f"{line!r}: {reply}")
        return reply

    def state(self) -> BenchState:
        return BenchState.from_reply(self._ask("STATE"))

    def set_pin(self, pin: int, on: bool) -> BenchState:
        if pin not in self.state().pins:
            raise ValueError(f"pin {pin} isn't one of the bench pins")
        self._ask(f"SET {pin} {int(on)}")
        return self.state()

    def set_all(self, on: bool) -> BenchState:
        self._ask("ALL" if on else "OFF")
        return self.state()
