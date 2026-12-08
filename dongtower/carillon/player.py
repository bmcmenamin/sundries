"""The one thing that drives the tower.

Everything else (web page, phone line, scheduler) asks the Player to do
things; only the Player sends strikes. That keeps "stop" reliable: it ends
the current item, clears the queue if asked, and tells the Teensy to release
every line.
"""
from __future__ import annotations

import collections
import itertools
import logging
import threading
import time
from dataclasses import dataclass, field

from .teensy import LinkBase

log = logging.getLogger("carillon.player")
_ids = itertools.count(1)


@dataclass
class Item:
    title: str
    strikes: list[dict]            # {"t": s, "wire": n, ["pulse_ms": ms]} -- pulse_ms => test strike
    source: str = "web"            # web / phone / schedule / test
    kind: str = "song"             # song / test
    song: str | None = None
    lead_in_s: float = 0.0
    id: int = field(default_factory=lambda: next(_ids))
    enqueued_at: float = field(default_factory=time.time)

    @property
    def duration_s(self) -> float:
        return self.lead_in_s + (max(s["t"] for s in self.strikes) if self.strikes else 0.0)

    def brief(self) -> dict:
        return {"id": self.id, "title": self.title, "source": self.source, "kind": self.kind,
                "song": self.song, "duration_s": round(self.duration_s, 1)}


class Player:
    def __init__(self, link: LinkBase, speed: float = 1.0):
        self.link = link
        self.speed = speed                  # >1 only for tests
        self.queue: collections.deque[Item] = collections.deque()
        self.current: Item | None = None
        self.started_at: float | None = None
        self.history: collections.deque[dict] = collections.deque(maxlen=50)
        self._cv = threading.Condition()
        self._abort = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="player")
        self._thread.start()

    # ------------------------------------------------------------ control
    def enqueue(self, item: Item, front: bool = False) -> Item:
        with self._cv:
            (self.queue.appendleft if front else self.queue.append)(item)
            self._cv.notify()
        log.info("queued %s (%s)", item.title, item.source)
        return item

    def skip(self) -> None:
        self._abort.set()

    def stop(self) -> None:
        """Stop the current item and clear the queue."""
        with self._cv:
            self.queue.clear()
        self._abort.set()
        self.link.panic()

    def remove(self, item_id: int) -> bool:
        with self._cv:
            for it in list(self.queue):
                if it.id == item_id:
                    self.queue.remove(it)
                    return True
        return False

    def status(self) -> dict:
        with self._cv:
            cur = None
            if self.current:
                cur = self.current.brief()
                cur["elapsed_s"] = round((time.monotonic() - self.started_at) * self.speed, 1)
            return {"now_playing": cur, "queue": [i.brief() for i in self.queue],
                    "history": list(self.history)[::-1][:20]}

    # ------------------------------------------------------------ playback
    def _run(self):
        while True:
            with self._cv:
                while not self.queue:
                    self._cv.wait()
                item = self.queue.popleft()
                self.current, self.started_at = item, time.monotonic()
                self._abort.clear()
            drops_before = self.link.counters["DROP"] + self.link.counters["GUARD"]
            result = "finished"
            try:
                result = self._play(item)
            except Exception as e:
                log.exception("playback failed")
                result = f"error: {e}"
                self.link.panic()
            with self._cv:
                self.history.append({**item.brief(), "result": result, "ended_at": time.time(),
                                     "firmware_refusals": self.link.counters["DROP"] + self.link.counters["GUARD"] - drops_before})
                self.current = self.started_at = None

    def _wait_until(self, deadline: float) -> bool:
        """Sleep until deadline (monotonic); False if aborted. Spins the last ~1.5 ms for precision."""
        while True:
            left = deadline - time.monotonic()
            if self._abort.is_set():
                return False
            if left <= 0:
                return True
            if left > 0.002:
                self._abort.wait(min(left - 0.0015, 0.05))
            else:
                while time.monotonic() < deadline:
                    pass

    def _play(self, item: Item) -> str:
        t0 = time.monotonic() + item.lead_in_s / self.speed
        for s in sorted(item.strikes, key=lambda s: s["t"]):
            if not self._wait_until(t0 + s["t"] / self.speed):
                self.link.panic()
                return "stopped"
            if not self.link.connected:
                return "teensy disconnected"
            if "pulse_ms" in s:
                self.link.test_strike(s["wire"], s["pulse_ms"])
            else:
                self.link.strike(s["wire"])
        # let the last tine ring before the next item
        self._wait_until(time.monotonic() + 1.5 / self.speed)
        return "finished"
