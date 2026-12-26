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

RING_S = 1.5   # an item isn't finished until its last tine has had this long
GAP_S = 5.0    # quiet between the last strike of one item and the start of the next
NO_REPEAT_S = 24 * 3600     # a random pick avoids a song played this recently...
NO_REPEAT_SONGS = 20        # ...if it is also among this many latest songs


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
        self._quiet_until = 0.0             # monotonic; nothing new starts before this
        self._thread = threading.Thread(target=self._run, daemon=True, name="player")
        self._thread.start()

    # ------------------------------------------------------------ control
    def enqueue(self, item: Item, front: bool = False) -> Item:
        with self._cv:
            (self.queue.appendleft if front else self.queue.append)(item)
            self._cv.notify()
        log.info("queued %s (%s)", item.title, item.source)
        return item

    def enqueue_scheduled(self, item: Item) -> Item:
        """Play next, ahead of the queue but behind scheduled items already waiting."""
        with self._cv:
            waiting = itertools.takewhile(lambda i: i.source == "schedule", self.queue)
            self.queue.insert(sum(1 for _ in waiting), item)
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

    def recent_songs(self, limit: int = NO_REPEAT_SONGS) -> list[str]:
        """What a random pick should avoid: the last `limit` different songs queued, playing or
        played, newest first, leaving out plays older than NO_REPEAT_S. Test sequences have no song."""
        since = time.time() - NO_REPEAT_S
        with self._cv:
            queued = [i.song for i in reversed(self.queue)]
            current = [self.current.song] if self.current else []
            played = [h["song"] for h in reversed(self.history) if h["ended_at"] >= since]
        different = dict.fromkeys(song for song in queued + current + played if song)   # keeps the order
        return list(different)[:limit]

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
                # the item is chosen only after the gap, so a schedule that fires during it goes first
                while not self.queue or time.monotonic() < self._quiet_until:
                    self._cv.wait(self._quiet_until - time.monotonic() if self.queue else None)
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
                self._quiet_until = time.monotonic() + (GAP_S - RING_S) / self.speed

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
        self._wait_until(time.monotonic() + RING_S / self.speed)
        return "finished"
