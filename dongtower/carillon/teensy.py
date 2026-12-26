"""Talking to the Teensy over USB serial (see firmware/PROTOCOL.md).

SerialLink finds the Teensy (USB vendor 0x16C0), reconnects if it's unplugged,
and collects the lines the board sends unprompted (DROP, GUARD, READY) into an
event log so the web page can show them. FakeLink follows the same firmware
rules in-process, for development and tests without hardware.
"""
from __future__ import annotations

import collections
import logging
import queue
import threading
import time

from . import NUM_WIRES
from .profile import PLAYABLE, Profile

log = logging.getLogger("carillon.teensy")

TEENSY_VID = 0x16C0
RESPONSE_PREFIXES = ("OK", "ERR", "PONG", "STATS", "END")
ASYNC_PREFIXES = ("DROP", "GUARD", "READY", "CFG no valid", "CFG stored")


class LinkBase:
    def __init__(self):
        self.events = collections.deque(maxlen=200)   # (time, line)
        self.counters = collections.Counter()

    def _event(self, line: str):
        self.events.append((time.time(), line))
        kind = line.split()[0]
        self.counters[kind] += 1
        if kind in ("DROP", "GUARD"):
            log.warning("teensy: %s", line)

    # -- interface
    connected = False
    version: str | None = None

    def send(self, line: str) -> None: ...
    def command(self, line: str, timeout: float = 1.0) -> list[str]: ...

    def strike(self, wire: int) -> None:
        self.send(f"S {wire}")

    def test_strike(self, wire: int, pulse_ms: float) -> None:
        self.send(f"T {wire} {int(round(pulse_ms))}")

    def panic(self) -> None:
        try:
            self.command("PANIC")
        except Exception:
            pass

    def push_profile(self, prof: Profile, save: bool = True) -> list[str]:
        """Per-wire pulse/re-arm and the pitch map from a profile -> Teensy EEPROM."""
        out = []
        out += self.command(f"PULSE * {int(round(prof.pulse_ms))}")
        for n in prof.notes:
            out += self.command(f"REARM {n.wire} {int(round(prof.rearm_for(n.wire)))}")
        out += self.command("MAP CLEAR")
        for midi, n in prof.wire_for_midi(PLAYABLE).items():
            if 0 <= midi <= 127:
                out += self.command(f"MAP {midi} {n.wire}")
        if save:
            out += self.command("SAVE")
        return out


class SerialLink(LinkBase):
    def __init__(self, port: str | None = None, baud: int = 115200):
        super().__init__()
        self.port_hint = port
        self.baud = baud
        self._ser = None
        self._resp: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()      # one command/response at a time
        self._wlock = threading.Lock()
        threading.Thread(target=self._run, daemon=True, name="teensy-reader").start()

    def _find_port(self):
        if self.port_hint:
            return self.port_hint
        from serial.tools import list_ports
        for p in list_ports.comports():
            if p.vid == TEENSY_VID:
                return p.device
        return None

    def _run(self):
        import serial
        while True:
            port = self._find_port()
            if not port:
                time.sleep(2)
                continue
            try:
                self._ser = serial.Serial(port, self.baud, timeout=0.2)
                self.connected = True
                log.info("teensy connected on %s", port)
                # Asked from another thread: replies are only collected by the loop below.
                threading.Thread(target=self._identify, args=(self._ser,), daemon=True, name="teensy-ping").start()
                buf = b""
                while True:
                    chunk = self._ser.read(256)
                    if not chunk:
                        continue
                    buf += chunk
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        self._dispatch(raw.decode(errors="replace").strip())
            except Exception as e:
                log.warning("teensy link lost: %s", e)
            self.connected = False
            self.version = None
            try:
                self._ser and self._ser.close()
            except Exception:
                pass
            self._ser = None
            time.sleep(1)

    def _identify(self, ser, attempts: int = 8) -> None:
        """Ask for the firmware version. A board that has just been reset may not be listening yet."""
        for attempt in range(attempts):
            if self._ser is not ser:               # reconnected meanwhile
                return
            try:
                pong = self.command("PING")
            except Exception:
                continue
            self.version = next((l[5:] for l in pong if l.startswith("PONG")), None)
            return
        log.warning("teensy didn't answer PING")

    def _dispatch(self, line: str):
        if not line:
            return
        if line.startswith(ASYNC_PREFIXES):
            self._event(line)
        else:
            self._resp.put(line)

    def send(self, line: str) -> None:
        if not self._ser:
            raise ConnectionError("teensy not connected")
        with self._wlock:
            self._ser.write((line + "\n").encode())

    def command(self, line: str, timeout: float = 1.0) -> list[str]:
        with self._lock:
            while not self._resp.empty():
                self._resp.get_nowait()
            self.send(line)
            out, end = [], time.time() + timeout
            multi = line.strip().upper() == "GET"
            while time.time() < end:
                try:
                    l = self._resp.get(timeout=max(0.01, end - time.time()))
                except queue.Empty:
                    break
                out.append(l)
                if (multi and l == "END") or (not multi and l.startswith(RESPONSE_PREFIXES)):
                    return out
            raise TimeoutError(f"no reply to {line!r}")


class FakeLink(LinkBase):
    """Same rules as the firmware, no hardware. Records every strike."""

    def __init__(self):
        super().__init__()
        self.connected = True
        self.version = "fake-teensy"
        self.pulse = [40] * NUM_WIRES
        self.rearm = [250] * NUM_WIRES
        self.map: dict[int, int] = {}
        self.enabled = True
        self.last: dict[int, float] = {}
        self.strikes: list[tuple[float, int, int]] = []   # (time, wire, pulse)
        self.lock = threading.Lock()

    def _fire(self, wire, pulse, test):
        if not 1 <= wire <= NUM_WIRES:
            return self._event(f"DROP {wire} bad_wire")
        if not self.enabled:
            return self._event(f"DROP {wire} disabled")
        pulse = min(100, max(1, pulse))
        need = 20 if test else self.rearm[wire - 1]
        need = max(need, 20, pulse + 5)
        now = time.monotonic()
        with self.lock:
            if wire in self.last and (now - self.last[wire]) * 1000 < need:
                return self._event(f"DROP {wire} rearm")
            self.last[wire] = now
            self.strikes.append((now, wire, pulse))

    def send(self, line: str) -> None:
        self.command(line)

    def command(self, line: str, timeout: float = 1.0) -> list[str]:
        t = line.split()
        c = t[0].upper() if t else ""
        try:
            if c == "S":
                self._fire(int(t[1]), self.pulse[int(t[1]) - 1] if 1 <= int(t[1]) <= NUM_WIRES else 40, False)
                return []
            if c == "T":
                self._fire(int(t[1]), int(t[2]), True)
                return []
            if c == "PING":
                return ["PONG fake-teensy wires=25"]
            if c == "PANIC":
                return ["OK panic"]
            if c == "ENABLE":
                self.enabled = t[1] != "0"
                return [f"OK enabled {int(self.enabled)}"]
            if c in ("PULSE", "REARM"):
                arr, lo, hi = (self.pulse, 1, 100) if c == "PULSE" else (self.rearm, 20, 5000)
                v = min(hi, max(lo, int(t[2])))
                for i in (range(NUM_WIRES) if t[1] == "*" else [int(t[1]) - 1]):
                    arr[i] = v
                return [f"OK {c.lower()} {t[1]} {v}"]
            if c == "MAP":
                if t[1].upper() == "CLEAR":
                    self.map.clear()
                else:
                    self.map[int(t[1])] = int(t[2])
                return ["OK map"]
            if c in ("SAVE", "LOAD", "DEFAULTS"):
                return [f"OK {c.lower()}"]
            if c == "STATS":
                return [f"STATS strikes {len(self.strikes)} drop_rearm {self.counters['DROP']}"]
            if c == "GET":
                return ["CFG pulse " + " ".join(map(str, self.pulse)),
                        "CFG rearm " + " ".join(map(str, self.rearm)), "END"]
        except (IndexError, ValueError):
            pass
        return [f"ERR unknown command: {c}"]
