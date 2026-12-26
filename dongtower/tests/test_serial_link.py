"""SerialLink against a pretend board on a pseudo-terminal: python3 tests/test_serial_link.py"""
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carillon.teensy import SerialLink

master, slave = os.openpty()


def board():
    """Answers PING the way the firmware does."""
    buf = b""
    while True:
        try:
            buf += os.read(master, 256)
        except OSError:
            return
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line.strip() == b"PING":
                os.write(master, b"PONG bench\r\n")


threading.Thread(target=board, daemon=True).start()
link = SerialLink(port=os.ttyname(slave))

end = time.time() + 8
while link.version is None and time.time() < end:
    time.sleep(0.05)
ok = link.connected and link.version == "bench"
print(("  ok   " if ok else "  FAIL ") + f"link learns the firmware version on connect: {link.version!r}")
sys.exit(0 if ok else 1)
