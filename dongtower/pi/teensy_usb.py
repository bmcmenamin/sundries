"""Used by flash.sh: `bootloader` reboots the Teensy for flashing, `ping` checks it came back."""
import sys
import time

import serial
from serial.tools import list_ports

TEENSY_VID = 0x16C0
BOOTLOADER_BAUD = 134  # Teensy USB serial reboots into its bootloader at this rate


def find_port() -> str | None:
    return next((p.device for p in list_ports.comports() if p.vid == TEENSY_VID), None)


def bootloader() -> None:
    port = find_port()
    if port is None:
        print("No Teensy serial port found: press the button on the Teensy.")
        return
    serial.Serial(port, BOOTLOADER_BAUD).close()


def ping() -> None:
    deadline = time.monotonic() + 10
    while (port := find_port()) is None:
        if time.monotonic() > deadline:
            sys.exit("Teensy did not come back as a serial port")
        time.sleep(0.5)
    time.sleep(1)  # let udev apply permissions
    with serial.Serial(port, 115200, timeout=2) as link:
        link.write(b"PING\n")
        replies = (link.readline().decode(errors="replace").strip() for _ in range(10))
        pong = next((line for line in replies if line.startswith("PONG")), None)
    print(pong or sys.exit("Teensy did not answer PING"))


if __name__ == "__main__":
    {"bootloader": bootloader, "ping": ping}[sys.argv[1]]()
