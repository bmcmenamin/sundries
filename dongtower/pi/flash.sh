#!/usr/bin/env bash
# Flash the Teensy plugged into this Pi:  bash pi/flash.sh firmware.hex
set -euo pipefail
HEX="$(realpath "$1")"
DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$DIR/.venv/bin/python"

# The server holds the serial port; restart it however this script ends.
sudo systemctl stop carillon
trap 'sudo systemctl start carillon' EXIT

"$PY" "$DIR/pi/teensy_usb.py" bootloader
timeout 60 teensy_loader_cli --mcu=TEENSY41 -w -v "$HEX"
"$PY" "$DIR/pi/teensy_usb.py" ping
