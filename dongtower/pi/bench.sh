#!/usr/bin/env bash
# Flash the bench firmware and run the wiring test:  bash pi/bench.sh bench.hex [--restart]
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
# --flash-only: leave the bench firmware on the board for the web page's pin bench
# (the server restarts on exit and takes over the serial port).
if [ "${2:-}" = "--flash-only" ]; then
  echo "bench firmware flashed. Open the web page: the Pin Bench section is at the bottom."
  exit 0
fi
"$PY" "$DIR/pi/bench.py" "${@:2}"
