#!/usr/bin/env bash
# Save the running tower to the read-only card:  bash pi/save.sh   (on the Pi; `make save` from the Mac)
# While the Pi is locked everything it writes lives in memory. This makes the card writable
# for a moment, copies over the code and what pi/keep.py picks, and locks it again.
set -euo pipefail
CARD=/media/root-ro            # where overlayroot mounts the real card
DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$HOME/carillon-data"

if ! mountpoint -q "$CARD"; then
  echo "== the card is not locked: everything is already on it"
  exit 0
fi

# Linux refuses while it remembers a file that was just replaced on the card, so make it
# forget unused ones first. The server may have one open for a moment: try a few times.
relock() {
  for _ in 1 2 3 4 5; do
    sync
    echo 2 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    sudo mount -o remount,ro "$CARD" 2>/dev/null && return 0
    sleep 1
  done
  return 1
}

STAGE="$(mktemp -d)"
cleanup() {
  status=$?
  rm -rf "$STAGE"
  if ! relock; then
    echo "!! THE CARD IS STILL WRITABLE. Restart the Pi (sudo reboot) to lock it again."
    status=1
  fi
  exit "$status"
}
python3 "$DIR/pi/keep.py" "$DATA" "$STAGE"

trap cleanup EXIT
sudo mount -o remount,rw "$CARD"
# rsync writes each file beside the old one and then swaps it in, so a cut leaves one or the other
rsync -a --delete --exclude __pycache__ "$DIR/" "$CARD$DIR/"
mkdir -p "$CARD$DATA"
for d in songs uploaded profiles recordings; do
  rsync -a --delete "$STAGE/$d/" "$CARD$DATA/$d/"
done
rsync -a --exclude '/*/' "$STAGE/" "$CARD$DATA/"
echo "== saved to the card"
