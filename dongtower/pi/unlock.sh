#!/usr/bin/env bash
# Make the card writable again, for setup, phone or system updates:  bash pi/unlock.sh
# Restarts the Pi. Anything not saved with `make save` is lost, as with any restart.
set -euo pipefail
CARD=/media/root-ro

if ! mountpoint -q "$CARD"; then echo "== already unlocked"; exit 0; fi

# raspi-config can't edit fstab while locked, so /boot/firmware is made writable on the card itself
sudo mount -o remount,rw "$CARD"
trap 'sync; sudo mount -o remount,ro "$CARD"' EXIT
sudo sed -i -e 's#\(.*/boot/firmware.*\)defaults,ro\(.*\)#\1defaults\2#' "$CARD/etc/fstab"

sudo raspi-config nonint do_overlayfs 1
if grep -q 'overlayroot=tmpfs' /boot/firmware/cmdline.txt; then echo "raspi-config did not unlock the card"; exit 1; fi
echo "== restarting unlocked. Run \`make lock\` when you're done."
sudo reboot
